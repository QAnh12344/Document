#!/usr/bin/env python
"""
experiments.py - runs the revision experiments phase by phase.
Finished runs (result JSON exists) are skipped, so you can re-launch after a
Kaggle session ends and it continues where it stopped.

  python experiments.py --phase 1 --csv_template "/kaggle/input/aml/{dataset}.csv" \
         --config_pt /kaggle/input/aml/config.pt --gpus 2
  python experiments.py --phase 1 --dry_run        # only print the commands
  python experiments.py --list                     # show all phases

Options --datasets / --exps / --seeds override the phase defaults.
"""
import argparse
import os
import subprocess
import sys
import time

SMALL = ["Small_HI", "Small_LI"]
ALL4 = ["Small_HI", "Small_LI", "Medium_HI", "Medium_LI"]
LOO = [f"pbcc_loo_{d}" for d in ("f_tc", "f_std", "f_vol", "f_mv", "f_sk", "f_dur")]

PHASES = {
    1: dict(desc="Decisive: does the real gate work, with and without causal descriptors?",
            datasets=SMALL, exps=["pna", "pbcc_inbatch", "pbcc_causal", "fc_inbatch"], seeds=5),
    2: dict(desc="Main table under ONE protocol: main model, PNAAgg, MEGA-PNA rerun, loss disentangling",
            datasets=ALL4, exps=["pna", "pbcc_causal", "mega_pna", "mega_pna_dwb", "pbcc_causal_ce"], seeds=5),
    3: dict(desc="Mechanism controls (R1.2, R2.1) incl. Medium_LI (R1.5)",
            datasets=SMALL + ["Medium_LI"],
            exps=["cg", "fc", "film", "pbcc_nobias", "pbcc_inbatch", "pbcc_inbatch_nobias", "pbcc_post",
                  "pbcc_shuffle", "pbcc_np_only"],
            seeds=5),
    4: dict(desc="Descriptor ablations and sensitivity (R1.3, R2.3)",
            datasets=SMALL,
            exps=LOO + ["pbcc_temporal", "pbcc_flow", "pbcc_ftc_fix", "pbcc_temp1", "pbcc_temp10",
                        "pbcc_clip1", "pbcc_clip5", "pbcc_norm_bn", "pbcc_norm_none"], seeds=5),
    5: dict(desc="Fully past-only protocol (R1.1, R2.4)",
            datasets=SMALL, exps=["pna", "pbcc_causal", "mega_pna"], seeds=5, past_only=True),
    6: dict(desc="Phase 4 groups on the remaining datasets (R1.5) - optional, Medium is expensive",
            datasets=["Medium_HI", "Medium_LI"], exps=["pbcc_temporal", "pbcc_flow"], seeds=3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--csv_template", default="data/{dataset}.csv")
    ap.add_argument("--config_pt", default=None)
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--exps", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", help="explicit seed list, e.g. 0 1 2 3 4")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--extra", default="", help="extra args passed to train.py, e.g. '--epochs 60'")
    ap.add_argument("--parallel", type=int, default=1,
                    help="number of runs at the same time on ONE GPU (big GPUs such as B200/B300/H200: 4-8)")
    ap.add_argument("--threads_per_run", type=int, default=None, help="CPU threads per run (default: cores / parallel)")
    ap.add_argument("--status_every", type=int, default=300, help="seconds between status tables in parallel mode")
    a = ap.parse_args()

    if a.list or a.phase is None:
        for k, p in PHASES.items():
            n = len(p["datasets"]) * len(p["exps"]) * p["seeds"]
            print(f"Phase {k}: {p['desc']}\n   datasets={p['datasets']}\n   exps={p['exps']}\n   "
                  f"seeds={p['seeds']} past_only={p.get('past_only', False)}  -> {n} runs\n")
        return

    P = PHASES[a.phase]
    datasets = a.datasets or P["datasets"]
    exps = a.exps or P["exps"]
    seeds = a.seeds if a.seeds is not None else list(range(P["seeds"]))
    past = P.get("past_only", False)
    here = os.path.dirname(os.path.abspath(__file__))
    launcher = [sys.executable] if a.gpus <= 1 else ["torchrun", f"--nproc_per_node={a.gpus}"]

    jobs = []
    for ds in datasets:                       # dataset outermost: cache is reused
        for seed in seeds:
            for exp in exps:
                run = f"{ds}__{exp}{'__past' if past else ''}__s{seed}"
                if os.path.exists(os.path.join(a.out_dir, "results", f"{run}.json")):
                    continue
                cmd = launcher + [os.path.join(here, "train.py"), "--csv", a.csv_template.format(dataset=ds),
                                  "--dataset", ds, "--exp", exp, "--seed", str(seed),
                                  "--out_dir", a.out_dir, "--cache_dir", a.cache_dir]
                if past:
                    cmd.append("--past_only")
                if a.config_pt:
                    cmd += ["--config_pt", a.config_pt]
                if a.extra:
                    cmd += a.extra.split()
                jobs.append((run, cmd))

    print(f"Phase {a.phase}: {len(jobs)} runs to do (parallel={a.parallel})")
    if a.dry_run:
        for run, cmd in jobs:
            print(f"{run}\n   {' '.join(cmd)}")
        return
    if not jobs:
        return
    prepare_caches(jobs, launcher, a)
    if a.parallel <= 1:
        run_sequential(jobs, a)
    else:
        run_parallel(jobs, a)


def record_failure(a, run, cmd):
    with open(os.path.join(a.out_dir, "failed_runs.txt"), "a") as f:
        f.write(f"{run}\t{' '.join(cmd)}\n")


def prepare_caches(jobs, launcher, a):
    """Build data / descriptor caches once per (dataset, descriptor setting) BEFORE runs start,
    so that parallel runs never compute the same cache at the same time."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from train import EXPERIMENTS
        tag = lambda e: (EXPERIMENTS[e]["causal"], EXPERIMENTS[e]["temperature"], EXPERIMENTS[e]["clip"],
                         EXPERIMENTS[e]["ftc_divide_np"]) if EXPERIMENTS[e]["causal"] else ("arrays",)
    except Exception:
        tag = lambda e: (e,)
    seen = set()
    for run, cmd in jobs:
        ds, exp = cmd[cmd.index("--dataset") + 1], cmd[cmd.index("--exp") + 1]
        key = (ds,) + tag(exp)
        if key in seen:
            continue
        seen.add(key)
        prep = [sys.executable] + [c for c in cmd[len(launcher):] if c != "--past_only"] + ["--prepare_only"]
        print(f"[prepare cache] {ds} / {exp}", flush=True)
        subprocess.call(prep)


def run_sequential(jobs, a):
    durations, start_all = [], time.time()
    for i, (run, cmd) in enumerate(jobs, 1):
        done = i - 1
        bar = "#" * int(30 * done / len(jobs))
        eta = f"{(sum(durations) / len(durations)) * (len(jobs) - done) / 3600:.1f}h" if durations else "?"
        print(f"\n{'=' * 78}\nPHASE {a.phase} PROGRESS [{bar:<30}] {done}/{len(jobs)} runs done | "
              f"elapsed {(time.time() - start_all) / 3600:.1f}h | ETA {eta}\n"
              f"NOW: {run}\n{' '.join(cmd)}\n{'=' * 78}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd)
        durations.append(time.time() - t0)
        print(f"=== {run} finished: exit={rc} ({durations[-1] / 60:.1f} min)", flush=True)
        if rc != 0:
            record_failure(a, run, cmd)


def last_progress_line(path, nbytes=4096):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            txt = f.read().decode("utf-8", "ignore")
    except OSError:
        return ""
    parts = [p.strip() for p in txt.replace("\r", "\n").split("\n") if p.strip()]
    return parts[-1][:150] if parts else ""


def run_parallel(jobs, a):
    """Run several jobs at once on the same GPU. Each run writes its full output (tqdm included)
    to runs/logs/<run>.log; this window prints a status table every --status_every seconds."""
    log_dir = os.path.join(a.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    threads = a.threads_per_run or max(1, (os.cpu_count() or 8) // a.parallel)
    queue, running, durations, n_done, n_fail = list(jobs), [], [], 0, 0
    start_all, last_status = time.time(), 0.0
    print(f"logs: {log_dir}/<run>.log   (follow one with: tail -f {log_dir}/<run>.log)\n"
          f"CPU threads per run: {threads}", flush=True)
    while queue or running:
        while queue and len(running) < a.parallel:
            run, cmd = queue.pop(0)
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
            fh = open(os.path.join(log_dir, f"{run}.log"), "w")
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running.append(dict(run=run, cmd=cmd, proc=proc, fh=fh, t0=time.time()))
            print(f"[{time.strftime('%H:%M:%S')}] START {run}", flush=True)
        time.sleep(15)
        for r in list(running):
            rc = r["proc"].poll()
            if rc is None:
                continue
            r["fh"].close()
            running.remove(r)
            durations.append(time.time() - r["t0"])
            n_done += 1
            if rc != 0:
                n_fail += 1
                record_failure(a, r["run"], r["cmd"])
            print(f"[{time.strftime('%H:%M:%S')}] END   {r['run']} exit={rc} ({durations[-1] / 60:.1f} min)", flush=True)
        if time.time() - last_status > a.status_every or (not queue and not running):
            last_status = time.time()
            total = len(jobs)
            bar = "#" * int(30 * n_done / total)
            if durations:
                eta = sum(durations) / len(durations) * (total - n_done) / a.parallel / 3600
                eta_s = f"{eta:.1f}h"
            else:
                eta_s = "?"
            print(f"\n{'=' * 90}\nPHASE {a.phase} [{bar:<30}] done {n_done}/{total} (failed {n_fail}) | "
                  f"running {len(running)} | queued {len(queue)} | elapsed {(time.time() - start_all) / 3600:.1f}h"
                  f" | ETA {eta_s}", flush=True)
            for r in running:
                line = last_progress_line(os.path.join(log_dir, f"{r['run']}.log"))
                print(f"  {r['run']:<40} {(time.time() - r['t0']) / 60:6.1f} min | {line}", flush=True)
            print("=" * 90, flush=True)

if __name__ == "__main__":
    main()

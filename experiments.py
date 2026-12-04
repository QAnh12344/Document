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

    print(f"Phase {a.phase}: {len(jobs)} runs to do")
    durations, start_all = [], time.time()
    for i, (run, cmd) in enumerate(jobs, 1):
        done = i - 1
        bar = "#" * int(30 * done / max(len(jobs), 1))
        eta = f"{(sum(durations) / len(durations)) * (len(jobs) - done) / 3600:.1f}h" if durations else "?"
        print(f"\n{'=' * 78}\nPHASE {a.phase} PROGRESS [{bar:<30}] {done}/{len(jobs)} runs done | "
              f"elapsed {(time.time() - start_all) / 3600:.1f}h | ETA {eta}\n"
              f"NOW: {run}\n{' '.join(cmd)}\n{'=' * 78}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd)
        durations.append(time.time() - t0)
        print(f"=== {run} finished: exit={rc} ({durations[-1] / 60:.1f} min)", flush=True)
        if rc != 0:
            with open(os.path.join(a.out_dir, "failed_runs.txt"), "a") as f:
                f.write(f"{run}\t{' '.join(cmd)}\n")


if __name__ == "__main__":
    main()

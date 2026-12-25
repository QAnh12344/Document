#!/usr/bin/env python
"""
run_v4.py - the experiments of the revised paper, one phase per CLAIM of the paper (and the reviewer comments it
answers). One job at a time in the FOREGROUND (logs live in the terminal), finished runs are skipped,
results already in runs_v3/ (pna, pna_dev on Small_HI / Small_LI, same code) are REUSED, not retrained.
Writes only to new folders (runs_v5, runs_mega_v4, runs_gfp_v4, runs_exstraqt_v4, feats_v4, cache_v4, analysis_v4).

  python run_v4.py --list                                       # phases, claims, number of trainings
  python run_v4.py --phase C0 C1 --mega_repo mega_repo_v4       # one or several phases
  python run_v4.py --phase C1 --smoke --datasets Small_HI --seeds 0 --mega_repo mega_repo_v4   # quick test
  python run_v4.py --phase C3 --dry_run                         # print the commands only

Claims of the paper:
  C1  PNA + 11 deviation descriptors beats the strongest methods under ONE protocol      (R1.4, R1.5)
  C2  the descriptors are a plug-in input: they also improve a different strong backbone   (R2.1)
  C3  the context must enter as INPUT; used as a gate (manuscript) it gives little          (R1.2, R2.1)
  C4  where the gain comes from (pairs with history) and which descriptors matter          (R1.3, R2.3)
  C5  no leakage / no batch dependence (past-only, sampling sensitivity)                   (R1.1, R2.4)
  C6  a second, harder dataset (TransXion, KDD 2026)                                       (R2.2)
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time

PY = sys.executable
SMALL = ["Small_HI", "Small_LI"]
ALL4 = ["Small_HI", "Small_LI", "Medium_HI", "Medium_LI"]
NEW = ["TransXion"]

# every phase = list of jobs; job kinds: features | train | mega | trees | posthoc
PHASES = {
    "C0": dict(claim="(input) the 11 causal descriptors of every transaction + coverage statistics (R1.3)",
               jobs=[dict(kind="features", datasets=ALL4 + NEW)]),
    "C1": dict(claim="C1: our model vs the strongest methods, one protocol, four IBM datasets (R1.4, R1.5)",
               jobs=[dict(kind="train", datasets=ALL4, exps=["pna", "pna_dev"]),
                     dict(kind="train", datasets=ALL4, exps=["salt"]),                       # SOTA 2026
                     dict(kind="mega", datasets=ALL4, models=["MEGA-PNA", "Multi-FraudGT"], pdc=["none"]),
                     dict(kind="trees", datasets=ALL4, pdc=["none"])]),                      # GFP, ExSTraQt
    "C2": dict(claim="C2: the descriptors as a plug-in input of another strong backbone (MEGA-PNA, official code)",
               jobs=[dict(kind="mega", datasets=ALL4, models=["MEGA-PNA"], pdc=["dev"])]),
    "C3": dict(claim="C3: input vs gate: manuscript in-batch gate; the same 11 descriptors used as a gate (R1.2)",
               jobs=[dict(kind="train", datasets=ALL4, exps=["pbcc_inbatch", "pbcc_dev"])]),
    "C3f": dict(claim="C3 (R1.2 controls): the same 11 descriptors as FiLM (scale + shift of each edge message) and "
                      "as a scalar gate AFTER LayerNorm (where LN cannot cancel the scaling); recommended --seeds 0",
                jobs=[dict(kind="train", datasets=ALL4, exps=["film_dev", "pbcc_postln_dev"])]),
    "C4": dict(claim="C4: which descriptors matter: leave-group-out (Small_HI) + permutation importance of each of "
                     "the 11 (all datasets, no training); strata are computed in C7 (R1.3, R2.3)",
               jobs=[dict(kind="train", datasets=["Small_HI"],
                          exps=["pna_dev_no_amount", "pna_dev_no_time", "pna_dev_no_fmtcur"]),
                     dict(kind="posthoc", cmd="perm", datasets=ALL4, exps=["pna_dev"])]),
    "C4x": dict(claim="C4 (detail, optional): leave-ONE-out over each of the 11 descriptors (R1.3 / R2.3: ablation of "
                      "every descriptor); recommended with --seeds 0 to keep it cheap",
                jobs=[dict(kind="train", datasets=SMALL, exps=[f"pna_dev_loo_{d}" for d in (
                    "first_tx", "n_past", "z_dev", "z_vs_last", "z_new_max", "z_new_min", "gap_now", "gap_dev",
                    "cur_changed", "fmt_changed", "fmt_usual")])]),
    "C4m": dict(claim="C4 on Medium (optional): leave-group-out amount / time / format on Medium_HI and Medium_LI "
                      "(R1.5: ablations on all datasets); recommended with --seeds 0",
                jobs=[dict(kind="train", datasets=["Medium_HI", "Medium_LI"],
                           exps=["pna_dev_no_amount", "pna_dev_no_time", "pna_dev_no_fmtcur"])]),
    "C5": dict(claim="C5: leakage: fully past-only protocol + sampling sensitivity of pna_dev vs the in-batch gate "
                     "(R1.1, R2.4)",
               jobs=[dict(kind="train", datasets=["Small_HI"], exps=["pna", "pna_dev"], past_only=True),
                     dict(kind="posthoc", cmd="sampling", datasets=["Small_HI"], exps=["pna_dev", "pbcc_inbatch"])]),
    "C5x": dict(claim="C5 on the other datasets (R1.1, R2.4): past-only pna / pna_dev and sampling sensitivity; "
                      "recommended --seeds 0",
                jobs=[dict(kind="train", datasets=["Small_LI", "Medium_HI", "Medium_LI"], exps=["pna", "pna_dev"],
                           past_only=True),
                      dict(kind="posthoc", cmd="sampling", datasets=["Small_LI", "Medium_HI", "Medium_LI"],
                           exps=["pna_dev", "pbcc_inbatch"])]),
    "C6": dict(claim="C6: TransXion (KDD 2026): PNA, PNA+descriptors, SALT, MEGA-PNA (R2.2)",
               jobs=[dict(kind="features", datasets=NEW),
                     dict(kind="train", datasets=NEW, exps=["pna", "pna_dev", "salt"]),
                     dict(kind="mega", datasets=NEW, models=["MEGA-PNA"], pdc=["none"])]),
    "C7": dict(claim="all tables and significance tests from the saved predictions", jobs=[dict(kind="analysis")]),
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run(cmd, a):
    line = " ".join(shlex.quote(c) for c in cmd)
    if a.dry_run:
        print(line)
        return 0
    log(f"RUN {line}")
    t0 = time.time()
    rc = subprocess.call(cmd)
    log(f"exit {rc} after {(time.time() - t0) / 3600:.2f} h")
    return rc


def csv_of(a, ds):
    path = a.csv_template.format(dataset=ds)
    if not os.path.exists(path) and not a.dry_run:
        log(f"WARNING: {path} not found (convert the dataset first, see README_v4.md)")
    return path


def out_dir(a):
    return a.out_dir + ("_smoke" if a.smoke else "")


def done(a, run_name, force_own=False):
    dirs = [out_dir(a)] + ([] if (force_own or a.smoke) else a.reuse)
    return any(os.path.exists(os.path.join(d, "results", f"{run_name}.json")) for d in dirs)


def train_cmd(a, ds, exp, s, past_only=False):
    base = [PY, "train_v4.py"] if a.gpus <= 1 else ["torchrun", f"--nproc_per_node={a.gpus}", "train_v4.py"]
    cmd = base + ["--csv", csv_of(a, ds), "--dataset", ds, "--exp", exp, "--seed", str(s), "--out_dir", a.out_dir,
                  "--cache_dir", a.cache_dir, "--old_cache", *a.old_cache, "--select_metric", "pr_auc"]
    if a.config_pt and os.path.exists(a.config_pt):
        cmd += ["--config_pt", a.config_pt]
    if past_only:
        cmd.append("--past_only")
    if a.smoke:
        cmd.append("--smoke")
    return cmd + shlex.split(a.train_args)


def job_cmds(job, a):
    k = job["kind"]
    datasets = [d for d in job.get("datasets", []) if not a.datasets or d in a.datasets]
    seeds = a.seeds
    if k == "features":
        for ds in datasets:
            if not os.path.exists(os.path.join("feats_v4", f"{ds}_pdc.npz")):
                yield [PY, "features_v4.py", "--csv", csv_of(a, ds), "--dataset", ds, "--cache_dir", a.cache_dir,
                       "--old_cache", *a.old_cache]
    elif k == "train":
        for ds in datasets:
            for exp in job["exps"]:
                for s in seeds:
                    tag = "__past" if job.get("past_only") else ""
                    if not done(a, f"{ds}__{exp}{tag}__s{s}"):
                        yield train_cmd(a, ds, exp, s, job.get("past_only", False))
    elif k == "mega":
        if not datasets:
            return
        if not os.path.isdir(a.mega_repo) and not a.dry_run:
            log(f"skip official baselines: {a.mega_repo} not found (pass --mega_repo, see README_v4.md)")
            return
        groups = [(datasets, job["models"], job["pdc"], list(seeds))]
        if a.parallel > 1:            # one MEGA run per command, so that several can run at the same time
            groups = [([d], [m], [p], [s]) for d in datasets for m in job["models"] for p in job["pdc"] for s in seeds]
        for ds_, models_, pdc_, seeds_ in groups:
            cmd = [PY, "mega_v4.py", "--mega_repo", a.mega_repo, "--csv_template", a.csv_template, "--datasets",
                   *ds_, "--models", *models_, "--pdc", *pdc_, "--seeds", *map(str, seeds_)]
            if a.dry_run:
                cmd.append("--dry_run")
            if a.mega_max_epoch and not a.smoke:
                cmd += ["--max_epoch", str(a.mega_max_epoch)]
            if a.mega_workers:
                cmd += ["--num_workers", str(a.mega_workers)]
            if a.smoke:
                cmd += ["--max_epoch", "1", "--out_dir", "runs_mega_v4_smoke", "--extra_opts", "train.iter_per_epoch",
                        "10"]
            yield cmd
    elif k == "trees":
        for ds in datasets:
            yield [PY, "gfp_v5.py", "--csv", csv_of(a, ds), "--dataset", ds, "--pdc", *job["pdc"],
                   "--seeds", *map(str, seeds)] + (["--trials", "2", "--out_dir", "runs_gfp_v4_smoke"] if a.smoke else []) \
                + (["--threads", str(a.tree_threads)] if a.tree_threads else [])
            if not a.smoke:
                size, rate = ds.split("_") if "_" in ds else (ds, "")
                raw = a.raw_template.format(raw=f"{rate}-{size}")
                for pdc in job["pdc"]:
                    name = "exstraqt" if pdc == "none" else "exstraqt_pdc"
                    if all(done(a, f"{ds}__{name}__s{s}") or
                           os.path.exists(os.path.join("runs_exstraqt_v4", "results", f"{ds}__{name}__s{s}.json"))
                           for s in seeds):
                        continue                    # already in runs_exstraqt/ (your earlier ExSTraQt runs)
                    yield [PY, "exstraqt_v4.py", "--csv", csv_of(a, ds), "--dataset", ds, "--pdc", pdc,
                           "--seeds", *map(str, seeds), "--xgb_device", "cuda"] + \
                          (["--raw_csv", raw] if os.path.exists(raw) else []) + \
                          (["--n_jobs", str(a.tree_threads)] if a.tree_threads else [])
    elif k == "posthoc":
        # needs the full checkpoint of train_v4.py; a model reused from runs_v3 has none -> seed 0 is trained here
        for ds in datasets:
            for exp in job["exps"]:
                for s in seeds:
                    if os.path.exists(os.path.join(a.out_dir, "posthoc", f"{ds}__{exp}__s{s}__{job['cmd']}.json")):
                        continue
                    run_name = f"{ds}__{exp}__s{s}"
                    own = os.path.exists(os.path.join(a.out_dir, "results", f"{run_name}.json"))
                    if not own and done(a, run_name):
                        # reused from runs_v3 (no full checkpoint there): retrain seed 0 only, for the analysis
                        if s != 0:
                            continue
                        yield train_cmd(a, ds, exp, s)
                    yield [PY, "posthoc_v4.py", job["cmd"], "--csv", csv_of(a, ds), "--dataset", ds, "--exp", exp,
                           "--seed", str(s), "--runs", a.out_dir, "--cache_dir", a.cache_dir,
                           "--old_cache", *a.old_cache]
    elif k == "analysis":
        yield from analysis_cmds(a)


def analysis_cmds(a):
    A = [PY, "analyze_v4.py"]
    R = ["--runs", *a.reuse, a.out_dir, "runs_mega_v4", "runs_gfp_v4", "runs_exstraqt_v4"]
    ds = ALL4 + [d for d in NEW if os.path.exists(os.path.join("feats_v4", f"{d}_pdc.npz"))]
    main = ["pna", "pna_dev", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB", "exstraqt", "MEGA-PNA_pdc"]
    # C1: main table (all test days and without the IBM tail), alert budgets + calibration (R1.5)
    yield A + ["table"] + R + ["--datasets", *ds, "--exps", *main, "--tag", "C1_main"]
    yield A + ["table"] + R + ["--datasets", *ds, "--exps", *main, "--subset", "normal", "--tag", "C1_main"]
    yield A + ["table"] + R + ["--datasets", *ds, "--exps", *main, "--tag", "C1_budget_calib", "--metrics",
                               "prec_at_0.0005", "rec_at_0.0005", "prec_at_0.001", "rec_at_0.001",
                               "recall_at_p80", "recall_at_p90", "ece", "brier"]
    for d in ds:
        for metric in ("ap", "f1_tuned"):
            # C1 significance: ours vs every method; C2: MEGA-PNA + descriptors vs MEGA-PNA
            yield A + ["compare"] + R + ["--dataset", d, "--ref", "pna_dev", "--metric", metric, "--tag", "C1",
                                         "--exps", "pna", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB", "exstraqt"]
            yield A + ["compare"] + R + ["--dataset", d, "--ref", "MEGA-PNA_pdc", "--exps", "MEGA-PNA",
                                         "--metric", metric, "--tag", "C2"]
            # C4: is the gain significant inside each pair-history bucket?
            for sub in ("k=0", "k=1-4", "k>=5"):
                yield A + ["compare"] + R + ["--dataset", d, "--ref", "pna_dev", "--exps", "pna", "--metric", metric,
                                             "--subset", sub, "--tag", "C4_strata"]
    # C3
    yield A + ["table"] + R + ["--datasets", *ALL4, "--exps", "pna", "pna_dev", "pbcc_inbatch", "pbcc_dev",
                               "pbcc_postln_dev", "film_dev", "--tag", "C3_input_vs_gate"]
    yield A + ["table"] + R + ["--datasets", *ALL4, "--exps", "GFP-XGB", "GFP-XGB_pdc", "--tag", "C3_trees_with_descriptors"]
    # C4
    yield A + ["strata", "--by", "history"] + R + ["--datasets", *ds, "--exps", "pna", "pna_dev", "salt", "MEGA-PNA",
                                                   "MEGA-PNA_pdc", "--metrics", "ap", "f1_tuned", "f1"]
    yield A + ["strata", "--by", "degree"] + R + ["--datasets", *ds, "--exps", "pna", "pna_dev", "salt", "MEGA-PNA",
                                                  "--metrics", "ap", "f1"]
    yield A + ["table"] + R + ["--datasets", "Small_HI", "Medium_HI", "Medium_LI", "--exps", "pna", "pna_dev",
                               "pna_dev_no_amount", "pna_dev_no_time", "pna_dev_no_fmtcur", "--tag", "C4_groups"]
    yield A + ["table"] + R + ["--datasets", *SMALL, "--exps", "pna_dev", *[f"pna_dev_loo_{d}" for d in (
        "first_tx", "n_past", "z_dev", "z_vs_last", "z_new_max", "z_new_min", "gap_now", "gap_dev", "cur_changed",
        "fmt_changed", "fmt_usual")], "--tag", "C4x_loo"]
    yield A + ["perm", "--runs", a.out_dir, "--datasets", *ALL4, "--exps", "pna_dev"]
    yield A + ["corr", "--datasets", *ds]
    # C5
    yield A + ["table", "--runs", *a.reuse, a.out_dir, "--datasets", *ALL4, "--exps", "pna", "pna_dev",
               "pna@past", "pna_dev@past", "--tag", "C5_past_only"]
    yield A + ["sampling", "--runs", a.out_dir, "--datasets", *ALL4, "--exps", "pna_dev", "pbcc_inbatch"]
    yield A + ["tail"] + R + ["--datasets", *ALL4, "--exps", "pna", "pna_dev", "salt", "MEGA-PNA", "Multi-FraudGT",
                              "--metrics", "ap", "f1_tuned"]


# ---------------------------------------------------------------------------
# parallel execution (--parallel N): N commands at the same time, logs of every run printed live in this terminal
# with a [tag] prefix; a new run starts only if enough RAM is free; one MEGA run per dataset processes the data
# first (the others of that dataset wait), so two processes never build MEGA's cache of the same dataset together
# ---------------------------------------------------------------------------
def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _stat(path, key):
    txt = _read(path) or ""
    for line in txt.splitlines():
        k, _, v = line.partition(" ")
        if k == key:
            return int(v)
    return 0


def mem_available_gb():
    """free RAM in GB = the smaller of the machine's MemAvailable and the container (cgroup) limit minus its usage;
    in a container /proc/meminfo shows the whole host, so the cgroup limit is the one that matters"""
    best = float("inf")
    txt = _read("/proc/meminfo") or ""
    for line in txt.splitlines():
        if line.startswith("MemAvailable:"):
            best = int(line.split()[1]) / 1024 ** 2
    lim, cur = _read("/sys/fs/cgroup/memory.max"), _read("/sys/fs/cgroup/memory.current")          # cgroup v2
    if lim and cur and lim != "max":
        free = int(lim) - int(cur) + _stat("/sys/fs/cgroup/memory.stat", "inactive_file")
        best = min(best, free / 1024 ** 3)
    else:                                                                                          # cgroup v1
        lim, cur = _read("/sys/fs/cgroup/memory/memory.limit_in_bytes"), _read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        if lim and cur and int(lim) < 1 << 60:
            free = int(lim) - int(cur) + _stat("/sys/fs/cgroup/memory/memory.stat", "total_inactive_file")
            best = min(best, free / 1024 ** 3)
    return best


def gpu_free_gb(gpu):
    """free memory of one GPU in GB (nvidia-smi); inf if it cannot be read"""
    if gpu is None:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        gpu = vis if vis else "0"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i",
                              str(gpu)], capture_output=True, text=True, timeout=20).stdout.strip()
        return float(out.splitlines()[0]) / 1024
    except Exception:
        return float("inf")


def cmd_tag(cmd):
    def val(flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd else ""
    script = os.path.basename(next((c for c in cmd if c.endswith(".py")), "job"))
    if script in ("gfp_v4.py", "gfp_v5.py", "exstraqt_v4.py"):
        return f"{val('--dataset')}|{script.split('_')[0]}|pdc {val('--pdc')}"
    if "mega_v4.py" in script:
        return f"{val('--datasets')}|{val('--models')}|{val('--pdc')}|s{val('--seeds')}"
    if "posthoc_v4.py" in script:
        i = next(k for k, c in enumerate(cmd) if c.endswith("posthoc_v4.py"))
        return f"{val('--dataset')}|{val('--exp')}|s{val('--seed')}|{cmd[i + 1]}"
    return f"{val('--dataset')}|{val('--exp') or script.replace('_v4.py', '')}|s{val('--seed') or val('--seeds')}"


MEGA_READY = set()          # datasets whose MEGA graph is known to be built (a MEGA run on it ended fine)


def mega_needs_processing(a, cmd):
    """dataset name if MEGA may still have to build its processed graph for this run, else None.
    PyG writes pre_transform.pt only after process() has finished, so its presence means 'built'."""
    if "mega_v4.py" not in " ".join(cmd):
        return None
    ds = cmd[cmd.index("--datasets") + 1]
    if ds in MEGA_READY:
        return None
    pdir = os.path.join("mega_data_v3", "AML", ds.replace("_", "-"), "processed_v3")
    if os.path.exists(os.path.join(pdir, "pre_transform.pt")):
        MEGA_READY.add(ds)
        return None
    return ds


def run_key(cmd):
    """identity of a run, the same whichever terminal started it (None for other commands)"""
    script = next((os.path.basename(c) for c in cmd if c.endswith(".py")), None)
    if script not in ("train_v4.py", "mega_v4.py", "posthoc_v4.py"):
        return None

    def val(flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else ""
    if script == "train_v4.py":
        return (script, val("--dataset"), val("--exp"), val("--seed"), "--past_only" in cmd)
    if script == "mega_v4.py":
        return (script, val("--datasets"), val("--models"), val("--pdc"), val("--seeds"))
    i = next(k for k, c in enumerate(cmd) if c.endswith("posthoc_v4.py"))
    return (script, cmd[i + 1] if i + 1 < len(cmd) else "", val("--dataset"), val("--exp"), val("--seed"))


def running_elsewhere():
    """run keys of every process on this machine (other terminals included, also old run_v4.py versions)"""
    keys = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                parts = [x.decode(errors="ignore") for x in f.read().split(b"\0") if x]
        except OSError:
            continue
        if parts:
            k = run_key(parts)
            if k is not None:
                keys.add(k)
    return keys


def finished_now(a, cmd):
    """a train run finished (by another terminal) after this list was made"""
    k = run_key(cmd)
    if not k or k[0] != "train_v4.py":
        return False
    return done(a, f"{k[1]}__{k[2]}{'__past' if k[4] else ''}__s{k[3]}")


def run_parallel(cmds, a):
    import threading
    cmds = list(cmds)
    if not cmds:
        return 0
    if a.dry_run:
        for c in cmds:
            print(" ".join(shlex.quote(x) for x in c))
        return 0
    log(f"{len(cmds)} runs, up to {a.parallel} at the same time")
    lock = threading.Lock()
    running, failed = [], []
    busy_ds = set()
    gpu_ids = a.gpu_ids or [None]
    started = 0

    os.makedirs(a.log_dir, exist_ok=True)

    def pump(proc, tag, path):
        """every line of the run -> its own log file; on screen: normal lines at once, progress-bar updates
        (tqdm rewrites its line with \\r, which a plain readline would hold back until the epoch ends)
        at most once every --progress_every seconds per run"""
        fd, buf, last = proc.stdout.fileno(), b"", 0.0
        with open(path, "a", buffering=1, errors="replace") as lf:
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                buf += chunk
                while True:
                    cut = [i for i in (buf.find(b"\n"), buf.find(b"\r")) if i >= 0]
                    if not cut:
                        break
                    i = min(cut)
                    line, sep, buf = buf[:i].decode(errors="replace").rstrip(), buf[i:i + 1], buf[i + 1:]
                    if not line.strip():
                        continue
                    lf.write(line + "\n")
                    if sep == b"\r":
                        now = time.time()
                        if now - last < a.progress_every:
                            continue
                        last = now
                    with lock:
                        print(f"[{tag}] {line}", flush=True)
            if buf.strip():
                lf.write(buf.decode(errors="replace") + "\n")
        proc.stdout.close()

    last_wait = 0.0

    pending = list(cmds)
    last_start = 0.0
    while pending or running:
        # finished ones
        for item in list(running):
            proc, tag, th, ds = item
            if proc.poll() is not None:
                th.join()
                running.remove(item)
                busy_ds.discard(ds)
                if ds is not None and proc.returncode == 0:
                    MEGA_READY.add(ds)
                with lock:
                    log(f"[{tag}] finished with exit code {proc.returncode}")
                if proc.returncode != 0:
                    failed.append(tag)
                    if a.stop_on_error:
                        pending.clear()
        # start new ones
        next_gpu = gpu_ids[started % len(gpu_ids)]
        ram, gfree = (mem_available_gb(), gpu_free_gb(next_gpu)) if pending else (0, 0)
        slot_ok = len(running) < a.parallel and time.time() - last_start >= a.stagger
        if pending and slot_ok and (ram < a.min_free_gb or gfree < a.min_free_gpu_gb) \
                and time.time() - last_wait > 120:
            last_wait = time.time()
            with lock:
                log(f"WAIT: {len(running)} running, {len(pending)} waiting - RAM free {ram:.0f} GB "
                    f"(need {a.min_free_gb:.0f}), GPU free {gfree:.0f} GB (need {a.min_free_gpu_gb:.0f})")
        if pending and slot_ok and ram >= a.min_free_gb and gfree >= a.min_free_gpu_gb:
            elsewhere = running_elsewhere()
            mega_elsewhere = {k[1] for k in elsewhere if k[0] == "mega_v4.py"}
            for i, c in enumerate(list(pending)):
                if run_key(c) in elsewhere or finished_now(a, c):
                    pending.remove(c)             # another terminal is running it / has finished it
                    with lock:
                        log(f"SKIP [{cmd_tag(c)}] already running or finished in another terminal")
                    continue
                ds = mega_needs_processing(a, c)
                if ds is not None and (ds in busy_ds or ds in mega_elsewhere):
                    continue                      # that dataset's MEGA cache is being built by another run
                pending.remove(c)
                gpu = gpu_ids[started % len(gpu_ids)]
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation
                if gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                tag = cmd_tag(c) + (f"|gpu{gpu}" if gpu is not None else "")
                lpath = os.path.join(a.log_dir, re.sub(r"[^A-Za-z0-9_.-]+", "_", tag) + ".log")
                with lock:
                    log(f"START [{tag}] (RAM free {ram:.0f} GB, GPU free {gfree:.0f} GB) log: {lpath}")
                    log(f"      {' '.join(shlex.quote(x) for x in c)}")
                proc = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, env=env)
                th = threading.Thread(target=pump, args=(proc, tag, lpath), daemon=True)
                th.start()
                if ds is not None:
                    busy_ds.add(ds)
                running.append((proc, tag, th, ds))
                started += 1
                last_start = time.time()
                break
        time.sleep(2)
    if failed:
        log(f"{len(failed)} run(s) failed: {failed} - run the same command again to retry only these")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# --machine 1 / --machine 2: the whole share of one machine in ONE command and ONE pool of --parallel slots
# (seed sets as agreed: main results 3 seeds, C3 / C4m / C4x 1 seed). Order = priority: the long Medium runs first.
# GFP / ExSTraQt run beside the pool, one after another, pinned to their own CPU cores (taskset).
# ---------------------------------------------------------------------------
S3, S1 = [0, 1, 2], [0]
PLANS = {
    1: dict(train=[(["C1"], ["Medium_HI"], S1),                       # main result of Medium_HI first
                   (["C1", "C2"], ["Medium_HI"], S3),
                   (["C1", "C2", "C3", "C4", "C5"], ["Small_HI"], S3),
                   (["C3", "C4m"], ["Medium_HI"], S1),
                   (["C4x"], ["Small_HI"], S1)],
            posthoc=[(["C4"], ["Medium_HI", "Small_HI"], S3), (["C5"], ["Small_HI"], S3)],
            trees=[(["C1"], ["Small_HI", "Small_LI", "Medium_HI", "Medium_LI"], S3)]),
    2: dict(train=[(["C1"], ["Medium_LI"], S1),
                   (["C1", "C2"], ["Medium_LI"], S3),
                   (["C1", "C2", "C3"], ["Small_LI"], S3),
                   (["C6"], ["TransXion"], S3),
                   (["C3", "C4m"], ["Medium_LI"], S1),
                   (["C4x"], ["Small_LI"], S1)],
            posthoc=[(["C4"], ["Medium_LI", "Small_LI"], S3)],
            trees=[]),
}


def plan_cmds(a, groups, kinds):
    """commands of (phases, datasets, seeds) groups, in order, without duplicates"""
    out, seen = [], set()
    keep_ds, keep_seeds = a.datasets, a.seeds
    for phases, dss, seeds in groups:
        a.datasets, a.seeds = dss, seeds
        for n in phases:
            for j in PHASES[n]["jobs"]:
                if j["kind"] not in kinds:
                    continue
                for c in job_cmds(j, a):
                    key = run_key(c) or tuple(c)
                    if key not in seen:
                        seen.add(key)
                        out.append(c)
    a.datasets, a.seeds = keep_ds, keep_seeds
    return out


def split_posthoc(cmds):
    """posthoc jobs may first retrain seed 0 (model reused from runs_v3 has no checkpoint): trainings go first"""
    tr = [c for c in cmds if any(x.endswith("train_v4.py") for x in c)]
    return tr, [c for c in cmds if c not in tr]


def run_machine(a):
    import copy
    import threading
    plan = PLANS[a.machine]
    log(f"===== machine {a.machine}: --parallel {a.parallel}, RAM free >= {a.min_free_gb} GB, "
        f"GPU free >= {a.min_free_gpu_gb} GB, {a.stagger:.0f} s between starts")
    log(f"now: RAM free {mem_available_gb():.0f} GB, GPU free {gpu_free_gb(None):.0f} GB; logs of every run in {a.log_dir}/")
    feats = plan_cmds(a, plan["train"], ("features",))
    for c in feats:                                     # TransXion descriptors (fast, before its trainings)
        run(c, a)
    tree_thread = None
    if plan["trees"] and not a.no_trees:
        ta = copy.copy(a)
        ta.parallel, ta.stagger = 1, 0
        ta.tree_threads = a.tree_threads or 48
        trees = plan_cmds(ta, plan["trees"], ("trees",))
        trees = [["taskset", "-c", f"0-{ta.tree_threads - 1}"] + c for c in trees]
        if trees:
            log(f"GFP / ExSTraQt: {len(trees)} commands, one after another, on CPU cores 0-{ta.tree_threads - 1}")
            tree_thread = threading.Thread(target=run_parallel, args=(trees, ta))
            tree_thread.start()
    rc = run_parallel(plan_cmds(a, plan["train"], ("train", "mega")), a)
    retrain, post = split_posthoc(plan_cmds(a, plan["posthoc"], ("posthoc",)))
    rc |= run_parallel(retrain, a)
    _, post = split_posthoc(plan_cmds(a, plan["posthoc"], ("posthoc",)))   # rebuilt: checkpoints exist now
    rc |= run_parallel(post, a)
    if tree_thread is not None:
        log("waiting for GFP / ExSTraQt to finish")
        tree_thread.join()
    log(f"===== machine {a.machine} finished" + (" (some runs failed: run the same command again)" if rc else ""))


def n_trainings(ph):
    n = 0
    for j in ph["jobs"]:
        if j["kind"] == "train":
            n += len(j["datasets"]) * len(j["exps"]) * 3
        elif j["kind"] == "mega":
            n += len(j["datasets"]) * len(j["models"]) * len(j["pdc"]) * 3
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", default=[])
    ap.add_argument("--machine", type=int, default=0,
                    help="1 or 2: run the whole share of that machine (see PLANS) in one command")
    ap.add_argument("--log_dir", default="logs_v5", help="full log of every run (one file per run)")
    ap.add_argument("--progress_every", type=float, default=60.0,
                    help="seconds between two progress-bar lines of one run on screen (all of them go to its log)")
    ap.add_argument("--no_trees", action="store_true", help="with --machine: do not run GFP / ExSTraQt")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--csv_template", default="data/{dataset}.csv")
    ap.add_argument("--datasets", nargs="+", default=None, help="restrict every job to these datasets")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out_dir", default="runs_v5")
    ap.add_argument("--reuse", nargs="*", default=["runs_v3", "runs_exstraqt"],
                    help="finished runs found here are not retrained (read only); also read by the analysis")
    ap.add_argument("--cache_dir", default="cache_v4")
    ap.add_argument("--old_cache", nargs="*", default=["cache", "cache_v3"])
    ap.add_argument("--mega_repo", default="mega_repo", help="the clone already patched for v3 (reused as is)")
    ap.add_argument("--mega_max_epoch", type=int, default=0,
                    help="cap the epochs of the official MEGA / Multi-FraudGT configs (0 = official 400 / 500)")
    ap.add_argument("--mega_workers", type=int, default=0,
                    help="data-loading workers for MEGA / Multi-FraudGT (official configs use 2 for MEGA-PNA; 0 = keep)")
    ap.add_argument("--config_pt", default="config.pt", help="your config.pt (hyper-parameters); used if it exists")
    ap.add_argument("--raw_template", default="data/{raw}_Trans.csv",
                    help="IBM raw files for ExSTraQt bank features, {raw} = HI-Small, LI-Small, HI-Medium, LI-Medium")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--train_args", default="")
    ap.add_argument("--smoke", action="store_true", help="1 epoch / few batches per run, outputs in *_smoke folders")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--stop_on_error", action="store_true")
    ap.add_argument("--parallel", type=int, default=1,
                    help="run this many jobs at the same time (logs prefixed with [dataset|exp|seed])")
    ap.add_argument("--gpu_ids", type=int, nargs="*", default=[],
                    help="with --parallel: give the jobs these GPUs in turn (e.g. 0 1); empty = inherit")
    ap.add_argument("--min_free_gb", type=float, default=40.0,
                    help="with --parallel: start a new job only if at least this much RAM is available")
    ap.add_argument("--tree_threads", type=int, default=0,
                    help="CPU threads of GFP / ExSTraQt (default: almost all cores, which starves the GNN loaders "
                         "running next to them; e.g. 48)")
    ap.add_argument("--min_free_gpu_gb", type=float, default=50.0,
                    help="with --parallel: start a new job only if the GPU has at least this much free memory")
    ap.add_argument("--stagger", type=float, default=60.0,
                    help="with --parallel: seconds between two job starts (data loading peaks do not add up)")
    ap.add_argument("--kinds", nargs="*", default=[],
                    help="run only these job kinds: features train mega trees posthoc analysis (e.g. --kinds trees)")
    ap.add_argument("--skip_kinds", nargs="*", default=[],
                    help="skip these job kinds (e.g. --skip_kinds trees: GFP / ExSTraQt run in their own terminal)")
    a = ap.parse_args()
    if a.machine:
        if a.machine not in PLANS:
            raise SystemExit("--machine 1 or 2")
        if a.parallel <= 1:
            a.parallel = 8
        if a.dry_run:
            for c in plan_cmds(a, PLANS[a.machine]["train"], ("features", "train", "mega")):
                print(" ".join(c))
            print("# post-hoc (after the trainings):")
            for c in plan_cmds(a, PLANS[a.machine]["posthoc"], ("posthoc",)):
                print(" ".join(c))
            if PLANS[a.machine]["trees"]:
                print("# GFP / ExSTraQt (beside the pool):")
                for c in plan_cmds(a, PLANS[a.machine]["trees"], ("trees",)):
                    print(" ".join(c))
            return
        run_machine(a)
        return
    if a.list or not a.phase:
        tot = 0
        for k, ph in PHASES.items():
            n = n_trainings(ph)
            tot += n
            print(f"{k}  {ph['claim']}\n    ~{n} GNN trainings (3 seeds)")
        print(f"total ~{tot} (pna / pna_dev on Small_HI, Small_LI are reused from runs_v3: -12)")
        return
    for name in a.phase:
        if name not in PHASES:
            raise SystemExit(f"unknown phase {name} (use --list)")
    if a.parallel > 1:
        # stage 1: every training / baseline / feature command of the requested phases, in parallel
        # stage 2: post-hoc analyses (need the checkpoints of stage 1); stage 3: tables
        sel = [(n, j) for n in a.phase for j in PHASES[n]["jobs"]
               if not ((a.kinds and j["kind"] not in a.kinds) or j["kind"] in a.skip_kinds)]
        log(f"===== phases {a.phase} in parallel (--parallel {a.parallel}, gpus {a.gpu_ids or 'inherited'})")
        for stage in (("features",), ("train", "mega", "trees"), ("posthoc",)):
            cmds = [c for n, j in sel if j["kind"] in stage for c in job_cmds(j, a)]
            if stage == ("posthoc",):
                retrain, _ = split_posthoc(cmds)
                run_parallel(retrain, a)
                _, cmds = split_posthoc([c for n, j in sel if j["kind"] in stage for c in job_cmds(j, a)])
            rc = run_parallel(cmds, a)
            if rc and a.stop_on_error:
                raise SystemExit(rc)
        for n, j in sel:
            if j["kind"] == "analysis":
                for cmd in job_cmds(j, a):
                    run(cmd, a)
        return
    for name in a.phase:
        log(f"===== {name}: {PHASES[name]['claim']}")
        for job in PHASES[name]["jobs"]:
            if (a.kinds and job["kind"] not in a.kinds) or job["kind"] in a.skip_kinds:
                continue
            for cmd in job_cmds(job, a):
                rc = run(cmd, a)
                if rc != 0 and a.stop_on_error:
                    raise SystemExit(rc)


if __name__ == "__main__":
    main()

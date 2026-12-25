"""SHORT summary of every result the paper needs (about 50 lines, easy to copy by hand or photograph).

  python summary_v7.py              -> printed on screen + saved to TOM_TAT.txt (with the bootstrap test of Table 1)
  python summary_v7.py --no_sig     -> faster, without the test
  python summary_v7.py --redo_sig   -> recompute the test after new runs finished

Numbers are x100 and rounded to 1 decimal (AP = average precision, F1 = F1 at the validation threshold).
"-" = run not finished. Uses the same loading and metrics as analyze_v5.py; reads only, writes TOM_TAT.txt.
"""
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

import analyze_v5 as A

RUNS = ["runs_v5", "runs_v3", "runs_exstraqt", "runs_mega_v4", "runs_gfp_v4", "runs_exstraqt_v4"]
DS = ["Small_HI", "Small_LI", "Medium_HI", "Medium_LI", "TransXion"]
SH = {"Small_HI": "SHI", "Small_LI": "SLI", "Medium_HI": "MHI", "Medium_LI": "MLI", "TransXion": "TX"}
FEATS = "feats_v4"
found = A.collect(RUNS)
_cache = {}
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def val(ds, exp, metric="ap", subset="all"):
    """mean over seeds (x100), or None"""
    key = (ds, exp, subset)
    if key not in _cache:
        try:
            _cache[key] = A.agg(found, ds, exp, subset, FEATS)
        except SystemExit:
            _cache[key] = []
    v = [r.get(metric, np.nan) for r in _cache[key]]
    v = [x for x in v if np.isfinite(x)]
    return 100 * float(np.mean(v)) if v else None


def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def nseeds(ds, exp):
    return len(found.get((ds, exp), {}))


def grid(title, exps, datasets, metric):
    rows = []
    for e in exps:
        row = [f(val(d, e, metric)) for d in datasets]
        if not all(x == "-" for x in row):
            rows.append("  " + e.ljust(16) + "".join(x.rjust(7) for x in row))
    if not rows:
        return
    out(f"\n{title}")
    out("  " + "method".ljust(16) + "".join(SH[d].rjust(7) for d in datasets))
    for r in rows:
        out(r)


def sig_lines(run_missing, n_boot=500):
    out("\n[1c] Significance (pna_dev vs each baseline, AP, paired bootstrap, Holm): smallest gain")
    for ds in DS:
        p = os.path.join("analysis_v4", f"compare_{ds}_ap_all_P1_sig.csv")
        if not os.path.exists(p) and run_missing and found.get((ds, "pna_dev")):
            print(f"  ... bootstrap test on {ds} ({n_boot} resamples, a few minutes)", flush=True)
            with open(os.devnull, "w") as dn:
                subprocess.call([sys.executable, "analyze_v5.py", "compare", "--runs", *RUNS, "--dataset", ds,
                                 "--ref", "pna_dev", "--metric", "ap", "--n_boot", str(n_boot), "--tag", "P1_sig",
                                 "--exps", "pna", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB", "exstraqt"],
                                stdout=dn, stderr=dn)
        if not os.path.exists(p):
            continue
        rows = list(csv.reader(open(p)))[1:]
        if rows and any(len(r) != 7 for r in rows):          # file written by the old analyze_v4 (unquoted CI)
            rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in
                    open(p[:-4] + ".md").read().splitlines()[2:] if l.startswith("|")]
        rows = [r for r in rows if r[2] not in ("-", "")]
        if not rows:
            continue
        worst = min(rows, key=lambda r: float(r[2]))
        allp = max(rows, key=lambda r: float(r[5].lstrip("<")))
        out(f"  {SH[ds]}: min gain {worst[2]} vs {worst[0]} CI {worst[3]} | largest Holm p = {allp[5]} ({allp[0]})")


def strata_lines():
    out("\n[4] AP by pair history, pna -> pna_dev   (+ share of test laundering in the bucket)")
    for ds in DS:
        m = A.meta(ds, FEATS)
        if m is None:
            continue
        te = m["split"] == 2
        npos = max(1, int(m["y"][te].sum()))
        parts = []
        for lo, hi, name in A.BUCKETS:
            b = te & (m["k_past"] >= lo) & (m["k_past"] <= hi)
            share = 100 * m["y"][b].sum() / npos
            parts.append(f"{name} {f(val(ds, 'pna', 'ap', name))}->{f(val(ds, 'pna_dev', 'ap', name))} ({share:.0f}%)")
        single = te & (m["n_pair"] == 1)
        parts.append(f"single-tx pairs: {100 * single.mean() / te.mean():.0f}% tx, "
                     f"{100 * m['y'][single].sum() / npos:.0f}% laund.")
        out(f"  {SH[ds]}: " + " | ".join(parts))


def posthoc_files(ds, exp, kind):
    return sorted({os.path.basename(p): p for r in RUNS
                   for p in glob.glob(os.path.join(r, "posthoc", f"{ds}__{exp}__s*__{kind}.json"))}.values())


def perm_lines():
    out("\n[5c] Permutation importance of pna_dev (AP drop x100): top 3 | last 2")
    for ds in DS:
        acc = {}
        for p in posthoc_files(ds, "pna_dev", "perm"):
            for it in json.load(open(p))["importance"]:
                acc.setdefault(it["feature"], []).append(100 * it["drop_mean"]["ap"])
        if not acc:
            continue
        items = sorted(((k, np.mean(v)) for k, v in acc.items()), key=lambda kv: -kv[1])
        top = ", ".join(f"{k} {v:.1f}" for k, v in items[:3])
        low = ", ".join(f"{k} {v:.1f}" for k, v in items[-2:])
        out(f"  {SH[ds]}: {top} | {low}")


def groups_lines():
    out("\n[5a] Leave-group-out: AP of pna_dev and change when a group is removed")
    for ds in ["Small_HI", "Medium_HI", "Medium_LI"]:
        base = val(ds, "pna_dev")
        if base is None:
            continue
        parts = [f"full {f(base)}"]
        for g in ("amount", "time", "fmtcur"):
            v = val(ds, f"pna_dev_no_{g}")
            parts.append(f"-{g} {'-' if v is None else f'{v - base:+.1f}'}")
        out(f"  {SH[ds]}: " + " | ".join(parts))
    out("[5b] Leave-one-out: 3 largest AP drops (x100) when one descriptor is removed")
    for ds in ["Small_HI", "Small_LI"]:
        base = val(ds, "pna_dev")
        if base is None:
            continue
        d = []
        for n in A.__dict__.get("DEV_NAMES", []) or ["first_tx", "n_past", "z_dev", "z_vs_last", "z_new_max",
                                                     "z_new_min", "gap_now", "gap_dev", "cur_changed",
                                                     "fmt_changed", "fmt_usual"]:
            v = val(ds, f"pna_dev_loo_{n}")
            if v is not None:
                d.append((n, v - base))
        if d:
            d.sort(key=lambda kv: kv[1])
            out(f"  {SH[ds]} ({len(d)}/11 done): " + ", ".join(f"{n} {x:+.1f}" for n, x in d[:3]))


def past_lines():
    out("\n[6a] Past-only: AP normal -> past-only")
    for ds in ["Small_HI", "Small_LI"]:
        a, ap_ = val(ds, "pna"), val(ds, "pna@past")
        b, bp = val(ds, "pna_dev"), val(ds, "pna_dev@past")
        if ap_ is None and bp is None:
            continue
        gap = "-" if None in (a, b) else f"{b - a:+.1f}"
        gapp = "-" if None in (ap_, bp) else f"{bp - ap_:+.1f}"
        out(f"  {SH[ds]}: pna {f(a)}->{f(ap_)} | pna_dev {f(b)}->{f(bp)} | gap {gap} -> {gapp}")
    out("[6b] Sampling sensitivity: AP std over sampler seeds | AP range over all conditions (x100)")
    for ds in DS:
        parts = []
        for exp in ("pna_dev", "pbcc_inbatch"):
            for p in posthoc_files(ds, exp, "sampling")[:1]:
                d = json.load(open(p))
                seeds = [100 * c["ap"] for c in d["conditions"] if c["kind"] == "sampler_seed"]
                allc = [100 * c["ap"] for c in d["conditions"]]
                parts.append(f"{exp} std {np.std(seeds, ddof=1) if len(seeds) > 1 else 0:.2f} "
                             f"range {max(allc) - min(allc):.2f}")
        if parts:
            out(f"  {SH[ds]}: " + " | ".join(parts))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_sig", action="store_true", help="skip the bootstrap test (faster)")
    ap.add_argument("--redo_sig", action="store_true", help="recompute the bootstrap test (after new runs)")
    args = ap.parse_args()
    if args.redo_sig:
        for p in glob.glob(os.path.join("analysis_v4", "compare_*_ap_all_P1_sig.*")):
            os.replace(p, p + ".old")
    out("SUMMARY (x100, mean over seeds; '-' = not finished)")
    grid("[1a] AP", ["pna", "pna_dev", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB", "exstraqt"], DS, "ap")
    grid("[1b] F1 (val threshold)", ["pna", "pna_dev", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB", "exstraqt"],
         DS, "f1_tuned")
    sd = ["{}:{}".format(SH[d], nseeds(d, "pna_dev")) for d in DS]
    out("  seeds of pna_dev: " + " ".join(sd))
    sig_lines(not args.no_sig)
    grid("[2] Plug-in, AP", ["MEGA-PNA", "MEGA-PNA_pdc"], DS[:4], "ap")
    grid("[3] Input vs gate vs FiLM, AP", ["pna", "pna_dev", "pbcc_inbatch", "pbcc_dev", "pbcc_postln_dev",
                                          "film_dev"], DS[:4], "ap")
    grid("[3b] Trees with descriptors, AP", ["GFP-XGB", "GFP-XGB_pdc"], DS, "ap")
    strata_lines()
    groups_lines()
    perm_lines()
    past_lines()
    with open("TOM_TAT.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n-> saved to TOM_TAT.txt")


if __name__ == "__main__":
    main()

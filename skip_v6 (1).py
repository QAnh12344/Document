"""Run the non-essential experiments with ONE seed (seed 0) instead of three; every dataset is kept.

  C1 (main table, all methods)      3 seeds   (unchanged)
  C6 (TransXion)                    3 seeds   (unchanged)
  C2 MEGA-PNA + descriptors         seed 0 only   (all 4 datasets)
  C3 input vs gate                  seed 0 only   (Small_HI, Small_LI; Medium was already 1 seed)
  C4 leave-group-out (Small_HI)     seed 0 only
  C4m leave-group-out (Medium)      seed 0        (unchanged, kept)
  C4x leave-one-out (Small_HI, LI)  seed 0        (unchanged, kept)
  C5 past-only (Small_HI)           seed 0 only

How: the runners (run_v4.py / run_v5.py, and mega_v4.py) skip a run whose result file exists. This script writes a
small placeholder ({"skipped_by_user": true}) for seeds 1 and 2 of those experiments, ONLY where no real result
exists. Nothing is deleted or overwritten. The analysis reads only prediction files, so placeholders never show
up in a table. A run that is already training is not stopped (its real result replaces the placeholder).
Placeholders written by the earlier skip_v5.py that are NOT in this plan (C4m Medium, LOO Small_LI) are put back
(renamed to *.skipped), so those runs will be done.

  python skip_v6.py --machine 1            # show
  python skip_v6.py --machine 1 --apply    # do it
  python skip_v6.py --machine 1 --undo     # put every skipped run back (rename, no delete)

Note: post-hoc analyses of skipped seeds (sampling of pbcc_inbatch s1/s2 on Small_HI; with --medium_seeds 1 also
permutation importance of pna_dev s1/s2 on Medium) report an error at the end (no model for those seeds); that is
expected and harmless - seed 0 is analysed.
"""
import argparse
import glob
import json
import os

S12 = (1, 2)


def plan(machine, med_seeds=3):
    if machine == 1:
        med, small = "Medium_HI", "Small_HI"
    else:
        med, small = "Medium_LI", "Small_LI"
    train = [f"{small}__{e}__s{s}" for e in ("pbcc_inbatch", "pbcc_dev") for s in S12]          # C3
    if machine == 1:
        train += [f"Small_HI__pna_dev_no_{g}__s{s}" for g in ("amount", "time", "fmtcur") for s in S12]  # C4
        train += [f"Small_HI__{e}__past__s{s}" for e in ("pna", "pna_dev") for s in S12]           # C5
    mega = [f"{d}__MEGA-PNA_pdc__s{s}" for d in (med, small) for s in S12]                         # C2
    # optional: the whole main table on Medium with fewer seeds (every method the same -> still a fair comparison)
    train += [f"{med}__{e}__s{s}" for e in ("pna", "pna_dev", "salt") for s in range(med_seeds, 3)]
    mega += [f"{med}__{m}__s{s}" for m in ("MEGA-PNA", "Multi-FraudGT") for s in range(med_seeds, 3)]
    return train, mega


def is_placeholder(p):
    try:
        return os.path.getsize(p) < 200 and "skipped_by_user" in open(p).read()
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", type=int, required=True, choices=[1, 2])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--medium_seeds", type=int, default=3, choices=[1, 2, 3],
                    help="seeds of the main table (pna, pna_dev, salt, MEGA-PNA, Multi-FraudGT) on Medium "
                         "(default 3 = unchanged). Always give the same value when you run this script again.")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--runs", default="runs_v5")
    ap.add_argument("--mega_runs", default="runs_mega_v4")
    a = ap.parse_args()
    train, mega = plan(a.machine, a.medium_seeds)
    paths = [os.path.join(a.runs, "results", f"{r}.json") for r in train] + \
            [os.path.join(a.mega_runs, "preds", f"{r}.done") for r in mega]
    wanted = set(paths)
    existing = [p for p in glob.glob(os.path.join(a.runs, "results", "*.json")) +
                glob.glob(os.path.join(a.mega_runs, "preds", "*.done")) if is_placeholder(p)]
    do = a.apply or a.undo
    # placeholders not in this plan (or all of them with --undo) -> put back
    for p in existing:
        if a.undo or p not in wanted:
            print(f"{'put back' if do else 'would put back'}: {p}")
            if do:
                os.replace(p, p + ".skipped")
    if a.undo:
        return
    n = 0
    for p in paths:
        if os.path.exists(p):
            print(f"keep          : {p} ({'already skipped' if is_placeholder(p) else 'has a real result'})")
            continue
        print(f"{'skipped' if a.apply else 'would skip'}    : {p}")
        if a.apply:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                json.dump({"skipped_by_user": True}, f)
        n += 1
    if not a.apply:
        print(f"\n{n} runs would be skipped (seed 1 and 2 of C2/C3/C4/C5). Add --apply to do it.")


if __name__ == "__main__":
    main()

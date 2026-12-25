"""All tables the paper needs, in ONE file: KET_QUA_PAPER.md (+ the full log in KET_QUA_PAPER.log).

  python paper_results_v7.py            # tables + significance test of Table 1 (500 bootstrap resamples)
  python paper_results_v7.py --no_sig   # tables only (about 15 min)

The terminal shows one line per step; every table goes into KET_QUA_PAPER.md, in the order of the paper.
Missing runs leave empty cells (nothing fails). Reads the runs folders, writes only analysis_v4/ and the two files.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

PY = sys.executable
RUNS = ["runs_v5", "runs_v3", "runs_exstraqt", "runs_mega_v4", "runs_gfp_v4", "runs_exstraqt_v4"]
D5 = ["Small_HI", "Small_LI", "Medium_HI", "Medium_LI", "TransXion"]
D4 = D5[:4]
DEV = ["first_tx", "n_past", "z_dev", "z_vs_last", "z_new_max", "z_new_min", "gap_now", "gap_dev", "cur_changed",
       "fmt_changed", "fmt_usual"]
LOO = [f"pna_dev_loo_{d}" for d in DEV]
BASE = ["pna", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB", "exstraqt"]

# (title in the paper, analyze_v4 arguments, output file(s) in analysis_v4/)
STEPS = [
    ("Table 1 - Comparison with the state of the art (same protocol)",
     ["table", "--datasets", *D5, "--exps", "pna", "pna_dev", "salt", "MEGA-PNA", "Multi-FraudGT", "GFP-XGB",
      "exstraqt", "--tag", "P1_main"], ["table_all_P1_main.md"]),
    ("Table 1b - Alert budget and calibration",
     ["table", "--datasets", *D5, "--exps", "pna", "pna_dev", "salt", "MEGA-PNA", "Multi-FraudGT", "--tag",
      "P1b_budget", "--metrics", "prec_at_0.0005", "rec_at_0.0005", "prec_at_0.001"], ["table_all_P1b_budget.md"]),
    ("Table 2 - Descriptors plugged into MEGA-PNA",
     ["table", "--datasets", *D4, "--exps", "MEGA-PNA", "MEGA-PNA_pdc", "--tag", "P2_plugin"],
     ["table_all_P2_plugin.md"]),
    ("Table 3 - Input vs gate vs post-LN gate vs FiLM",
     ["table", "--datasets", *D4, "--exps", "pna", "pna_dev", "pbcc_inbatch", "pbcc_dev", "pbcc_postln_dev",
      "film_dev", "--tag", "P3_input_vs_gate"], ["table_all_P3_input_vs_gate.md"]),
    ("Table 4 - Gain by pair history (k = earlier transactions of the same pair)",
     ["strata", "--by", "history", "--datasets", *D5, "--exps", "pna", "pna_dev", "salt", "MEGA-PNA",
      "--metrics", "ap", "f1_tuned", "--tag", "P4"], ["strata_history_P4.md"]),
    ("Table 5a - Leave-group-out",
     ["table", "--datasets", "Small_HI", "Medium_HI", "Medium_LI", "--exps", "pna_dev", "pna_dev_no_amount",
      "pna_dev_no_time", "pna_dev_no_fmtcur", "--tag", "P5_groups"], ["table_all_P5_groups.md"]),
    ("Table 5b - Leave-one-out (11 descriptors)",
     ["table", "--datasets", "Small_HI", "Small_LI", "--exps", "pna_dev", *LOO, "--tag", "P5_loo"],
     ["table_all_P5_loo.md"]),
    ("Table 5c - Permutation importance of pna_dev",
     ["perm", "--datasets", *D5, "--exps", "pna_dev"], [f"perm_{d}_pna_dev.md" for d in D5]),
    ("Table 6a - Past-only protocol",
     ["table", "--datasets", "Small_HI", "Small_LI", "--exps", "pna", "pna_dev", "pna@past", "pna_dev@past",
      "--tag", "P6_past_only"], ["table_all_P6_past_only.md"]),
    ("Table 6b - Sampling sensitivity",
     ["sampling", "--datasets", *D5, "--exps", "pna_dev", "pbcc_inbatch", "--tag", "P6"], ["sampling_P6.md"]),
    ("Appendix - Correlation of the 11 descriptors (Spearman, VIF)",
     ["corr", "--datasets", *D5], [f"corr_{d}.md" for d in D5]),
]


def coverage_md():
    out = []
    for ds in D5:
        p = os.path.join("feats_v4", f"{ds}_coverage.json")
        if not os.path.exists(p):
            continue
        c = json.load(open(p)).get("test")
        if not c:
            continue
        out.append(f"\n**{ds}** (test: {c['n']:,} transactions, {c['n_pos']:,} laundering)\n")
        out.append("| bucket | % transactions | % laundering |\n|---|---|---|")
        for k, v in c.items():
            if isinstance(v, dict):
                out.append(f"| {k} | {100 * v['share_tx']:.1f} | {100 * v['share_pos']:.1f} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_sig", action="store_true", help="skip the bootstrap test of Table 1")
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--out", default="KET_QUA_PAPER")
    a = ap.parse_args()
    steps = list(STEPS)
    if not a.no_sig:
        for ds in D5:
            steps.append((f"Table 1 - significance on {ds} (pna_dev vs each baseline, AP, {a.n_boot} paired "
                          f"bootstrap resamples, Holm)",
                          ["compare", "--dataset", ds, "--ref", "pna_dev", "--metric", "ap", "--n_boot",
                           str(a.n_boot), "--tag", "P1_sig", "--exps", *BASE],
                          [f"compare_{ds}_ap_all_P1_sig.md"]))
    t0 = time.time()
    with open(a.out + ".log", "w") as logf:
        for i, (title, args, _) in enumerate(steps, 1):
            print(f"[{i}/{len(steps)}] {title} ...", flush=True)
            logf.write(f"\n===== {title}\n")
            logf.flush()
            subprocess.call([PY, "analyze_v5.py", args[0], "--runs", *RUNS, *args[1:]], stdout=logf,
                            stderr=subprocess.STDOUT)
    parts = [f"# Results for the paper\n\n(made {time.strftime('%Y-%m-%d %H:%M')}; empty cell = run not finished)\n"]
    for title, _, files in steps:
        parts.append(f"\n## {title}\n")
        found = False
        for f in files:
            p = os.path.join("analysis_v4", f)
            if os.path.exists(p):
                if len(files) > 1:
                    parts.append(f"\n*{f.replace('.md', '')}*\n")
                parts.append(open(p).read())
                found = True
        if not found:
            parts.append("(no result yet)")
        if title.startswith("Table 4"):
            parts.append("\n**Coverage of the test set by pair history** (single_tx_pairs = pairs with one "
                         "transaction in the whole file)\n" + coverage_md())
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(parts) + "\n")
    print(f"\ndone in {(time.time() - t0) / 60:.0f} min -> {a.out}.md  (details: {a.out}.log)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
analyze_v5.py - ONE evaluation protocol for every method, computed from saved per-transaction predictions.

Prediction files (all keyed by the csv row = gid) are collected from any number of run folders:
  runs_v5/preds/<ds>__<exp>__s<seed>.npz                 (train_v4.py, our code)
  runs_mega_v4/preds/<ds>__<model>[_pdc]__s<seed>__selAP.npz / __selF1.npz   (official MEGA/Multi-GNN/FraudGT)
  runs_gfp_v4/preds/..., runs_exstraqt_v4/preds/...      (GFP+XGBoost, ExSTraQt)
For MEGA files the checkpoint chosen by validation PR-AUC is used by default (same rule as our runs);
`--mega_sel F1` uses the official rule (validation F1); the other one is available as "<exp>@F1sel"/"<exp>@APsel".

Every metric is computed the same way for every method:
  F1 (thr 0.5), F1 / precision / recall at the threshold that maximises F1 on VALIDATION ("tuned"),
  AP (average precision), PR-AUC (trapezoid, as in the AML GNN papers), ROC-AUC, recall at precision 80/90 %,
  precision / recall at fixed alert budgets (0.05-0.5 % of transactions), Brier score, ECE (15 equal-mass bins).
Test subsets: all | normal (IBM "tail" days removed: days whose volume is < 5 % of the median day) | tail.

Commands (outputs: printed + analysis_v4/*.md / *.csv / *.tex):
  table    mean +- std over seeds:  --datasets Small_HI Small_LI --exps PNA MEGA-PNA pna_dev ... [--subset normal]
  compare  paired bootstrap (Poisson weights on transactions, same resamples for all methods, metric averaged
           over seeds) + Holm correction:  --dataset Small_HI --ref pna_dev --exps pna MEGA-PNA ... --metric ap
  strata   metrics by pair history (k = number of earlier transactions of the same pair): k=0 / 1-4 / >=5,
           or with --by degree by recipient in-degree (bins of SALT-GNN)
  tail     daily volume + results on all / normal / tail test days
  corr     Spearman correlation and VIF of the 11 descriptors, coverage (R1.3)
  perm     summary of posthoc_v4.py permutation importance (mean over seeds)
  sampling summary of posthoc_v4.py sampling sensitivity
  list     which (dataset, exp, seeds) were found
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from common_v4 import BUDGETS, best_threshold, metrics

# pair-history buckets (k = earlier transactions of the same pair). 5-19 and >=20 are merged: on LI-Small the test
# set has (almost) no laundering there, so a per-bucket F1 would be undefined, not 0.
BUCKETS = [(0, 0, "k=0"), (1, 4, "k=1-4"), (5, 10 ** 12, "k>=5")]
# recipient in-degree bins of SALT-GNN (Losavio et al. 2026), in the whole (= test) graph
DEG_BINS = [(1, 4, "deg=1-4"), (5, 9, "deg=5-9"), (10, 19, "deg=10-19"), (20, 49, "deg=20-49"), (50, 99, "deg=50-99"),
            (100, 10 ** 12, "deg>=100")]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def collect(run_dirs, mega_sel="AP"):
    """-> {(dataset, exp): {seed: path}}"""
    found = defaultdict(dict)
    for d in run_dirs:
        for path in sorted(glob.glob(os.path.join(d, "preds", "*.npz"))):
            # <ds>__<exp>[__past]__s<seed>[__selAP|__selF1]
            parts = os.path.basename(path)[:-4].split("__")
            idx = [i for i, x in enumerate(parts) if re.fullmatch(r"s\d+", x)]
            if len(parts) < 3 or not idx:
                continue
            i = idx[-1]
            rest = parts[i + 1:]
            if len(rest) > 1 or (rest and rest[0] not in ("selAP", "selF1")):
                continue
            ds, seed = parts[0], int(parts[i][1:])
            exp = "@".join(parts[1:i])                              # e.g. pna_dev@past for past-only runs
            sel = rest[0][3:] if rest else None
            if sel is not None and sel != mega_sel:
                exp = f"{exp}@{sel}sel"
            key = (ds, exp)
            if seed in found[key]:
                print(f"note: {key} seed {seed} found twice, keeping {found[key][seed]}")
                continue
            found[key][seed] = path
    return found


_META = {}


def meta(ds, feats_dir):
    if ds not in _META:
        p = os.path.join(feats_dir, f"{ds}_pdc.npz")
        if not os.path.exists(p):
            _META[ds] = None
        else:
            z = np.load(p, allow_pickle=True)
            m = {k: z[k] for k in ("t", "y", "split", "k_past", "n_pair", "in_deg") if k in z.files}
            m["X"], m["names"] = z["X"], [str(n) for n in z["names"]]
            t, split = m["t"], m["split"]
            day = (t // 86400).astype(np.int64)
            cnt = np.bincount(day)
            med = np.median(cnt[cnt > 0])
            tail_days = np.flatnonzero((cnt > 0) & (cnt < 0.05 * med))
            m["day"], m["tail_days"] = day, tail_days
            m["is_tail"] = np.isin(day, tail_days)
            _META[ds] = m
    return _META[ds]


def load_pred(path):
    z = np.load(path, allow_pickle=True)
    out = {}
    for s in ("val", "test"):
        g = z[f"{s}_gid"].astype(np.int64)
        o = np.argsort(g, kind="stable")
        out[s] = (g[o], z[f"{s}_prob"].astype(np.float64)[o], z[f"{s}_y"].astype(np.int64)[o])
    return out


def subset_mask(ds, gid, subset, feats_dir):
    if subset == "all":
        return np.ones(len(gid), bool)
    m = meta(ds, feats_dir)
    if m is None:
        raise SystemExit(f"subset '{subset}' needs feats_v4/{ds}_pdc.npz (features_v4.py)")
    tail = m["is_tail"][gid]
    if subset == "normal":
        return ~tail
    if subset == "tail":
        return tail
    for lo, hi, name in BUCKETS:
        if subset == name:
            k = m["k_past"][gid]
            return (k >= lo) & (k <= hi)
    for lo, hi, name in DEG_BINS:
        if subset == name:
            if "in_deg" not in m:
                raise SystemExit("recipient-degree bins need feats_v4 files (features_v4.py)")
            d = m["in_deg"][gid]
            return (d >= lo) & (d <= hi)
    raise SystemExit(f"unknown subset {subset}")


def run_metrics(path, ds, subset, feats_dir):
    P = load_pred(path)
    vg, vp, vy = P["val"]
    tg, tp, ty = P["test"]
    thr = best_threshold(vp, vy)
    m = subset_mask(ds, tg, subset, feats_dir)
    tp, ty = tp[m], ty[m]
    out = metrics(tp, ty)
    tuned = metrics(tp, ty, thr=thr, full=False)
    out.update({"f1_tuned": tuned["f1"], "precision_tuned": tuned["precision"], "recall_tuned": tuned["recall"],
                "thr_tuned": thr, "n_test": int(len(ty))})
    return out


# ---------------------------------------------------------------------------
# fast weighted metrics for the bootstrap (exact sklearn values when all weights are 1)
# ---------------------------------------------------------------------------
class Sorted:
    def __init__(self, prob, y):
        o = np.argsort(-prob, kind="stable")
        self.ps, self.ys = prob[o], y[o].astype(np.float64)
        self.order = o
        self.block_end = np.r_[self.ps[1:] != self.ps[:-1], True]

    def curve(self, w):
        ww = w[self.order]
        tp = np.cumsum(ww * self.ys)[self.block_end]
        fp = np.cumsum(ww * (1 - self.ys))[self.block_end]
        P = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-300), 1.0)
        R = tp / max(tp[-1], 1e-300)
        return P, R

    def ap(self, w):
        P, R = self.curve(w)
        return float(np.sum(np.diff(np.r_[0.0, R]) * P))

    def pr_auc(self, w):
        P, R = self.curve(w)
        full = np.searchsorted(R, R[-1])                # sklearn stops at the first point with full recall
        P, R = np.r_[1.0, P[:full + 1]], np.r_[0.0, R[:full + 1]]
        return float(np.trapezoid(P, R) if hasattr(np, "trapezoid") else np.trapz(P, R))


def f1_w(prob, y, thr, w):
    pred = prob > thr
    tp = np.sum(w * (pred & (y == 1)))
    fp = np.sum(w * (pred & (y == 0)))
    fn = np.sum(w * (~pred & (y == 1)))
    return float(2 * tp / max(1e-12, 2 * tp + fp + fn))


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for r, i in enumerate(o):
        running = max(running, (len(p) - r) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def fmt(mu, sd, scale=100, nd=2):
    if mu is None or not np.isfinite(mu):
        return "-"
    return f"{scale * mu:.{nd}f} ± {scale * sd:.{nd}f}" if np.isfinite(sd) else f"{scale * mu:.{nd}f}"


def agg(found, ds, exp, subset, feats_dir, seeds=None):
    runs = found.get((ds, exp), {})
    if seeds is not None:
        runs = {s: p for s, p in runs.items() if s in seeds}
    vals = [run_metrics(p, ds, subset, feats_dir) for _, p in sorted(runs.items())]
    return vals


def write_outputs(name, header, rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = name.replace(">=", "ge").replace("=", "").replace("@", "_at_")
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
    print("\n".join(md))
    with open(os.path.join(out_dir, f"{name}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    import csv
    with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="") as f:   # quoted: CI cells contain commas
        csv.writer(f).writerows([header] + rows)
    tex = ["\\begin{tabular}{" + "l" * 2 + "c" * (len(header) - 2) + "}", "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"] + [" & ".join(r).replace("±", "$\\pm$") + " \\\\" for r in rows] \
        + ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out_dir, f"{name}.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"(saved {out_dir}/{name}.md/.csv/.tex)")


def cmd_table(a, found):
    header = ["dataset", "method", "seeds"] + a.metrics
    rows = []
    for ds in a.datasets:
        for exp in a.exps:
            vals = agg(found, ds, exp, a.subset, a.feats_dir)
            if not vals:
                continue
            r = [ds, exp, str(len(vals))]
            for k in a.metrics:
                x = np.array([v.get(k, np.nan) for v in vals], float)
                r.append(fmt(np.nanmean(x), np.nanstd(x, ddof=1) if len(x) > 1 else np.nan))
            rows.append(r)
    write_outputs(f"table_{a.subset}_{a.tag}", header, rows, a.out)


def cmd_compare(a, found):
    ds = a.dataset
    names = [a.ref] + [e for e in a.exps if e != a.ref]
    preds = {}
    for e in names:
        runs = found.get((ds, e), {})
        if not runs:
            print(f"missing predictions for {ds} {e}")
            continue
        preds[e] = [load_pred(p) for _, p in sorted(runs.items())]
    if a.ref not in preds:
        raise SystemExit("reference method not found")
    g0 = preds[a.ref][0]["test"][0]
    for e, L in preds.items():
        for P in L:
            if not np.array_equal(P["test"][0], g0):
                common = np.intersect1d(g0, P["test"][0])
                print(f"WARNING: {e} scored {len(P['test'][0])} test rows vs {len(g0)} for {a.ref}; "
                      f"common {len(common)} used")
                g0 = common
    keep = subset_mask(ds, g0, a.subset, a.feats_dir)
    g0 = g0[keep]
    y = None
    S = {}
    for e, L in preds.items():
        S[e] = []
        for P in L:
            tg, tp, ty = P["test"]
            idx = np.searchsorted(tg, g0)
            vg, vp, vy = P["val"]
            S[e].append((Sorted(tp[idx], ty[idx]), tp[idx], best_threshold(vp, vy)))
            y = ty[idx]
    rng = np.random.default_rng(a.boot_seed)
    n = len(g0)

    def value(e, w):
        if a.metric == "ap":
            v = [s.ap(w) for s, _, _ in S[e]]
        elif a.metric == "pr_auc":
            v = [s.pr_auc(w) for s, _, _ in S[e]]
        elif a.metric == "f1_tuned":
            v = [f1_w(p, y, thr, w) for _, p, thr in S[e]]
        elif a.metric == "f1":
            v = [f1_w(p, y, 0.5, w) for _, p, _ in S[e]]
        else:
            raise SystemExit("metric: ap | pr_auc | f1_tuned | f1")
        return float(np.mean(v))

    ones = np.ones(n)
    point = {e: value(e, ones) for e in S}
    boots = {e: np.empty(a.n_boot) for e in S}
    for b in range(a.n_boot):
        w = rng.poisson(1.0, n).astype(np.float64)
        for e in S:
            boots[e][b] = value(e, w)
    header = ["method", f"{a.metric} (mean over seeds)", f"diff vs {a.ref}", "95% CI", "p (bootstrap)",
              "p (Holm)", "seeds"]
    rows, pv, tmp = [], [], []
    for e in S:
        if e == a.ref:
            continue
        d = boots[a.ref] - boots[e]
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        pv.append(p)
        tmp.append((e, point[a.ref] - point[e], np.quantile(d, [0.025, 0.975]), p))
    adj = holm(pv) if pv else []
    rows.append([a.ref, f"{100 * point[a.ref]:.2f}", "-", "-", "-", "-", str(len(S[a.ref]))])
    for (e, diff, ci, p), pa in zip(tmp, adj):
        ps = lambda v: f"<{1 / a.n_boot:.4f}" if v == 0 else f"{v:.4f}"
        rows.append([e, f"{100 * point[e]:.2f}", f"{100 * diff:+.2f}", f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]",
                     ps(p), ps(pa), str(len(S[e]))])
    print(f"{ds}, test subset '{a.subset}' ({n} transactions), {a.n_boot} paired Poisson-bootstrap resamples; "
          f"diff > 0 means {a.ref} is better")
    write_outputs(f"compare_{ds}_{a.metric}_{a.subset}_{a.tag}", header, rows, a.out)


def cmd_strata(a, found):
    bins = DEG_BINS if a.by == "degree" else BUCKETS
    header = ["dataset", "method", "metric"] + [b[2] for b in bins]
    rows = []
    for ds in a.datasets:
        m = meta(ds, a.feats_dir)
        if m is None:
            print(f"skip {ds}: no feats file")
            continue
        for exp in a.exps:
            res = {b[2]: agg(found, ds, exp, b[2], a.feats_dir) for b in bins}
            if not any(res.values()):
                continue
            for k in a.metrics:
                r = [ds, exp, k]
                for b in bins:
                    x = np.array([v.get(k, np.nan) for v in res[b[2]]], float)
                    r.append(fmt(np.nanmean(x), np.nanstd(x, ddof=1)) if len(x) else "-")
                rows.append(r)
        te = m["split"] == 2
        cov = []
        key = "in_deg" if a.by == "degree" else "k_past"
        npos = [int(m["y"][te & (m[key] >= lo) & (m[key] <= hi)].sum()) for lo, hi, _ in bins]
        rows.append([ds, "(test laundering tx)", "n_pos"] + [str(x) for x in npos])
        for lo, hi, name in bins:
            b = te & (m[key] >= lo) & (m[key] <= hi)
            cov.append(f"{name}: {100 * b.sum() / te.sum():.1f}% of test tx, "
                       f"{100 * m['y'][b].sum() / max(1, m['y'][te].sum()):.1f}% of test laundering")
        print(f"[{ds}] " + " | ".join(cov))
    write_outputs(f"strata_{a.by}_{a.tag}", header, rows, a.out)


def cmd_tail(a, found):
    for ds in a.datasets:
        m = meta(ds, a.feats_dir)
        if m is None:
            continue
        te = m["split"] == 2
        days = np.unique(m["day"][te])
        print(f"[{ds}] test days: " + ", ".join(
            f"d{d}:{int((m['day'][te] == d).sum())}tx/{100 * m['y'][te][m['day'][te] == d].mean():.1f}%"
            for d in days))
        print(f"[{ds}] tail days (volume < 5% of median day): {list(map(int, m['tail_days']))}; "
              f"{int(m['is_tail'][te].sum())} test tx, {int(m['y'][te & m['is_tail']].sum())} laundering")
    header = ["dataset", "method"] + [f"{k} [{s}]" for s in ("all", "normal", "tail") for k in a.metrics]
    rows = []
    for ds in a.datasets:
        for exp in a.exps:
            r = [ds, exp]
            ok = False
            for s in ("all", "normal", "tail"):
                vals = agg(found, ds, exp, s, a.feats_dir)
                ok |= bool(vals)
                for k in a.metrics:
                    x = np.array([v.get(k, np.nan) for v in vals], float)
                    r.append(fmt(np.nanmean(x), np.nanstd(x, ddof=1)) if len(x) else "-")
            if ok:
                rows.append(r)
    write_outputs(f"tail_{a.tag}", header, rows, a.out)


def cmd_corr(a, found):
    for ds in a.datasets:
        m = meta(ds, a.feats_dir)
        if m is None:
            continue
        X, names = m["X"], m["names"]
        tr = np.flatnonzero(m["split"] == 0) if (m["split"] >= 0).any() else np.arange(len(X))
        rng = np.random.default_rng(0)
        idx = rng.choice(tr, size=min(len(tr), a.max_rows), replace=False)
        Z = X[idx].astype(np.float64)
        R = np.argsort(np.argsort(Z, 0, kind="stable"), 0).astype(np.float64)   # ranks -> Spearman
        sd = R.std(0)
        ok = sd > 0
        C = np.corrcoef(R[:, ok].T)
        nm = [n for n, k in zip(names, ok) if k]
        vif = np.diag(np.linalg.pinv(C))
        print(f"[{ds}] constant columns (no variance on the sample): {[n for n, k in zip(names, ok) if not k]}")
        header = ["descriptor"] + nm + ["VIF"]
        rows = [[n] + [f"{C[i, j]:+.2f}" for j in range(len(nm))] + [f"{vif[i]:.1f}"] for i, n in enumerate(nm)]
        write_outputs(f"corr_{ds}", header, rows, a.out)
        hi = [(nm[i], nm[j], C[i, j]) for i in range(len(nm)) for j in range(i + 1, len(nm)) if abs(C[i, j]) > 0.8]
        print(f"[{ds}] pairs with |Spearman| > 0.8: " + ", ".join(f"{x}~{y} {c:+.2f}" for x, y, c in hi))
        clip_share = {n: float((np.abs(X[idx, j]) >= 10 - 1e-6).mean()) for j, n in enumerate(names)}
        print(f"[{ds}] share of training values at the clip bound |x|=10: " +
              ", ".join(f"{n} {100 * v:.3f}%" for n, v in clip_share.items()))
        k = m["k_past"][idx]
        print(f"[{ds}] share of training transactions that are the FIRST of their pair (k=0): {100 * (k == 0).mean():.1f}%; "
              f"in pairs with a single transaction in the whole file: {100 * (m['n_pair'][idx] == 1).mean():.1f}%")


def cmd_perm(a, found):
    for ds in a.datasets:
        for exp in a.exps:
            files = sorted({os.path.basename(f): f for r in a.runs      # posthoc results of any runs folder
                            for f in glob.glob(os.path.join(r, "posthoc", f"{ds}__{exp}__s*__perm.json"))}.values())
            if not files:
                continue
            acc = defaultdict(list)
            for f in files:
                for it in json.load(open(f))["importance"]:
                    acc[it["feature"]].append(it["drop_mean"][a.perm_metric])
            items = sorted(acc.items(), key=lambda kv: -np.mean(kv[1]))
            header = ["feature", f"drop of {a.perm_metric} (x100)", "seeds"]
            rows = [[k, fmt(np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan), str(len(v))] for k, v in items]
            print(f"[{ds} {exp}] permutation importance ({len(files)} seeds)")
            write_outputs(f"perm_{ds}_{exp}", header, rows, a.out)


def cmd_sampling(a, found):
    header = ["dataset", "method", "seed", "condition", "AP", "PR-AUC", "F1@val-thr", "prob std (mean / p99)",
              "decision flips"]
    rows = []
    for ds in a.datasets:
        for exp in a.exps:
            for f in sorted({os.path.basename(f): f for r in a.runs
                             for f in glob.glob(os.path.join(r, "posthoc", f"{ds}__{exp}__s*__sampling.json"))}.values()):
                d = json.load(open(f))
                seed = d["run"].rsplit("__s", 1)[-1]
                pt = d["per_transaction"]
                base = [c for c in d["conditions"] if c["kind"] == "sampler_seed"]
                ap = np.array([c["ap"] for c in base])
                f1 = np.array([c["f1_valthr"] for c in base])
                pr = np.array([c["pr_auc"] for c in base])
                rows.append([ds, exp, seed, f"{len(base)} sampler seeds", fmt(ap.mean(), ap.std(ddof=1)),
                             fmt(pr.mean(), pr.std(ddof=1)), fmt(f1.mean(), f1.std(ddof=1)),
                             f"{pt['prob_std_mean']:.4f} / {pt['prob_std_p99']:.4f}",
                             f"{100 * pt['decision_flip_share']:.3f}%"])
                for c in d["conditions"]:
                    if c["kind"] == "sampler_seed":
                        continue
                    rows.append([ds, exp, seed, f"{c['kind']}={c['value']}", fmt(c["ap"], np.nan),
                                 fmt(c["pr_auc"], np.nan), fmt(c["f1_valthr"], np.nan), "", ""])
    write_outputs(f"sampling_{a.tag}", header, rows, a.out)


def cmd_list(a, found):
    for (ds, exp), runs in sorted(found.items()):
        print(f"{ds:12s} {exp:40s} seeds {sorted(runs)}")


DEFAULT_METRICS = ["ap", "pr_auc", "f1_tuned", "precision_tuned", "recall_tuned", "f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "compare", "strata", "tail", "corr", "perm", "sampling", "list"])
    ap.add_argument("--runs", nargs="+", default=["runs_v5", "runs_mega_v4", "runs_gfp_v4", "runs_exstraqt_v4"])
    ap.add_argument("--feats_dir", default="feats_v4")
    ap.add_argument("--out", default="analysis_v4")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--mega_sel", choices=["AP", "F1"], default="AP")
    ap.add_argument("--datasets", nargs="+", default=["Small_HI", "Small_LI", "Medium_HI", "Medium_LI"])
    ap.add_argument("--dataset", default="Small_HI")
    ap.add_argument("--exps", nargs="+", default=[])
    ap.add_argument("--ref", default="pna_dev")
    ap.add_argument("--metric", default="ap")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--subset", default="all", help="all | normal | tail | k=0 | k=1-4 | k>=5 | deg=1-4 ... deg>=100")
    ap.add_argument("--by", choices=["history", "degree"], default="history",
                    help="strata: pair history k (ours) or recipient in-degree (SALT-GNN's protocol)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--max_rows", type=int, default=500000)
    ap.add_argument("--perm_metric", default="ap")
    a = ap.parse_args()
    found = collect(a.runs, a.mega_sel)
    if not a.exps and a.cmd not in ("corr", "list"):
        a.exps = sorted({e for (_, e) in found})
    globals()[f"cmd_{a.cmd}"](a, found)


if __name__ == "__main__":
    main()

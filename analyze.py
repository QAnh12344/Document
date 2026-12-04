#!/usr/bin/env python
"""
analyze.py - turns runs/ into the tables and tests the revision needs.

  python analyze.py summary                         # mean ± std table of every (dataset, exp)
  python analyze.py compare --main pbcc_causal --others pna mega_pna fc cg film pbcc_nobias pbcc_shuffle
                                                    # Welch t, Mann-Whitney, paired bootstrap, Holm
  python analyze.py strata  --csv_template "data/{dataset}.csv" --exps pbcc_causal pna
                                                    # F1 by pair multiplicity n_p (R1.3)
  python analyze.py coverage --csv_template "data/{dataset}.csv" --datasets Small_HI Small_LI
                                                    # share of single-transaction pairs (R1.3)
  python analyze.py desc_corr --cache_dir cache --datasets Small_HI Small_LI      # needs torch
  python analyze.py gate --run Small_HI__pbcc_causal__s0 --cache_dir cache --csv_template ...  # needs torch

Outputs go to runs/analysis/*.csv and *.md
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
try:
    from tqdm import tqdm
except ImportError:          # progress bars are optional here
    def tqdm(x, **kw):
        return x

METRICS = ["f1", "precision", "recall", "pr_auc", "ap", "recall_at_p90", "prec_at_0.001", "rec_at_0.001"]
BUCKETS = [(1, 1, "1"), (2, 5, "2-5"), (6, 20, "6-20"), (21, 10 ** 12, ">20")]


def out_path(a, name):
    d = os.path.join(a.runs, "analysis")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def save(df, a, name, floatfmt=".2f"):
    df.to_csv(out_path(a, name + ".csv"), index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        md = df.to_string(index=False)
    with open(out_path(a, name + ".md"), "w") as f:
        f.write(md + "\n")
    print(md)


def load_results(runs):
    rows = []
    for p in glob.glob(os.path.join(runs, "results", "*.json")):
        r = json.load(open(p))
        row = dict(run=r["run"], dataset=r["dataset"], exp=r["exp"], seed=r["seed"], past=r["past_only"],
                   best_epoch=r["best_epoch"], cond_params=r.get("cond_params", 0), hours=r.get("hours", np.nan),
                   missing_test=r.get("missing_test_seeds", 0))
        for k in METRICS:
            row[k] = r["test"].get(k, np.nan)
        row["f1_tuned"] = r["test_tuned"]["f1"]
        row["val_f1"] = r["val"]["f1"]
        rows.append(row)
    if not rows:
        raise SystemExit(f"no results in {runs}/results")
    return pd.DataFrame(rows)


def preds(runs, run):
    z = np.load(os.path.join(runs, "preds", f"{run}.npz"))
    return z["test_gid"], z["test_prob"], z["test_y"]


def temporal_split_np(ts, split_per=(0.6, 0.2, 0.2)):
    n_days = int(ts.max() / 86400 + 1)
    day_inds = [np.nonzero((ts >= d * 86400) & (ts < (d + 1) * 86400))[0] for d in range(n_days)]
    d_ts = np.array([len(x) for x in day_inds])
    best = None
    for i, j in itertools.combinations(range(len(d_ts)), 2):
        tot = [d_ts[:i].sum(), d_ts[i:j].sum(), d_ts[j:].sum()]
        s = sum(tot)
        sc = max(abs(v / s - t) / t for v, t in zip(tot, split_per))
        if best is None or sc < best[0]:
            best = (sc, i, j)
    _, i, j = best
    cat = lambda r: np.concatenate([day_inds[d] for d in r]) if len(r) else np.empty(0, int)
    return cat(range(i)), cat(range(i, j)), cat(range(j, len(d_ts)))


def pair_table(csv):
    """Per transaction (row order = global edge id): full multiplicity of its pair and
    causal prefix count (number of the pair's transactions up to and including it)."""
    df = pd.read_csv(csv, usecols=["Timestamp", "from_id", "to_id", "Is Laundering"])
    df["Timestamp"] -= df["Timestamp"].min()
    df["gid"] = np.arange(len(df))
    g = df.groupby(["from_id", "to_id"], sort=False)
    df["n_full"] = g["gid"].transform("size")
    df = df.sort_values(["Timestamp", "gid"], kind="stable")
    df["n_prefix"] = df.groupby(["from_id", "to_id"], sort=False).cumcount() + 1
    return df.sort_values("gid").reset_index(drop=True)


def bucket_of(n):
    lab = np.empty(len(n), dtype=object)
    for lo, hi, name in BUCKETS:
        lab[(n >= lo) & (n <= hi)] = name
    return lab


def f1_np(pred, y, w=None):
    w = np.ones(len(y)) if w is None else w
    tp = (w * (pred & y)).sum(-1)
    fp = (w * (pred & ~y)).sum(-1)
    fn = (w * (~pred & y)).sum(-1)
    return 2 * tp / np.clip(2 * tp + fp + fn, 1e-12, None)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
def cmd_summary(a):
    df = load_results(a.runs)
    cols = METRICS + ["f1_tuned", "val_f1"]
    g = df.groupby(["dataset", "past", "exp"])
    mean, std, n = g[cols].mean() * 100, g[cols].std(ddof=1) * 100, g.size()
    out = mean.copy().astype(object)
    for c in cols:
        out[c] = [f"{m:.2f} ± {s:.2f}" if np.isfinite(s) else f"{m:.2f}" for m, s in zip(mean[c], std[c])]
    out["seeds"] = n
    out["cond_params"] = g["cond_params"].first()
    out["best_epoch"] = g["best_epoch"].mean().round(1)
    out["hours"] = g["hours"].mean().round(2)
    out["missing_test"] = g["missing_test"].max()
    save(out.reset_index(), a, "summary")


def boot_f1_diff(runs, run_a, run_b, B, rng):
    ga, pa, ya = preds(runs, run_a)
    gb, pb, yb = preds(runs, run_b)
    common, ia, ib = np.intersect1d(ga, gb, return_indices=True)
    pa, pb, y = pa[ia] > 0.5, pb[ib] > 0.5, ya[ia].astype(bool)
    assert (y == yb[ib].astype(bool)).all()
    obs = f1_np(pa, y) - f1_np(pb, y)
    S = pa | pb | y                      # other transactions do not change either F1
    pa, pb, y = pa[S], pb[S], y[S]
    w = rng.poisson(1.0, size=(B, S.sum()))          # Poisson bootstrap over the test set
    return obs, f1_np(pa, y, w) - f1_np(pb, y, w)


def cmd_compare(a):
    df = load_results(a.runs)
    rng = np.random.default_rng(0)
    rows = []
    for (ds, past), sub in df.groupby(["dataset", "past"]):
        A = sub[sub.exp == a.main].set_index("seed")
        if A.empty:
            continue
        fam = []
        for other in a.others:
            Bq = sub[sub.exp == other].set_index("seed")
            if Bq.empty:
                continue
            fa, fb = A["f1"].values, Bq["f1"].values
            welch = stats.ttest_ind(fa, fb, equal_var=False).pvalue if len(fa) > 1 and len(fb) > 1 else np.nan
            mwu = stats.mannwhitneyu(fa, fb, alternative="two-sided").pvalue if len(fa) > 1 and len(fb) > 1 else np.nan
            seeds = sorted(set(A.index) & set(Bq.index))
            boots, obs = [], []
            for s in tqdm(seeds, desc=f"bootstrap {ds} {a.main} vs {other}", ascii=True):
                o, d = boot_f1_diff(a.runs, A.loc[s, "run"], Bq.loc[s, "run"], a.n_boot, rng)
                obs.append(o)
                boots.append(d)
            if boots:
                d = np.mean(boots, axis=0)
                lo, hi = np.percentile(d, [2.5, 97.5]) * 100
                pb = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / a.n_boot)
            else:
                lo = hi = pb = np.nan
            fam.append(dict(dataset=ds, past=past, main=a.main, other=other, n_main=len(fa), n_other=len(fb),
                            main_f1=fa.mean() * 100, other_f1=fb.mean() * 100, delta_pp=(fa.mean() - fb.mean()) * 100,
                            delta_pr_auc_pp=(A["pr_auc"].mean() - Bq["pr_auc"].mean()) * 100,
                            p_welch=welch, p_mwu=mwu, boot_ci_lo=lo, boot_ci_hi=hi, p_boot=pb, paired_seeds=len(seeds)))
        if fam:
            for key in ("p_welch", "p_boot"):
                p = np.array([r[key] for r in fam], float)
                ok = np.isfinite(p)
                adj = np.full_like(p, np.nan)
                adj[ok] = holm(p[ok])
                for r, v in zip(fam, adj):
                    r[key + "_holm"] = v
            rows += fam
    save(pd.DataFrame(rows), a, f"compare_{a.main}", floatfmt=".4g")


def cmd_strata(a):
    df = load_results(a.runs)
    rows = []
    for ds in sorted(df.dataset.unique()):
        csv = a.csv_template.format(dataset=ds)
        if not os.path.exists(csv):
            print(f"skip {ds}: {csv} not found")
            continue
        pt = pair_table(csv)
        for exp in a.exps:
            sel = df[(df.dataset == ds) & (df.exp == exp) & (~df.past)]
            for _, r in tqdm(list(sel.iterrows()), desc=f"strata {ds} {exp}", ascii=True):
                gid, prob, y = preds(a.runs, r["run"])
                for col in ("n_full", "n_prefix"):
                    lab = bucket_of(pt[col].values[gid])
                    for _, _, name in BUCKETS:
                        m = lab == name
                        if m.sum() == 0:
                            continue
                        yy = y[m].astype(bool)
                        rows.append(dict(dataset=ds, exp=exp, seed=r["seed"], by=col, bucket=name,
                                         n_tx=int(m.sum()), n_pos=int(yy.sum()),
                                         f1=f1_np(prob[m] > 0.5, yy) * 100))
    if not rows:
        return
    raw = pd.DataFrame(rows)
    g = raw.groupby(["dataset", "by", "bucket", "exp"])
    out = g.agg(n_tx=("n_tx", "first"), n_pos=("n_pos", "first"), f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                seeds=("seed", "nunique")).reset_index()
    save(out, a, "strata")


def cmd_coverage(a):
    rows = []
    for ds in a.datasets:
        pt = pair_table(a.csv_template.format(dataset=ds))
        tr, va, te = temporal_split_np(pt["Timestamp"].values)
        y = pt["Is Laundering"].values.astype(bool)
        for split, idx in (("all", np.arange(len(pt))), ("train", tr), ("test", te)):
            nf, npf, yy = pt["n_full"].values[idx], pt["n_prefix"].values[idx], y[idx]
            pairs = pt.iloc[idx].groupby(["from_id", "to_id"]).size()
            rows.append(dict(dataset=ds, split=split, n_tx=len(idx), n_pairs=len(pairs),
                             pct_pairs_single_within_split=100 * (pairs == 1).mean(),
                             pct_tx_in_single_pairs=100 * (nf == 1).mean(),
                             pct_laundering_in_single_pairs=100 * (nf[yy] == 1).mean() if yy.any() else np.nan,
                             pct_tx_first_of_pair=100 * (npf == 1).mean(),
                             pct_laundering_first_of_pair=100 * (npf[yy] == 1).mean() if yy.any() else np.nan,
                             median_pair_size=float(np.median(pairs.values))))
    save(pd.DataFrame(rows), a, "coverage")


def _load_ctx_and_arrays(a, ds, cfg=None):
    import torch
    cfg = cfg or dict(temperature=3.0, clip=2.0, ftc_divide_np=True)
    A = torch.load(os.path.join(a.cache_dir, f"{ds}_arrays.pt"), weights_only=False)
    tag = f"T{cfg['temperature']}_c{cfg['clip']}_d{int(cfg['ftc_divide_np'])}"
    ctx = torch.load(os.path.join(a.cache_dir, f"{ds}_ctx_{tag}.pt")).numpy()
    return A, ctx


def cmd_desc_corr(a):
    names = ["f_tc", "f_std", "f_vol", "f_mv", "f_sk", "f_dur"]
    rng = np.random.default_rng(0)
    for ds in a.datasets:
        A, ctx = _load_ctx_and_arrays(a, ds)
        tr = A["tr"].numpy()
        tr = rng.choice(tr, size=min(len(tr), 2_000_000), replace=False)
        X = pd.DataFrame(ctx[tr], columns=names)
        corr = X.corr(method="spearman").round(3)
        corr.insert(0, "descriptor", names)
        save(corr, a, f"desc_corr_{ds}", floatfmt=".3f")
        Z = (X - X.mean()) / X.std().replace(0, 1)
        vif = []
        for c in names:
            others = Z.drop(columns=c).values
            beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(Z)), others], Z[c].values, rcond=None)
            res = Z[c].values - np.c_[np.ones(len(Z)), others] @ beta
            r2 = 1 - res.var() / max(Z[c].values.var(), 1e-12)
            vif.append(dict(descriptor=c, r2_on_others=r2, vif=1 / max(1 - r2, 1e-12)))
        save(pd.DataFrame(vif), a, f"desc_vif_{ds}", floatfmt=".3f")


def cmd_gate(a):
    """Gate values gamma = sigmoid(w . Norm(ctx) + b) of layer `--layer`, forward edges, on TEST transactions.
    Works for causal PBCC runs with norm 'ln' (the paper setting)."""
    import torch
    r = json.load(open(os.path.join(a.runs, "results", f"{a.run}.json")))
    cfg, ds = r["cfg"], r["dataset"]
    assert cfg["mode"] == "pbcc" and cfg["causal"] and cfg["norm"] == "ln", "gate analysis: causal PBCC with LN only"
    sd = torch.load(os.path.join(a.runs, "ckpt", f"{a.run}.pt"), map_location="cpu")
    key = [k for k in sd if f"edge_aggrs.{a.layer}." in k and k.endswith("gate.weight") and "rev_to" not in k]
    assert len(key) == 1, f"could not identify the gate parameters, candidates: {key}"
    pre = key[0][: -len("gate.weight")]
    w, b = sd[pre + "gate.weight"].numpy().ravel(), float(sd[pre + "gate.bias"].numpy()[0])
    g_ln, b_ln = sd[pre + "ctx_norm.weight"].numpy(), sd[pre + "ctx_norm.bias"].numpy()
    A, ctx = _load_ctx_and_arrays(a, ds, cfg)
    mask = np.ones(6, bool) if cfg["desc_mask"] is None else np.array(cfg["desc_mask"], bool)
    te = A["te"].numpy()
    X = ctx[te][:, mask]
    Xn = (X - X.mean(1, keepdims=True)) / np.sqrt(X.var(1, keepdims=True) + 1e-5) * g_ln + b_ln
    gamma = 1 / (1 + np.exp(-(Xn @ w + b)))
    y = A["y"].numpy()[te].astype(bool)
    n_prefix = np.expm1(ctx[te][:, 2]).round().astype(int)
    rows = [dict(group="all", n=len(gamma), mean=gamma.mean(), median=np.median(gamma), std=gamma.std())]
    for name, m in (("licit", ~y), ("laundering", y)):
        rows.append(dict(group=name, n=int(m.sum()), mean=gamma[m].mean(), median=np.median(gamma[m]), std=gamma[m].std()))
    lab = bucket_of(n_prefix)
    for _, _, name in BUCKETS:
        m = lab == name
        if m.any():
            rows.append(dict(group=f"n_prefix {name}", n=int(m.sum()), mean=gamma[m].mean(),
                             median=np.median(gamma[m]), std=gamma[m].std()))
    names = np.array(["f_tc", "f_std", "f_vol", "f_mv", "f_sk", "f_dur"])[mask]
    for i, nme in enumerate(names):
        rows.append(dict(group=f"spearman(gamma, {nme})", n=len(gamma),
                         mean=stats.spearmanr(gamma, X[:, i]).statistic, median=np.nan, std=np.nan))
    weights = pd.DataFrame(dict(descriptor=names, w=w, ln_gain=g_ln, ln_bias=b_ln))
    save(pd.DataFrame(rows), a, f"gate_{a.run}_L{a.layer}", floatfmt=".4f")
    save(weights, a, f"gate_weights_{a.run}_L{a.layer}", floatfmt=".4f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["summary", "compare", "strata", "coverage", "desc_corr", "gate"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--main", default="pbcc_causal")
    ap.add_argument("--others", nargs="+", default=["pna", "mega_pna", "mega_pna_dwb", "fc", "cg", "film",
                                                    "pbcc_nobias", "pbcc_shuffle", "pbcc_np_only", "pbcc_inbatch"])
    ap.add_argument("--exps", nargs="+", default=["pbcc_causal", "pna"])
    ap.add_argument("--datasets", nargs="+", default=["Small_HI", "Small_LI"])
    ap.add_argument("--csv_template", default="data/{dataset}.csv")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--run")
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()

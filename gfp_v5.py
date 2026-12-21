#!/usr/bin/env python
"""
gfp_v4.py - GFP + XGBoost baseline (Blanusa et al., ICAIF 2024, "Graph Feature Preprocessor") on OUR protocol,
optionally with our pair descriptors (PDC) as extra columns.

  pip install snapml xgboost            (snapml provides GraphFeaturePreprocessor; free to use)
  python gfp_v4.py --csv data/Small_HI.csv --dataset Small_HI --pdc none dev --seeds 0 1 2

Protocol
  * same formatted csv, same day-based 60/20/20 split as every GNN (common_v4.temporal_split)
  * GFP is streamed over ALL transactions in time order in batches of --gfp_batch (paper: 128 / 2048): the
    features of a transaction use only transactions up to its batch (as in the GFP paper)
  * GFP settings follow the paper: scatter-gather window 6 h, other patterns 1 day, simple cycles up to length 10,
    vertex statistics of amount and timestamp; bins are ours (the paper does not list them)
  * XGBoost: random search (--trials, default 20) in the paper's search space (Table 3: num_round <= 1000,
    max_depth 1-15, lr 10^[-2.5,-1], lambda 10^[-2,2], scale_pos_weight 1-10, colsample 0.5-1, subsample 0.5-1),
    early stopping (20 rounds) on validation AUC-PR, best trial by validation average precision; the chosen
    configuration is then retrained with every seed
Outputs (new folders): cache_gfp_v4/<dataset>_gfp_b<batch>.npy, runs_gfp_v4/{results,preds}/<run>.json/.npz
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import pandas as pd

from common_v4 import best_threshold, metrics, temporal_split

try:
    import xgboost as xgb
except ImportError:
    xgb = None


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def gfp_params(threads):
    bins_small = [2, 3, 4, 5, 6, 8, 10]
    bins_cyc = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    return {
        "num_threads": threads, "time_window": 86400,
        "vertex_stats": True, "vertex_stats_tw": 86400, "vertex_stats_cols": [3, 4],   # timestamp, amount
        "vertex_stats_feats": [0, 1, 2, 3, 4, 8, 9, 10],              # fan, deg, ratio, avg, sum, var, skew, kurt
        "fan": True, "fan_tw": 86400, "fan_bins": bins_small,
        "degree": True, "degree_tw": 86400, "degree_bins": bins_small,
        "scatter-gather": True, "scatter-gather_tw": 21600, "scatter-gather_bins": bins_small,
        "temp-cycle": True, "temp-cycle_tw": 86400, "temp-cycle_bins": bins_cyc,
        "lc-cycle": True, "lc-cycle_tw": 86400, "lc-cycle_len": 10, "lc-cycle_bins": bins_cyc,
    }


def gfp_features(df, args):
    path = os.path.join(args.cache_dir, f"{args.dataset}_gfp_b{args.gfp_batch}.npy")
    if os.path.exists(path):
        log(f"loading cached GFP features {path}")
        return np.load(path, mmap_mode="r")
    from snapml import GraphFeaturePreprocessor
    E = len(df)
    base = np.column_stack([np.arange(E, dtype=np.float64), df["from_id"].to_numpy(np.float64),
                            df["to_id"].to_numpy(np.float64), df["t"].to_numpy(np.float64),
                            df["Amount Received"].to_numpy(np.float64)])
    order = np.argsort(base[:, 3], kind="stable")                  # stream in time order
    gp = GraphFeaturePreprocessor()
    gp.set_params(gfp_params(args.threads))
    out, t0 = None, time.time()
    for k, i in enumerate(range(0, E, args.gfp_batch)):
        idx = order[i:i + args.gfp_batch]
        chunk = np.ascontiguousarray(base[idx])
        # transform() inserts the batch into the in-memory graph and returns it with the features appended;
        # fit_transform would insert the first batch twice (fit + transform), so transform is used throughout
        enr = gp.transform(chunk)
        if out is None:
            out = np.empty((E, enr.shape[1] - base.shape[1]), dtype=np.float32)
            log(f"GFP: {out.shape[1]} graph features per transaction")
        out[idx] = enr[:, base.shape[1]:]
        if k % 2000 == 0:
            log(f"GFP streaming {i + len(idx)}/{E} ({(time.time() - t0) / 60:.1f} min)")
    os.makedirs(args.cache_dir, exist_ok=True)
    tmp = path[:-4] + ".tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, path)
    log(f"GFP features done in {(time.time() - t0) / 60:.1f} min -> {path}")
    del out, gp, base
    return np.load(path, mmap_mode="r")                # memory-mapped: not held in RAM


def design(df, G, pdc, args, rows):
    """feature frame of the given rows only (train, val or test), so the full table is never held in RAM;
    categories are taken from the whole column, so their codes are the same in the three splits"""
    cols = [np.log1p(df["Amount Received"].to_numpy(np.float64)[rows]), df["t"].to_numpy(np.float64)[rows]]
    names = ["log_amount_received", "timestamp"]
    if "Amount Sent" in df:
        cols.append(np.log1p(df["Amount Sent"].to_numpy(np.float64)[rows]))
        names.append("log_amount_sent")
    cat = ["Received Currency", "Payment Format"] + (["Sent Currency"] if "Sent Currency" in df else [])
    X = pd.DataFrame(np.column_stack(cols), columns=names)
    for c in cat:
        full = df[c].astype(str).to_numpy()
        X[c.replace(" ", "_")] = pd.Categorical(full[rows], categories=sorted(set(full)))
    Gr = np.asarray(G[rows], dtype=np.float32)          # only these rows are read from the memory-mapped file
    for i in range(Gr.shape[1]):
        X[f"gfp_{i}"] = Gr[:, i]
    del Gr
    if pdc != "none":
        z = np.load(os.path.join(args.feats_dir, f"{args.dataset}_pdc.npz"), allow_pickle=True)
        names_ = [str(n) for n in z["names"]]
        prof = ["f_tc", "f_std", "f_vol", "f_mv", "f_sk", "f_dur"]
        keep = {"all": names_, "prof": prof}.get(pdc, [n for n in names_ if n not in prof])
        P = z["X"][:, [names_.index(n) for n in keep]]
        assert P.shape[0] == len(df)
        if pdc == "dev_shuffle":
            P = P[np.random.default_rng(12345).permutation(P.shape[0])]
        P = P[rows]
        for j, n in enumerate(keep):
            X[f"pdc_{n}"] = P[:, j]
    return X.copy()                                     # one consolidated block


def sample_params(rng):
    return dict(max_depth=int(rng.integers(1, 16)), learning_rate=float(10 ** rng.uniform(-2.5, -1)),
                reg_lambda=float(10 ** rng.uniform(-2, 2)), scale_pos_weight=float(rng.uniform(1, 10)),
                colsample_bytree=float(rng.uniform(0.5, 1.0)), subsample=float(rng.uniform(0.5, 1.0)))


class Mats:
    """train / val / test matrices built once, one split at a time; the training matrix is an xgboost
    QuantileDMatrix (histogram bins, 1 byte per value), not a float copy per fit -> several times less RAM"""

    def __init__(self, make, tr, ytr, va, yva, te, args):
        self.yva = yva
        X = make(tr)
        self.ncol = X.shape[1]
        if xgb is None:                                  # testing fallback only
            self.Xtr, self.ytr, self.Xva, self.Xte = X, ytr, make(va), make(te)
            return
        self.dtr = xgb.QuantileDMatrix(X, label=ytr, enable_categorical=True, max_bin=256, nthread=args.threads)
        del X
        gc.collect()
        X = make(va)
        self.dva = xgb.DMatrix(X, label=yva, enable_categorical=True, nthread=args.threads)
        del X
        X = make(te)
        self.dte = xgb.DMatrix(X, enable_categorical=True, nthread=args.threads)
        del X
        gc.collect()


def fit(M, p, seed, args):
    """same model as XGBClassifier(n_estimators=1000, early_stopping_rounds=20, eval_metric='aucpr', hist)"""
    if xgb is None:
        Xtr, ytr = M.Xtr, M.ytr                                                 # testing fallback only
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                           max_iter=200, random_state=seed, categorical_features="from_dtype")
        m.fit(Xtr, ytr)
        return m, m.n_iter_
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device=args.device,
                  seed=seed, nthread=args.threads, max_bin=256, **p)
    m = xgb.train(params, M.dtr, num_boost_round=1000, evals=[(M.dva, "val")], early_stopping_rounds=20,
                  verbose_eval=False)
    return m, int(m.best_iteration)


def proba(m, M, which):
    if xgb is None:
        return m.predict_proba(M.Xva if which == "va" else M.Xte)[:, 1].astype(np.float32)
    d = M.dva if which == "va" else M.dte
    return m.predict(d, iteration_range=(0, m.best_iteration + 1)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pdc", nargs="+", default=["none", "dev"], choices=["none", "dev", "dev_shuffle"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--gfp_batch", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--device", default="cuda", help="xgboost device: cuda or cpu")
    ap.add_argument("--feats_dir", default="feats_v4")
    ap.add_argument("--cache_dir", default="cache_gfp_v4")
    ap.add_argument("--out_dir", default="runs_gfp_v4")
    ap.add_argument("--gfp_features", default="", help="(testing) precomputed feature .npy instead of snapml")
    args = ap.parse_args()
    for sub in ("results", "preds"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

    df = pd.read_csv(args.csv)
    df["t"] = df["Timestamp"] - df["Timestamp"].min()
    y = df["Is Laundering"].to_numpy().astype(np.int64)
    tr, va, te, days = temporal_split(df["t"].to_numpy())
    log(f"{args.dataset}: {len(df)} transactions, split days {days}, train/val/test {len(tr)}/{len(va)}/{len(te)}, "
        f"laundering {y[tr].sum()}/{y[va].sum()}/{y[te].sum()}; xgboost {'OK' if xgb else 'MISSING (sklearn fallback)'}")
    G = np.load(args.gfp_features) if args.gfp_features else gfp_features(df, args)

    for pdc in args.pdc:
        exp = "GFP-XGB" + ("" if pdc == "none" else "_pdc" if pdc == "dev" else f"_pdc{pdc}")
        todo = [s for s in args.seeds
                if not os.path.exists(os.path.join(args.out_dir, "results", f"{args.dataset}__{exp}__s{s}.json"))]
        if not todo:
            log(f"{exp}: all seeds done")
            continue
        ytr, yva, yte = y[tr], y[va], y[te]
        M = Mats(lambda rows: design(df, G, pdc, args, rows), tr, ytr, va, yva, te, args)
        ncol = M.ncol
        log(f"{exp}: {ncol} columns; random search with {args.trials} trials")
        search_path = os.path.join(args.out_dir, "results", f"{args.dataset}__{exp}__search.json")
        if os.path.exists(search_path):
            best = json.load(open(search_path))["best"]
            log(f"reusing search result {search_path}")
        else:
            rng = np.random.default_rng(0)
            trials = []
            for k in range(args.trials):
                p = sample_params(rng)
                t0 = time.time()
                m, it = fit(M, p, 0, args)
                vp = proba(m, M, "va")
                mv = metrics(vp, yva)
                trials.append(dict(params=p, best_iteration=it, val_ap=mv["ap"], val_pr_auc=mv["pr_auc"],
                                   val_f1=mv["f1"], minutes=(time.time() - t0) / 60))
                log(f"  trial {k + 1}/{args.trials}: val AP {mv['ap']:.4f} PR-AUC {mv['pr_auc']:.4f} "
                    f"F1 {mv['f1']:.4f} (it {it}, {(time.time() - t0) / 60:.1f} min) {p}")
            best = max(trials, key=lambda d: d["val_ap"])["params"]
            with open(search_path, "w") as f:
                json.dump(dict(best=best, trials=trials), f, indent=1)
        for seed in todo:
            run = f"{args.dataset}__{exp}__s{seed}"
            t0 = time.time()
            m, it = fit(M, best, seed, args)
            vp, tp = proba(m, M, "va"), proba(m, M, "te")
            thr = best_threshold(vp, yva)
            res = dict(run=run, dataset=args.dataset, exp=exp, seed=seed, params=best, best_iteration=it,
                       gfp_batch=args.gfp_batch, n_features=int(ncol), hours=(time.time() - t0) / 3600,
                       val=metrics(vp, yva), test=metrics(tp, yte), test_tuned=metrics(tp, yte, thr=thr))
            with open(os.path.join(args.out_dir, "results", f"{run}.json"), "w") as f:
                json.dump(res, f, indent=1, default=float)
            np.savez_compressed(os.path.join(args.out_dir, "preds", f"{run}.npz"),
                                val_gid=va, val_prob=vp, val_y=yva, test_gid=te, test_prob=tp, test_y=yte)
            t_ = res["test"]
            log(f"{run}: TEST F1 {t_['f1']:.4f} AP {t_['ap']:.4f} PR-AUC {t_['pr_auc']:.4f} | "
                f"tuned thr {thr:.3f} F1 {res['test_tuned']['f1']:.4f}")


if __name__ == "__main__":
    main()

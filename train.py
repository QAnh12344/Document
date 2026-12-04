#!/usr/bin/env python
"""
train.py - PairCtx-GNN (revision version): one run = one (dataset, experiment, seed).

Built on the MEGA-GNN code base the authors used (two-stage multigraph message
passing, reverse MP, per-batch port numbering, ego IDs, PNAConv), with:
  * PBCC implemented exactly as in the manuscript (pbcc.py)
  * causal (prefix) pair descriptors, precomputed once, cached
  * every control experiment requested by the reviewers (see EXPERIMENTS)
  * optional fully past-only protocol (temporal neighbour sampling)
  * seed edges that the sampler did not include are added back, so every
    validation/test transaction is scored exactly once
  * model selection on validation F1; test is evaluated ONCE with the best checkpoint
  * saves metrics (JSON) + per-transaction probabilities (NPZ) for significance tests

Single GPU : python train.py --csv data/Small_HI.csv --dataset Small_HI --exp pbcc_causal --seed 0
Multi GPU  : torchrun --nproc_per_node=2 train.py ...   (same arguments)
"""
import argparse
import itertools
import json
import os
import random
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import sklearn.metrics as skm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.data import HeteroData
from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.nn import BatchNorm, Linear, PNAConv, to_hetero
from torch_geometric.nn.aggr import DegreeScalerAggregation
from torch_geometric.transforms import BaseTransform, Compose
from torch_geometric.utils import degree
from tqdm import tqdm

from pbcc import PBCCAgg, causal_pair_descriptors, compute_s_z, pair_degree_histogram

try:
    import ports_cpp  # C++ port numbering from the MEGA-GNN repo (preferred, identical to earlier runs)
except ImportError:
    ports_cpp = None

EDGE_FEATS = ["Timestamp", "Amount Received", "Received Currency", "Payment Format"]
FWD, REV = ("node", "to", "node"), ("node", "rev_to", "node")

# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
BASE = dict(mode="pbcc", causal=True, loss="dwb", gate_pos="pre", proj_bias=True, desc_mask=None,
            norm="ln", shuffle_ctx=False, temperature=3.0, clip=2.0, ftc_divide_np=True,
            raw_amount=False, pair_deg="train")
DESC = ["f_tc", "f_std", "f_vol", "f_mv", "f_sk", "f_dur"]


def _e(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


EXPERIMENTS = {
    # Phase 1 - decisive comparison
    "pna": _e(mode="pna", causal=False),                     # unconditioned PNAAgg (same projection/residual)
    "pbcc_inbatch": _e(causal=False),                        # PBCC exactly as written (batch, full window)
    "pbcc_causal": _e(),                                     # PBCC with causal prefix descriptors (proposed main)
    "fc_inbatch": _e(mode="fc", causal=False),               # FC with log amounts
    "fc_old": _e(mode="fc", causal=False, raw_amount=True, pair_deg="batch"),  # exact replica of the old script
    # Phase 2 - baselines under one protocol + loss disentangling
    "mega_pna": _e(mode="mega_pna", causal=False, loss="ce"),
    "mega_pna_dwb": _e(mode="mega_pna", causal=False, loss="dwb"),
    "pbcc_causal_ce": _e(loss="ce"),
    # Phase 3 - mechanism controls (R1.2, R2.1)
    "cg": _e(mode="cg"),
    "fc": _e(mode="fc"),
    "film": _e(mode="film"),
    "pbcc_nobias": _e(proj_bias=False),
    "pbcc_inbatch_nobias": _e(causal=False, proj_bias=False),
    "pbcc_post": _e(causal=False, gate_pos="post"),          # compare with pbcc_inbatch
    "pbcc_shuffle": _e(shuffle_ctx=True),
    "pbcc_np_only": _e(desc_mask=[0, 0, 1, 0, 0, 0]),
    # Phase 4 - descriptors (R1.3, R2.3)
    "pbcc_temporal": _e(desc_mask=[1, 1, 0, 0, 0, 1]),
    "pbcc_flow": _e(desc_mask=[0, 0, 1, 1, 1, 0]),
    "pbcc_ftc_fix": _e(ftc_divide_np=False),
    "pbcc_temp1": _e(temperature=1.0),
    "pbcc_temp10": _e(temperature=10.0),
    "pbcc_clip1": _e(clip=1.0),
    "pbcc_clip5": _e(clip=5.0),
    "pbcc_norm_bn": _e(norm="bn"),
    "pbcc_norm_none": _e(norm="none"),
}
for _i, _name in enumerate(DESC):
    _m = [1] * 6
    _m[_i] = 0
    EXPERIMENTS[f"pbcc_loo_{_name}"] = _e(desc_mask=_m)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(msg, rank=0):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def temporal_split(timestamps, split_per=(0.6, 0.2, 0.2)):
    """Day-based 60/20/20 split - identical search to Multi-GNN / MEGA-GNN code."""
    ts = timestamps.numpy()
    n_days = int(ts.max() / 86400 + 1)
    day_inds = [np.nonzero((ts >= d * 86400) & (ts < (d + 1) * 86400))[0] for d in range(n_days)]
    d_ts = np.array([len(x) for x in day_inds])
    best = None
    for i, j in itertools.combinations(range(len(d_ts)), 2):
        tot = [d_ts[:i].sum(), d_ts[i:j].sum(), d_ts[j:].sum()]
        s = sum(tot)
        score = max(abs(v / s - t) / t for v, t in zip(tot, split_per))
        if best is None or score < best[0]:
            best = (score, i, j)
    _, i, j = best

    def cat(days):
        days = list(days)
        return torch.from_numpy(np.concatenate([day_inds[d] for d in days])).long() if days else torch.empty(0, dtype=torch.long)

    return cat(range(i)), cat(range(i, j)), cat(range(j, len(d_ts))), (i, j)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _atomic_save(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_arrays(csv, cache_dir, dataset):
    path = os.path.join(cache_dir, f"{dataset}_arrays.pt")
    if os.path.exists(path):
        log(f"loading cached arrays {path}")
        return torch.load(path, weights_only=False)
    log(f"reading {csv} (first time only, then cached) ...")
    df = pd.read_csv(csv)
    df["Timestamp"] = df["Timestamp"] - df["Timestamp"].min()
    A = dict(
        src=torch.from_numpy(df["from_id"].to_numpy()).long(),
        dst=torch.from_numpy(df["to_id"].to_numpy()).long(),
        t=torch.from_numpy(df["Timestamp"].to_numpy()).long(),               # raw seconds
        y=torch.from_numpy(df["Is Laundering"].to_numpy()).long(),
        amount=torch.from_numpy(df["Amount Received"].to_numpy()).double(),   # raw amount
        ea=torch.from_numpy(df[EDGE_FEATS].to_numpy()).float(),
    )
    del df
    A["N"] = int(torch.maximum(A["src"].max(), A["dst"].max()).item()) + 1
    A["tr"], A["va"], A["te"], A["split_days"] = temporal_split(A["t"])
    A["z"] = torch.log1p(A["amount"].clamp_min(0))
    _, A["pair_id"] = torch.unique(A["src"] * A["N"] + A["dst"], return_inverse=True)
    A["s_z"] = compute_s_z(A["z"][A["tr"]])
    _atomic_save(A, path)
    return A


def load_ctx(A, cfg, cache_dir, dataset):
    if not cfg["causal"]:
        return torch.zeros(A["t"].numel(), 0)
    tag = f"T{cfg['temperature']}_c{cfg['clip']}_d{int(cfg['ftc_divide_np'])}"
    path = os.path.join(cache_dir, f"{dataset}_ctx_{tag}.pt")
    if os.path.exists(path):
        log(f"loading cached causal descriptors {path}")
        return torch.load(path)
    log("computing causal pair descriptors (first time only, may take several minutes) ...")
    ctx = causal_pair_descriptors(A["src"], A["dst"], A["t"].double(), A["z"], A["s_z"],
                                  temperature=cfg["temperature"], clip=cfg["clip"],
                                  ftc_divide_np=cfg["ftc_divide_np"])
    _atomic_save(ctx, path)
    return ctx


def _znorm(x, ref):
    mu, sd = ref.mean(0), ref.std(0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def build_graphs(A, ctx, norm_stats="split", raw_amount=False):
    """tr graph = train edges; val graph = train+val edges; test graph = all edges
    (standard Multi-GNN protocol).
    norm_stats='split' (default): each graph z-normalised with its own statistics, exactly as in
    Multi-GNN / MEGA-GNN (keeps the Timestamp feature in range for val/test).
    norm_stats='train': all graphs normalised with training statistics."""
    # raw_amount=True reproduces the old script, which passed the RAW 'Amount Received' as "log_amounts"
    zf = A["amount"].float() if raw_amount else A["z"].float()
    ea_train_norm = _znorm(A["ea"], A["ea"][A["tr"]]) if norm_stats == "train" else None

    def make(eids):
        ea_e = ea_train_norm[eids] if ea_train_norm is not None else _znorm(A["ea"][eids], A["ea"][eids])
        d = HeteroData()
        d["node"].x = torch.zeros(A["N"], 1)           # = z_norm(ones) in Multi-GNN
        ei = torch.stack([A["src"][eids], A["dst"][eids]])
        shared = dict(edge_attr=ea_e, timestamps=A["t"][eids], log_amounts=zf[eids],
                      ctx=ctx[eids], simp_edge_batch=A["pair_id"][eids], gid=eids.clone())
        for et, idx in ((FWD, ei), (REV, ei.flip(0))):
            d[et].edge_index = idx
            for k, v in shared.items():
                d[et][k] = v                             # same tensor objects: no extra memory
        d[FWD].y = A["y"][eids]
        return d

    tr, va = A["tr"], A["va"]
    tr_data = make(tr)
    val_data = make(torch.cat([tr, va]))
    te_data = make(torch.arange(A["t"].numel()))
    seeds = dict(tr=torch.arange(tr.numel()),
                 va=torch.arange(tr.numel(), tr.numel() + va.numel()),
                 te=A["te"].clone())                     # positions inside the respective graph
    return tr_data, val_data, te_data, seeds


class AddEgoIds(BaseTransform):
    def forward(self, data):
        x = data["node"].x
        ids = torch.zeros((x.shape[0], 1), device=x.device)
        ids[torch.unique(data[FWD].edge_label_index.view(-1))] = 1
        data["node"].x = torch.cat([x, ids], dim=1)
        return data


class PrepareBatch(BaseTransform):
    """Adds missing seed edges + port numbers and stores the seed mask, inside the loader,
    so that with --num_workers > 0 this CPU work runs in parallel worker processes."""

    def __init__(self, data, seed_pos):
        self.data, self.seed_pos = data, seed_pos

    def forward(self, batch):
        batch, mask, n_miss = prepare(batch, self.data, self.seed_pos)
        batch[FWD].seed_mask = mask
        batch.n_missing = n_miss
        return batch


def make_loader(data, seed_pos, args, shuffle=False, sampler=None):
    st = data[FWD]
    kw = dict(num_neighbors=args.num_neighs, edge_label_index=(FWD, st.edge_index[:, seed_pos]),
              edge_label=st.y[seed_pos], batch_size=args.batch_size,
              transform=Compose([AddEgoIds(), PrepareBatch(data, seed_pos)]),
              num_workers=args.num_workers)
    if args.num_workers > 0:
        kw.update(filter_per_worker=True, persistent_workers=True, prefetch_factor=args.prefetch)
    if args.past_only:
        kw.update(time_attr="timestamps", edge_label_time=st.timestamps[seed_pos], temporal_strategy="uniform")
    if sampler is not None:
        kw.update(sampler=sampler, shuffle=False)
    else:
        kw.update(shuffle=shuffle)
    try:
        try:
            return LinkNeighborLoader(data, **kw)
        except TypeError:                       # older PyG without filter_per_worker
            kw.pop("filter_per_worker", None)
            return LinkNeighborLoader(data, **kw)
    except Exception as ex:
        if args.past_only:
            raise RuntimeError("--past_only needs edge-level temporal sampling (PyG >= 2.5 with pyg-lib). "
                               f"Original error: {ex}")
        raise


def _ports_torch(center, other, t, N):
    """Port of each edge at `center`: rank of `other` among center's neighbours,
    ordered by first-contact time (ties by node id). Fallback if ports_cpp is missing."""
    key = center * N + other
    uniq, inv = torch.unique(key, return_inverse=True)
    ft = torch.full((uniq.numel(),), float("inf"), dtype=torch.float64).scatter_reduce(
        0, inv, t.double(), reduce="amin", include_self=False)
    c, o = uniq // N, uniq % N
    order = torch.sort(o, stable=True).indices
    order = order[torch.sort(ft[order], stable=True).indices]
    order = order[torch.sort(c[order], stable=True).indices]
    cs = c[order]
    start = torch.ones_like(cs, dtype=torch.bool)
    start[1:] = cs[1:] != cs[:-1]
    first = torch.nonzero(start).squeeze(1)
    rank = torch.arange(cs.numel()) - first[torch.cumsum(start.long(), 0) - 1]
    port = torch.empty_like(rank)
    port[order] = rank
    return port[inv]


def add_ports(batch):
    f, r = batch[FWD], batch[REV]
    ei = torch.cat([f.edge_index, r.edge_index], dim=1)
    ts = torch.cat([f.timestamps, r.timestamps])
    N = batch["node"].num_nodes
    if ports_cpp is not None:
        edges = torch.cat([ei.T, ts.view(-1, 1)], dim=1).numpy().astype("int")
        p1, p2 = ports_cpp.assign_ports(edges, ei.numpy().astype("int"), N)
        ports = torch.stack([torch.tensor(p1), torch.tensor(p2)], dim=1).float()
    else:
        ports = torch.stack([_ports_torch(ei[1], ei[0], ts, N), _ports_torch(ei[0], ei[1], ts, N)], dim=1).float()
    k = f.edge_index.size(1)
    f.edge_attr = torch.cat([f.edge_attr, ports[:k]], dim=1)
    r.edge_attr = torch.cat([r.edge_attr, ports[k:]], dim=1)


EDGE_KEYS = ("edge_attr", "timestamps", "log_amounts", "ctx", "simp_edge_batch", "gid", "y", "e_id")


def add_missing_seeds(batch, data, seed_pos, seed_gid):
    """Add seed transactions that the neighbour sampler did not include."""
    present = torch.isin(seed_gid, batch[FWD].gid)
    if bool(present.all()):
        return 0
    miss = seed_pos[~present]
    n_id = batch["node"].n_id
    srt, perm = torch.sort(n_id)

    def to_local(g):
        p = torch.searchsorted(srt, g)
        return perm[p]

    ei = data[FWD].edge_index[:, miss]
    loc = torch.stack([to_local(ei[0]), to_local(ei[1])])
    for et, eidx in ((FWD, loc), (REV, loc.flip(0))):
        bs, ds = batch[et], data[et]
        bs.edge_index = torch.cat([bs.edge_index, eidx], dim=1)
        for key in EDGE_KEYS:
            if key == "e_id" and "e_id" in bs:
                bs.e_id = torch.cat([bs.e_id, miss])
            elif key in ds and key in bs:
                bs[key] = torch.cat([bs[key], ds[key][miss]], dim=0)
    return int((~present).sum())


def prepare(batch, data, seed_pos_all):
    sp = seed_pos_all[batch[FWD].input_id.cpu()]
    sg = data[FWD].gid[sp]
    n_miss = add_missing_seeds(batch, data, sp, sg)
    add_ports(batch)
    mask = torch.isin(batch[FWD].gid, sg)
    return batch, mask, n_miss


# ---------------------------------------------------------------------------
# Model (MEGA-GNN backbone + multi-edge aggregation variants)
# ---------------------------------------------------------------------------
class MegaPnaAgg(nn.Module):
    """Original MEGA-PNA multi-edge aggregator: PNA aggregators/scalers + one Linear."""

    def __init__(self, n_hidden, deg):
        super().__init__()
        agg, sca = ["mean", "min", "max", "std"], ["identity", "amplification", "attenuation"]
        self.agg = DegreeScalerAggregation(agg, sca, deg)
        self.lin = nn.Linear(len(agg) * len(sca) * n_hidden, n_hidden)

    def forward(self, x, index, num_groups):
        return self.lin(self.agg(x, index, dim_size=num_groups))


class MultiEdgeAgg(nn.Module):
    def __init__(self, n_hidden, pair_deg, cfg, dropout_p):
        super().__init__()
        self.mega = cfg["mode"] == "mega_pna"
        if self.mega:
            self.agg = MegaPnaAgg(n_hidden, pair_deg)
        else:
            self.agg = PBCCAgg(n_hidden, pair_deg, dropout_p=dropout_p, mode=cfg["mode"], gate_pos=cfg["gate_pos"],
                               proj_bias=cfg["proj_bias"], desc_mask=cfg["desc_mask"], norm=cfg["norm"],
                               shuffle_ctx=cfg["shuffle_ctx"], temperature=cfg["temperature"], clip=cfg["clip"],
                               ftc_divide_np=cfg["ftc_divide_np"], s_z=None, amounts_are_log=True)

    def forward(self, edge_index, edge_attr, simp_edge_batch, times, amounts, ctx):
        E = edge_attr.size(0)
        _, inv = torch.unique(simp_edge_batch, return_inverse=True)
        P = int(inv.max().item()) + 1
        first = torch.full((P,), E, dtype=torch.long, device=inv.device).scatter_reduce(
            0, inv, torch.arange(E, device=inv.device), reduce="amin", include_self=False)
        new_edge_index = edge_index[:, first]
        if self.mega:
            out = self.agg(edge_attr, inv, P)
        else:
            out = self.agg(edge_attr, inv, times, amounts, num_groups=P, ctx=ctx)
        return new_edge_index, out, inv


class GnnHelper(nn.Module):
    def __init__(self, num_gnn_layers, n_hidden, node_deg, pair_deg, cfg, dropout_p):
        super().__init__()
        self.num_gnn_layers = num_gnn_layers
        self.edge_aggrs, self.convs, self.emlps, self.batch_norms = (nn.ModuleList() for _ in range(4))
        for _ in range(num_gnn_layers):
            self.convs.append(PNAConv(in_channels=n_hidden, out_channels=n_hidden,
                                      aggregators=["mean", "min", "max", "std"],
                                      scalers=["identity", "amplification", "attenuation"], deg=node_deg,
                                      edge_dim=n_hidden, towers=5, pre_layers=1, post_layers=1, divide_input=False))
            self.emlps.append(nn.Sequential(nn.Linear(4 * n_hidden, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_hidden)))
            self.edge_aggrs.append(MultiEdgeAgg(n_hidden, pair_deg, cfg, dropout_p))
            self.batch_norms.append(BatchNorm(n_hidden))

    def forward(self, x, edge_index, edge_attr, simp_edge_batch, times, amounts, ctx):
        src, dst = edge_index
        for i in range(self.num_gnn_layers):
            n_edge_index, n_edge_attr, inv = self.edge_aggrs[i](edge_index, edge_attr, simp_edge_batch, times, amounts, ctx)
            x = (x + F.relu(self.batch_norms[i](self.convs[i](x, n_edge_index, n_edge_attr)))) / 2
            edge_attr = edge_attr + self.emlps[i](torch.cat([x[src], x[dst], n_edge_attr[inv], edge_attr], dim=-1)) / 2
        return x, edge_attr


class MultiMPNN(nn.Module):
    def __init__(self, num_features, edge_dim, n_hidden, num_gnn_layers, node_deg, pair_deg, cfg,
                 final_dropout, dropout_p):
        super().__init__()
        self.n_hidden = n_hidden
        self.node_emb = nn.Linear(num_features, n_hidden)
        self.edge_emb = nn.Linear(edge_dim, n_hidden)
        self.edge_emb_rev = nn.Linear(edge_dim, n_hidden)
        gnn = GnnHelper(num_gnn_layers, n_hidden, node_deg, pair_deg, cfg, dropout_p)
        self.gnn = to_hetero(gnn, metadata=(["node"], [FWD, REV]), aggr="mean",
                             input_map={"x": "node", "edge_index": "edge", "edge_attr": "edge",
                                        "simp_edge_batch": "edge", "times": "edge", "amounts": "edge", "ctx": "edge"})
        self.mlp = nn.Sequential(Linear(n_hidden * 3, 50), nn.ReLU(), nn.Dropout(final_dropout),
                                 Linear(50, 25), nn.ReLU(), nn.Dropout(final_dropout), Linear(25, 2))

    def forward(self, data):
        x_dict = {"node": self.node_emb(data["node"].x)}
        ea = {FWD: self.edge_emb(data[FWD].edge_attr), REV: self.edge_emb_rev(data[REV].edge_attr)}
        get = lambda k: {FWD: data[FWD][k], REV: data[REV][k]}
        x_dict, ea = self.gnn(x_dict, data.edge_index_dict, ea, get("simp_edge_batch"), get("timestamps"),
                              get("log_amounts"), get("ctx"))
        x = x_dict["node"][data[FWD].edge_index.T].reshape(-1, 2 * self.n_hidden).relu()
        return self.mlp(torch.cat([x, ea[FWD]], dim=1))


# ---------------------------------------------------------------------------
# Loss and metrics
# ---------------------------------------------------------------------------
class DWBLoss(nn.Module):
    """Dynamically Weighted Balanced loss (Fernando & Tsokos, 2022), Eq. (17)."""

    def __init__(self, class_counts):
        super().__init__()
        c = torch.tensor(class_counts, dtype=torch.float32)
        self.register_buffer("w", torch.log(c.max() / (c + 1e-8)) + 1.0)

    def forward(self, logits, y):
        p = F.softmax(logits, dim=-1).gather(1, y.view(-1, 1)).squeeze(1)
        logp = F.log_softmax(logits, dim=-1).gather(1, y.view(-1, 1)).squeeze(1)
        return (-(self.w[y] ** (1.0 - p)) * logp - p * (1.0 - p)).mean()


def metrics(prob, y, thr=0.5):
    pred = prob > thr
    pr, rc, _ = skm.precision_recall_curve(y, prob)
    out = dict(thr=float(thr),
               f1=float(skm.f1_score(y, pred, zero_division=0)),
               precision=float(skm.precision_score(y, pred, zero_division=0)),
               recall=float(skm.recall_score(y, pred, zero_division=0)),
               pr_auc=float(skm.auc(rc, pr)),                       # as in the manuscript / MEGA code
               ap=float(skm.average_precision_score(y, prob)),
               n=int(len(y)), n_pos=int(y.sum()))
    for q in (0.8, 0.9):
        ok = pr >= q
        out[f"recall_at_p{int(q * 100)}"] = float(rc[ok].max()) if ok.any() else 0.0
    order = np.argsort(-prob, kind="stable")
    ys = y[order]
    for frac in (0.0005, 0.001, 0.002, 0.005):                      # fixed alert budgets
        k = max(1, int(round(frac * len(y))))
        tp = ys[:k].sum()
        out[f"prec_at_{frac}"] = float(tp / k)
        out[f"rec_at_{frac}"] = float(tp / max(1, y.sum()))
    return out


def best_threshold(prob, y):
    pr, rc, th = skm.precision_recall_curve(y, prob)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.argmax(f1))])


TQDM = dict(mininterval=10, ascii=True, dynamic_ncols=True)   # set in main from --tqdm_interval


@torch.no_grad()
def evaluate(model, loader, data, seed_pos, device, desc="eval"):
    model.eval()
    P, Y, G, miss = [], [], [], 0
    for batch in tqdm(loader, desc=desc, **TQDM):
        miss += int(batch.n_missing)
        batch = batch.to(device, non_blocking=True)
        mask = batch[FWD].seed_mask
        out = model(batch)[mask]
        P.append(F.softmax(out, dim=-1)[:, 1].float().cpu())
        Y.append(batch[FWD].y[mask].cpu())
        G.append(batch[FWD].gid[mask].cpu())
    model.train()
    prob, y, gid = torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(G).numpy()
    if len(np.unique(gid)) != len(seed_pos):
        print(f"WARNING: scored {len(np.unique(gid))} unique transactions, expected {len(seed_pos)}", flush=True)
    return prob, y, gid, miss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="formatted_transactions csv of ONE dataset")
    ap.add_argument("--dataset", required=True, help="name used in output files, e.g. Small_HI")
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--past_only", action="store_true", help="temporal neighbour sampling: only edges with t <= t_target")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--config_pt", default=None, help="your old config.pt: hyper-parameters are read from it")
    ap.add_argument("--n_hidden", type=int, default=None)
    ap.add_argument("--n_gnn_layers", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_neighs", type=int, nargs="+", default=None)
    ap.add_argument("--final_dropout", type=float, default=None)
    ap.add_argument("--w_ce1", type=float, default=None)
    ap.add_argument("--w_ce2", type=float, default=None)
    ap.add_argument("--dropout_p", type=float, default=0.4, help="dropout inside the multi-edge aggregator")
    ap.add_argument("--patience", type=int, default=0, help="early stopping on val F1 (0 = off)")
    ap.add_argument("--max_hours", type=float, default=72.0,
                    help="stop training after this many hours, then test the best ckpt (use 11 on Kaggle)")
    ap.add_argument("--prepare_only", action="store_true", help="only build the data caches, then exit")
    ap.add_argument("--norm_stats", choices=["split", "train"], default="split",
                    help="edge-feature normalisation: per graph as in Multi-GNN/MEGA (default) or train stats")
    ap.add_argument("--eval_every", type=int, default=1, help="run validation every k epochs (last epoch always)")
    ap.add_argument("--prefetch", type=int, default=4, help="batches prefetched per loader worker")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--tqdm_interval", type=float, default=10.0,
                    help="seconds between progress-bar refreshes (larger = less output in Kaggle logs)")
    args = ap.parse_args()
    TQDM["mininterval"] = args.tqdm_interval

    defaults = dict(n_hidden=65, n_gnn_layers=2, lr=6e-4, epochs=50, batch_size=4096, num_neighs=[100, 100],
                    final_dropout=0.1, w_ce1=1.0, w_ce2=6.0)
    # the authors' original script overrode these two after loading config.pt -> same here
    forced = dict(batch_size=4096, num_neighs=[100, 100])
    old = torch.load(args.config_pt, weights_only=False) if args.config_pt else None
    for k, v in defaults.items():
        if getattr(args, k) is None:
            if k in forced:
                setattr(args, k, forced[k])
            else:
                setattr(args, k, getattr(old, k, v) if old is not None else v)
    args.n_hidden = int(round(args.n_hidden))
    assert args.n_hidden % 5 == 0, "PNAConv(towers=5) needs n_hidden divisible by 5"
    return args


def main():
    args = get_args()
    cfg = EXPERIMENTS[args.exp]
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=3))
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device, rank = torch.device(f"cuda:{local_rank}"), dist.get_rank()
    else:
        device, rank, local_rank = torch.device("cuda" if torch.cuda.is_available() else "cpu"), 0, 0
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True     # faster Linear layers on Ampere/Hopper/Blackwell
    torch.backends.cudnn.allow_tf32 = True

    run = f"{args.dataset}__{args.exp}{'__past' if args.past_only else ''}__s{args.seed}"
    for sub in ("results", "preds", "ckpt"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    log(f"run={run} cfg={cfg} ports={'cpp' if ports_cpp else 'torch-fallback'}", rank)
    log(f"hparams: n_hidden={args.n_hidden} layers={args.n_gnn_layers} lr={args.lr} epochs={args.epochs} "
        f"bs={args.batch_size} neighs={args.num_neighs} final_dropout={args.final_dropout}", rank)

    # data (rank 0 builds the cache first)
    if ddp and rank != 0:
        dist.barrier()
    A = load_arrays(args.csv, args.cache_dir, args.dataset)
    ctx = load_ctx(A, cfg, args.cache_dir, args.dataset)
    if ddp and rank == 0:
        dist.barrier()
    if args.prepare_only:
        log(f"cache ready for {args.dataset} / {args.exp}", rank)
        return
    tr_data, val_data, te_data, seeds = build_graphs(A, ctx, args.norm_stats, cfg["raw_amount"])
    class_counts = torch.bincount(A["y"][A["tr"]], minlength=2).tolist()
    log(f"edges={A['t'].numel()} train/val/test={len(A['tr'])}/{len(A['va'])}/{len(A['te'])} "
        f"split_days={A['split_days']} train_class_counts={class_counts} s_z={A['s_z']:.4f}", rank)

    sampler = DistributedSampler(range(len(seeds["tr"])), shuffle=True, seed=args.seed) if ddp else None
    tr_loader = make_loader(tr_data, seeds["tr"], args, shuffle=True, sampler=sampler)
    va_loader = make_loader(val_data, seeds["va"], args)
    te_loader = make_loader(te_data, seeds["te"], args)

    # model dims from one prepared batch (as in MEGA code)
    probe = argparse.Namespace(**{**vars(args), "num_workers": 0})
    sb = next(iter(make_loader(tr_data, seeds["tr"], probe, shuffle=True)))
    s_edges = torch.unique(torch.cat([sb[FWD].edge_index, sb[REV].edge_index], dim=1), dim=1)
    node_deg = torch.bincount(degree(s_edges[1], num_nodes=sb["node"].num_nodes, dtype=torch.long), minlength=1)
    if cfg["pair_deg"] == "batch":                 # as in the old script
        u, inv = torch.unique(sb[FWD].simp_edge_batch, return_inverse=True)
        pair_deg = torch.bincount(degree(inv, num_nodes=u.numel(), dtype=torch.long), minlength=1)
    else:                                          # as stated in the paper
        pair_deg = pair_degree_histogram(A["src"][A["tr"]], A["dst"][A["tr"]])
    model = MultiMPNN(num_features=sb["node"].x.shape[1], edge_dim=sb[FWD].edge_attr.shape[1], n_hidden=args.n_hidden,
                      num_gnn_layers=args.n_gnn_layers, node_deg=node_deg, pair_deg=pair_deg, cfg=cfg,
                      final_dropout=args.final_dropout, dropout_p=args.dropout_p).to(device)
    model.eval()
    with torch.no_grad():
        model(sb.to(device))                       # materialise lazy modules
    model.train()
    cond = [m.conditioning_param_count() for m in model.modules() if isinstance(m, PBCCAgg)]
    cond_params = cond[0] if cond else 0           # per aggregator instance (paper: 19 for PBCC)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"params total={n_params} conditioning={cond_params}", rank)
    raw = model
    if ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if cfg["loss"] == "dwb":
        crit = DWBLoss(class_counts).to(device)
    else:
        crit = nn.CrossEntropyLoss(weight=torch.tensor([args.w_ce1, args.w_ce2], dtype=torch.float32, device=device))

    ckpt = os.path.join(args.out_dir, "ckpt", f"{run}.pt")
    best_f1, best_ep, t0, history = -1.0, -1, time.time(), []

    def bcast(flag):
        if not ddp:
            return flag
        t = torch.tensor([int(flag)], device=device)
        dist.broadcast(t, 0)
        return bool(t.item())

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        tot, cnt = 0.0, 0
        pbar = tqdm(tr_loader, desc=f"ep {epoch + 1}/{args.epochs} train", disable=(rank != 0), **TQDM)
        for it, batch in enumerate(pbar):
            batch = batch.to(device, non_blocking=True)
            mask = batch[FWD].seed_mask
            opt.zero_grad()
            out = model(batch)[mask]
            loss = crit(out, batch[FWD].y[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.detach() * out.size(0)        # no GPU->CPU sync every step
            cnt += out.size(0)
            if it % 50 == 0:
                pbar.set_postfix(loss=f"{float(tot) / max(cnt, 1):.4f}", best_val_f1=f"{max(best_f1, 0):.4f}")
        pbar.close()
        tot = float(tot)
        stop = False
        do_eval = (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs
        if rank == 0 and do_eval:
            vp, vy, _, vm = evaluate(raw, va_loader, val_data, seeds["va"], device, desc=f"ep {epoch + 1} val")
            vm_ = metrics(vp, vy)
            vf1 = vm_["f1"]
            vbest = metrics(vp, vy, thr=best_threshold(vp, vy))["f1"]
            history.append(dict(epoch=epoch, loss=tot / max(cnt, 1), val_f1=vf1, val_pr_auc=vm_["pr_auc"],
                                val_f1_bestthr=vbest, val_mean_p_pos=float(vp[vy == 1].mean())))
            if vf1 > best_f1:
                best_f1, best_ep = vf1, epoch
                torch.save(raw.state_dict(), ckpt)
            el = (time.time() - t0) / 3600
            eta = el / (epoch + 1) * (args.epochs - epoch - 1)
            log(f"ep {epoch + 1}/{args.epochs} loss {tot / max(cnt, 1):.4f} val_f1 {vf1:.4f} "
                f"val_pr_auc {vm_['pr_auc']:.4f} val_f1@best_thr {vbest:.4f} "
                f"mean_p(laundering) {float(vp[vy == 1].mean()):.3f} | best {best_f1:.4f}@ep{best_ep + 1} "
                f"| elapsed {el:.2f}h, ETA {eta:.2f}h (missing_val_seeds {vm})", rank)
            if args.patience and epoch - best_ep >= args.patience:
                stop = True
        if rank == 0 and not do_eval:
            log(f"ep {epoch + 1}/{args.epochs} loss {tot / max(cnt, 1):.4f} (no validation this epoch)", rank)
        if rank == 0:
            if (time.time() - t0) / 3600 > args.max_hours:
                log("time limit reached", rank)
                stop = True
                if not os.path.exists(ckpt):           # never validated yet: keep the current weights
                    torch.save(raw.state_dict(), ckpt)
                    best_ep = epoch
        if bcast(stop):
            break

    if ddp:
        dist.barrier()
    if rank == 0:
        raw.load_state_dict(torch.load(ckpt, map_location=device))
        log(f"loading best checkpoint (epoch {best_ep + 1}) for the final evaluation", rank)
        vp, vy, vg, _ = evaluate(raw, va_loader, val_data, seeds["va"], device, desc="final val")
        tp, ty, tg, tm = evaluate(raw, te_loader, te_data, seeds["te"], device, desc="final TEST")
        thr = best_threshold(vp, vy)
        res = dict(run=run, dataset=args.dataset, exp=args.exp, seed=args.seed, past_only=args.past_only, cfg=cfg,
                   hparams={k: getattr(args, k) for k in ("n_hidden", "n_gnn_layers", "lr", "epochs", "batch_size",
                                                          "num_neighs", "final_dropout", "dropout_p", "w_ce1", "w_ce2")},
                   best_epoch=best_ep, epochs_run=len(history), history=history, n_params=n_params,
                   cond_params=cond_params, missing_test_seeds=tm, hours=(time.time() - t0) / 3600,
                   val=metrics(vp, vy), test=metrics(tp, ty), test_tuned=metrics(tp, ty, thr=thr))
        with open(os.path.join(args.out_dir, "results", f"{run}.json"), "w") as f:
            json.dump(res, f, indent=1)
        np.savez_compressed(os.path.join(args.out_dir, "preds", f"{run}.npz"),
                            val_gid=vg, val_prob=vp.astype(np.float32), val_y=vy,
                            test_gid=tg, test_prob=tp.astype(np.float32), test_y=ty)
        t = res["test"]
        log(f"TEST f1={t['f1']:.4f} P={t['precision']:.4f} R={t['recall']:.4f} PR-AUC={t['pr_auc']:.4f} "
            f"| tuned thr={thr:.3f} f1={res['test_tuned']['f1']:.4f}", rank)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

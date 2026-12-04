"""
pbcc.py - Pair-Level Behavioral Context Conditioning, implemented exactly as
described in the manuscript (Eqs. 1-14), plus the control variants needed for
the revision.

Drop-in replacement for the old `class PBCC` (which actually implemented the
"FC" variant: concatenation of 6+2 features, no gate).

Modes (argument `mode`):
    'pbcc' : scalar gate gamma = sigmoid(w^T Norm(f_p) + b), x_e <- gamma * x_e   (Eqs. 9-10)
    'pna'  : unconditioned PNAAgg with the SAME projection/residual as PBCC  (Table 2 "PNAAgg")
    'cg'   : Conventional Gate, Eq. (18): gamma_e from [tau_e, z_e] via a 2-layer MLP
    'fc'   : Feature Concatenation: [x_e || f_p || tau_e || z_e] -> MLP (= old code)
    'film' : FiLM control: x_e <- (1 + Gamma(f)) * x_e + Beta(f), Gamma, Beta in R^d

Revision controls:
    gate_pos='post'  : scale the aggregated summary r_p instead of x_e (direct-summary scaling)
    proj_bias=False  : remove b_p in Eq. (13) (bias-removal control; Eq. 11 predicts PBCC ~ PNA)
    desc_mask        : 6 booleans -> leave-one-out / group ablations / n_p-only gate
    norm             : 'ln' (paper), 'bn' (per-descriptor standardisation), 'none'
    shuffle_ctx=True : permute descriptor rows across pairs (information-content control)
    s_z              : fixed scalar (global, from TRAINING transactions) instead of batch std
    ctx              : per-transaction CAUSAL descriptors precomputed with
                       `causal_pair_descriptors` (no future leakage, no batch dependence)

Descriptor order everywhere: [f_tc, f_std, f_vol, f_mv, f_sk, f_dur]  (Eq. 8)

Requires: torch >= 1.13, torch_geometric (DegreeScalerAggregation). No torch_scatter needed.
Run `python pbcc.py` for the self-tests (brute force + leakage test).
"""

import torch
import torch.nn as nn
from torch_geometric.nn.aggr import DegreeScalerAggregation

EPS = 1e-5
DESC_NAMES = ["f_tc", "f_std", "f_vol", "f_mv", "f_sk", "f_dur"]


# ---------------------------------------------------------------------------
# Scatter helpers (pure torch)
# ---------------------------------------------------------------------------
def _scatter_sum(src, index, n):
    out = src.new_zeros((n,) + tuple(src.shape[1:]))
    return out.index_add_(0, index, src)


def _scatter_min(src, index, n):
    out = torch.full((n,), float("inf"), dtype=src.dtype, device=src.device)
    return out.scatter_reduce(0, index, src, reduce="amin", include_self=False)


def _scatter_max(src, index, n):
    out = torch.full((n,), float("-inf"), dtype=src.dtype, device=src.device)
    return out.scatter_reduce(0, index, src, reduce="amax", include_self=False)


def _scatter_softmax(logits, index, n):
    m = _scatter_max(logits, index, n)
    e = torch.exp(logits - m[index])
    s = _scatter_sum(e, index, n)
    return e / s[index]


# ---------------------------------------------------------------------------
# (A) In-batch descriptors - exactly Eqs. (1)-(7) of the manuscript
#     (batch-dependent and uses the whole pair window -> kept only to
#      reproduce the original setting / the "full-window" variant)
# ---------------------------------------------------------------------------
def pair_descriptors_inbatch(t, z, index, num_groups, s_z=None, temperature=3.0,
                             clip=2.0, ftc_divide_np=True):
    """t: timestamps in SECONDS (raw, not normalised); z = log(1 + amount) >= 0.
    Returns f [P, 6] and tau [E]."""
    P = num_groups
    n = torch.bincount(index, minlength=P).to(z.dtype)
    n_safe = n.clamp_min(1.0)

    t_min = _scatter_min(t, index, P)
    t_max = _scatter_max(t, index, P)
    D = (t_max - t_min) + 1.0                                   # Eq. (1)
    tau = (t - t_min[index]) / D[index]

    if s_z is None:                                             # paper: batch std
        s_z = z.std(unbiased=False) + EPS
    alpha = _scatter_softmax(z / (temperature * s_z), index, P)
    f_tc = _scatter_sum(alpha * tau, index, P)                  # Eq. (2)
    if ftc_divide_np:
        f_tc = f_tc / (n + EPS)

    tau_bar = _scatter_sum(tau, index, P) / n_safe
    f_std = torch.sqrt(_scatter_sum((tau - tau_bar[index]) ** 2, index, P) / (n + EPS) + EPS)  # Eq. (3)

    f_vol = torch.log1p(n)                                      # Eq. (4)

    z_bar = _scatter_sum(z, index, P) / n_safe
    f_mv = torch.log1p((z_bar / torch.log1p(D)).clamp_min(-0.999))  # Eq. (5)

    c = z - z_bar[index]
    m2 = _scatter_sum(c ** 2, index, P) / n_safe
    m3 = _scatter_sum(c ** 3, index, P) / n_safe
    f_sk = (m3 / (m2.clamp_min(0).pow(1.5) + EPS)).clamp(-clip, clip)  # Eq. (6)

    f_dur = torch.log1p(D / (n + EPS))                          # Eq. (7)

    f = torch.stack([f_tc, f_std, f_vol, f_mv, f_sk, f_dur], dim=-1)  # Eq. (8)
    return f, tau


# ---------------------------------------------------------------------------
# (B) CAUSAL (prefix) descriptors - computed ONCE, offline, on the full
#     chronological stream. For transaction e of pair p they use only
#     {e' in E_p : (t_e', order) <= (t_e, order_e)}, i.e. the past of the pair
#     plus e itself. Deterministic -> no batch dependence.
#     Same formulas as Eqs. (1)-(7) with the window ending at t_e.
# ---------------------------------------------------------------------------
@torch.no_grad()
def causal_pair_descriptors(src, dst, t, z, s_z, temperature=3.0, clip=2.0,
                            ftc_divide_np=True, time_unit=86400.0):
    """src, dst: [E] account ids of the FULL graph; t: [E] seconds; z: [E] log1p(amount).
    s_z: std of z over TRAINING transactions (scalar). Returns [E, 6] float32 in the
    original edge order. Ties at equal timestamps are broken by edge index."""
    dev = t.device
    E = t.numel()
    t = t.double()
    z = z.double()
    N = int(torch.maximum(src.max(), dst.max()).item()) + 1
    key = src.long() * N + dst.long()

    # sort by (pair, time, edge index)
    o1 = torch.sort(t, stable=True).indices
    o2 = torch.sort(key[o1], stable=True).indices
    idx = o1[o2]
    ks, ts, zs = key[idx], t[idx], z[idx]

    start = torch.ones(E, dtype=torch.bool, device=dev)
    start[1:] = ks[1:] != ks[:-1]
    seg = torch.cumsum(start.long(), 0) - 1
    first = torch.nonzero(start).squeeze(1)
    n_seg = first.numel()
    n = (torch.arange(E, device=dev) - first[seg] + 1).double()

    def segcumsum(x):
        # segment-local inclusive cumsum, reset at each segment (keeps magnitudes
        # small -> no catastrophic cancellation for variance / skewness)
        tot = torch.zeros(n_seg, dtype=x.dtype, device=dev).index_add_(0, seg, x)
        x_adj = x.clone()
        x_adj[first[1:]] -= tot[:-1]
        cs = torch.cumsum(x_adj, 0)
        return cs - (cs[first] - x[first])[seg]

    dt_sec = ts - ts[first][seg]            # >= 0, time since first tx of the pair
    D = dt_sec + 1.0                        # window [t_min, t_e]
    dt = dt_sec / time_unit                 # in days for numerical range
    to_tau = time_unit / D                  # tau_j = dt_j * to_tau

    z0 = zs[first][seg]
    zc = zs - z0                            # moments are shift invariant
    T = temperature * float(s_z)
    w = torch.exp(zs / T - (zs / T).max())

    Sw, Swdt = segcumsum(w), segcumsum(w * dt)
    S1t, S2t = segcumsum(dt), segcumsum(dt * dt)
    S1z, S2z, S3z = segcumsum(zc), segcumsum(zc ** 2), segcumsum(zc ** 3)

    f_tc = (Swdt / Sw) * to_tau
    if ftc_divide_np:
        f_tc = f_tc / (n + EPS)

    mt = S1t / n
    var_tau = (S2t / n - mt * mt).clamp_min(0) * to_tau * to_tau
    f_std = torch.sqrt(var_tau * n / (n + EPS) + EPS)

    f_vol = torch.log1p(n)

    mu_c = S1z / n
    z_bar = z0 + mu_c
    f_mv = torch.log1p((z_bar / torch.log1p(D)).clamp_min(-0.999))

    m2 = (S2z / n - mu_c ** 2).clamp_min(0)
    m3 = S3z / n - 3 * mu_c * S2z / n + 2 * mu_c ** 3
    f_sk = (m3 / (m2.pow(1.5) + EPS)).clamp(-clip, clip)

    f_dur = torch.log1p(D / (n + EPS))

    vals = torch.stack([f_tc, f_std, f_vol, f_mv, f_sk, f_dur], dim=-1)
    out = torch.empty_like(vals)
    out[idx] = vals
    return out.float()


def compute_s_z(z_train):
    """Global temperature scale: std of log-amounts over TRAINING transactions."""
    return float(z_train.double().std(unbiased=False).item()) + EPS


def pair_degree_histogram(src, dst, edge_mask=None):
    """Histogram of pair multiplicities n_p over (training) pairs, for
    DegreeScalerAggregation -> delta = mean log(n_p + 1) over training pairs,
    as stated in the paper (instead of using the first sampled batch)."""
    if edge_mask is not None:
        src, dst = src[edge_mask], dst[edge_mask]
    N = int(torch.maximum(src.max(), dst.max()).item()) + 1
    _, inv = torch.unique(src.long() * N + dst.long(), return_inverse=True)
    n_p = torch.bincount(inv)
    return torch.bincount(n_p)


# ---------------------------------------------------------------------------
# (C) The multi-edge aggregation module
# ---------------------------------------------------------------------------
class PBCCAgg(nn.Module):
    def __init__(self, n_hidden, deg, dropout_p=0.4, mode="pbcc", gate_pos="pre",
                 proj_bias=True, desc_mask=None, norm="ln", shuffle_ctx=False,
                 temperature=3.0, clip=2.0, ftc_divide_np=True, s_z=None,
                 amounts_are_log=False, cg_hidden=16, cg_time_scale=86400.0 * 30):
        super().__init__()
        assert mode in ("pbcc", "pna", "cg", "fc", "film")
        assert gate_pos in ("pre", "post")
        self.n_hidden, self.mode, self.gate_pos = n_hidden, mode, gate_pos
        self.shuffle_ctx, self.amounts_are_log = shuffle_ctx, amounts_are_log
        self.temperature, self.clip, self.ftc_divide_np = temperature, clip, ftc_divide_np
        self.cg_time_scale = cg_time_scale
        self.s_z = s_z

        mask = torch.ones(6, dtype=torch.bool) if desc_mask is None else torch.as_tensor(desc_mask, dtype=torch.bool)
        self.register_buffer("desc_idx", torch.nonzero(mask).squeeze(1), persistent=False)
        k = int(mask.sum())
        if norm == "ln" and k == 1:
            norm = "bn"   # LayerNorm over one entry is constant -> fall back
        self.ctx_norm = {"ln": nn.LayerNorm(k), "bn": nn.BatchNorm1d(k), "none": nn.Identity()}[norm] if mode in ("pbcc", "fc", "film") else None

        if mode == "pbcc":
            self.gate = nn.Linear(k, 1)                                   # Eq. (9)
        elif mode == "cg":
            self.cg = nn.Sequential(nn.Linear(2, cg_hidden), nn.SiLU(), nn.Linear(cg_hidden, 1))  # Eq. (18)
        elif mode == "fc":
            self.fusion = nn.Sequential(nn.Linear(n_hidden + k + 2, n_hidden), nn.LayerNorm(n_hidden),
                                        nn.SiLU(), nn.Dropout(dropout_p))
        elif mode == "film":
            self.film = nn.Linear(k, 2 * n_hidden)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)                                # starts as identity

        aggregators = ["mean", "min", "max", "std"]
        scalers = ["identity", "amplification", "attenuation"]
        self.pna_core = DegreeScalerAggregation(aggregators=aggregators, scalers=scalers, deg=deg)  # Eq. (12)
        pna_out = len(aggregators) * len(scalers) * n_hidden
        self.pna_project = nn.Sequential(nn.Linear(pna_out, n_hidden, bias=proj_bias),             # Eq. (13)
                                         nn.LayerNorm(n_hidden), nn.SiLU(), nn.Dropout(dropout_p))
        self.post_transition = nn.Sequential(nn.Linear(n_hidden, n_hidden), nn.LayerNorm(n_hidden),  # Eq. (14)
                                             nn.SiLU(), nn.Dropout(dropout_p))
        self.reset_parameters()

    def reset_parameters(self):
        self.pna_core.reset_parameters()
        seqs = [self.pna_project, self.post_transition] + ([self.fusion] if self.mode == "fc" else [])
        for seq in seqs:
            nn.init.kaiming_normal_(seq[0].weight, nonlinearity="relu")
            if seq[0].bias is not None:
                nn.init.zeros_(seq[0].bias)
            seq[1].reset_parameters()

    def conditioning_param_count(self):
        mods = [m for m in (self.ctx_norm, getattr(self, "gate", None), getattr(self, "cg", None),
                            getattr(self, "fusion", None), getattr(self, "film", None)) if m is not None]
        return sum(p.numel() for m in mods for p in m.parameters())

    def forward(self, x, index, timestamps_, log_amounts, num_groups=None, ctx=None):
        E = x.size(0)
        if num_groups is None:
            num_groups = int(index.max().item()) + 1 if E > 0 else 0
        P = num_groups
        if E == 0:
            return x.new_zeros((P, self.n_hidden))

        per_edge = ctx is not None and ctx.dim() == 2 and ctx.size(1) > 0
        t = timestamps_.to(x.dtype)
        z = log_amounts.to(x.dtype)
        if not self.amounts_are_log:
            z = torch.log1p(z.clamp_min(0))

        f = tau = None
        if self.mode in ("pbcc", "fc", "film"):
            if per_edge:
                f = ctx.to(x.dtype)                                        # causal, [E, 6]
            else:
                f, tau = pair_descriptors_inbatch(t, z, index, P, s_z=self.s_z,
                                                  temperature=self.temperature, clip=self.clip,
                                                  ftc_divide_np=self.ftc_divide_np)  # [P, 6]
            f = f.index_select(1, self.desc_idx)
            if self.shuffle_ctx:
                f = f[torch.randperm(f.size(0), device=f.device)]
            h = self.ctx_norm(f)
            h_e = h if per_edge else h[index]
        elif self.mode == "cg" and not per_edge:
            _, tau = pair_descriptors_inbatch(t, z, index, P, s_z=self.s_z)

        if self.mode == "pna":
            r = self.pna_core(x, index, dim_size=P)
        elif self.mode == "pbcc":
            g = torch.sigmoid(self.gate(h))                                # Eq. (9)
            if self.gate_pos == "pre":
                g_e = g if per_edge else g[index]
                r = self.pna_core(x * g_e, index, dim_size=P)              # Eq. (10) + (12)
            else:
                if per_edge:
                    raise ValueError("gate_pos='post' needs one gate per pair (in-batch descriptors)")
                r = self.pna_core(x, index, dim_size=P) * g                # direct-summary scaling
        elif self.mode == "cg":
            # in-batch: tau is pair-relative (as in the paper); causal: global normalised time
            u_t = tau if tau is not None else t / self.cg_time_scale
            g_e = torch.sigmoid(self.cg(torch.stack([u_t, z], dim=-1)))   # Eq. (18)
            r = self.pna_core(x * g_e, index, dim_size=P)
        elif self.mode == "fc":
            tau_e = tau if tau is not None else torch.zeros_like(t)        # tau leaks in causal mode
            xf = self.fusion(torch.cat([x, h_e, tau_e.unsqueeze(-1), z.unsqueeze(-1)], dim=-1))
            r = self.pna_core(xf, index, dim_size=P)
        else:  # film
            gb = self.film(h_e)
            gamma, beta = gb[:, :self.n_hidden], gb[:, self.n_hidden:]
            r = self.pna_core((1 + gamma) * x + beta, index, dim_size=P)

        hp = self.pna_project(r)                                          # Eq. (13)
        return hp + self.post_transition(hp)                              # Eq. (14)


# ---------------------------------------------------------------------------
# Self-tests:  python pbcc.py
# ---------------------------------------------------------------------------
def _bruteforce_causal(src, dst, t, z, s_z, e, **kw):
    order = torch.arange(t.numel())
    same = (src == src[e]) & (dst == dst[e])
    past = same & ((t < t[e]) | ((t == t[e]) & (order <= e)))
    idx = torch.nonzero(past).squeeze(1)
    f, _ = pair_descriptors_inbatch(t[idx].double(), z[idx].double(),
                                    torch.zeros(idx.numel(), dtype=torch.long), 1, s_z=s_z, **kw)
    return f[0].float()


if __name__ == "__main__":
    torch.manual_seed(0)
    E = 3000
    src = torch.randint(0, 40, (E,))
    dst = torch.randint(0, 40, (E,))
    t = torch.randint(0, 18 * 86400, (E,)).double()
    z = torch.log1p(torch.exp(torch.randn(E) * 2 + 8)).double()
    s_z = compute_s_z(z)

    ctx = causal_pair_descriptors(src, dst, t, z, s_z)
    err = max((ctx[e] - _bruteforce_causal(src, dst, t, z, s_z, e)).abs().max().item()
              for e in torch.randint(0, E, (300,)).tolist())
    print(f"[1] causal vs brute force, max abs err = {err:.2e}")
    assert err < 1e-4

    cut = 9 * 86400
    t2, z2 = t.clone(), z.clone()
    fut = t2 > cut
    t2[fut] = t2[fut] + 12345.0
    z2[fut] = z2[fut] * 1.7
    ctx2 = causal_pair_descriptors(src, dst, t2, z2, s_z)
    leak = (ctx[~fut] - ctx2[~fut]).abs().max().item()
    print(f"[2] leakage test (change all tx after cut), max change on past tx = {leak:.2e}")
    assert leak < 1e-6

    _, index = torch.unique(src * 1000 + dst, return_inverse=True)
    deg = pair_degree_histogram(src, dst)
    x = torch.randn(E, 32)
    for mode in ("pbcc", "pna", "cg", "fc", "film"):
        m = PBCCAgg(32, deg, mode=mode, amounts_are_log=True)
        out = m(x, index, t.float(), z.float())
        print(f"[3] mode={mode:5s} out={tuple(out.shape)} cond_params={m.conditioning_param_count()}")
    out = PBCCAgg(32, deg, mode="pbcc", amounts_are_log=True)(x, index, t.float(), z.float(), ctx=ctx)
    print(f"[3] causal per-edge pbcc out={tuple(out.shape)}")
    print("OK")

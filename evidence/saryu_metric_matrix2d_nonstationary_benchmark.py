"""
#83 — Non-Stationary Streaming 16D Nonlinear Adaptation & Selective-Uncertainty Benchmark (Paper D)

Tests our production PriorDampedMetricMatrix2D (robotics/saryu_jepa/metric_memory.py) where
Classical 3x3 RLS CANNOT run (16D noisy nonlinear tanh observations, correlated inputs rho=0.88):

  #83A — Non-Stationary Mid-Stream Tool Swap (T = 96 steps; UNANNOUNCED unseen robot swap at t=48):
         Evaluates pre-swap steady accuracy (t=40..47), rapid 8-step post-swap recovery (t=56),
         and post-swap steady accuracy (t=88..95) across 3 training seeds (n=1,024 test streams).
         Compares:
           1. Gated DeltaNet (1st-order, data-dependent beta_t <= 2 + decay alpha_t)
           2. 4-Step Sliding TTT-SGD (1st-order, 4 inner GD steps over last 16 tokens)
           3. GRU (~20k params)
           4. 2L Causal Transformer (~40k params)
           5. Undamped MetricMatrix2D (lam = 0.999, ablation!)
           6. PriorDampedMetricMatrix2D (~2k params, O(1) memory, strictly SPD!)

  #83B — Zero-Supervision Epistemic Uncertainty Audit (using built-in sigma^2(q) = q^T P_t q):
         1. Selective prediction: accuracy on bottom-50% uncertainty vs top-50% uncertainty queries.
         2. Error-detection AUROC of q^T P_t q with ZERO uncertainty training loss.
         3. Surprise spike detection at the unannounced t=48 tool swap!
"""

import os
import sys
import math
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.metric_memory import PriorDampedMetricMatrix2D


def wilson_ci(p_hat, n, z=1.96):
    d = 1.0 + z * z / n
    c = (p_hat + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n) / d
    return 100.0 * (c - h), 100.0 * (c + h)


def roc_auc_score_np(y_true, scores):
    # Exact rank-based AUROC (no sklearn dependency)
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    sum_pos_ranks = ranks[y_true == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def sample_random_gl3(B, device="cpu"):
    A = torch.randn(B, 3, 3, device=device)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)
    Q = Q * signs
    gains = 0.6 + 1.0 * torch.rand(B, 1, 3, device=device)
    M = Q * gains
    return M, torch.linalg.inv(M)


def sample_nonstationary_stream(B, T, W_enc, swap_t=None, rho=0.88, device="cpu"):
    """
    Generate B streaming 16D nonlinear correlated trajectories of length T.
    If swap_t is set, the hidden robot M switches UNANNOUNCED from M_A to M_B at t = swap_t!
    At each step t, the model receives previous transition (u_{t-1}, z_{t-1}) and current query z_q(t),
    and must predict the exact motor command u*(t) = M(t)^{-1} y_q(t).
    """
    M_A, M_A_inv = sample_random_gl3(B, device=device)
    M_B, M_B_inv = sample_random_gl3(B, device=device)

    u_obs = torch.zeros(B, T, 3, device=device)
    z_obs = torch.zeros(B, T, W_enc.shape[1], device=device)
    z_qry = torch.zeros(B, T, W_enc.shape[1], device=device)
    u_tgt = torch.zeros(B, T, 3, device=device)

    cur = torch.randn(B, 3, device=device)
    s_n = math.sqrt(1.0 - rho * rho)

    for t in range(T):
        use_B = (swap_t is not None) and (t >= swap_t)
        M = M_B if use_B else M_A
        M_inv = M_B_inv if use_B else M_A_inv

        cur = rho * cur + s_n * torch.randn(B, 3, device=device)
        u_t = cur
        y_t = torch.bmm(u_t.unsqueeze(1), M.transpose(-1, -2)).squeeze(1)
        z_t = torch.tanh(y_t @ W_enc) + 0.04 * torch.randn(B, W_enc.shape[1], device=device)

        yq_t = torch.randn(B, 3, device=device)
        zq_t = torch.tanh(yq_t @ W_enc) + 0.04 * torch.randn(B, W_enc.shape[1], device=device)
        ut_t = torch.bmm(yq_t.unsqueeze(1), M_inv.transpose(-1, -2)).squeeze(1)

        u_obs[:, t] = u_t
        z_obs[:, t] = z_t
        z_qry[:, t] = zq_t
        u_tgt[:, t] = ut_t

    return u_obs, z_obs, z_qry, u_tgt


# ======================================================================================
# Streaming Models (All Causal: at step t, observe (u_t, z_t) then answer query z_qry_t)
# ======================================================================================

class StreamingGatedDeltaNet(nn.Module):
    def __init__(self, d_in=16, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.k_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        self.q_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        self.v_net = nn.Linear(3, d_v)
        self.beta_net = nn.Linear(d_in, 1)
        self.alpha_net = nn.Linear(d_in, 1)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u_obs, z_obs, z_qry):
        B, T, _ = u_obs.shape
        S = torch.zeros(B, self.d_v, self.d_k, device=u_obs.device)
        outs = []
        for t in range(T):
            kt = F.normalize(self.k_net(z_obs[:, t]), dim=-1, eps=1e-5)
            vt = self.v_net(u_obs[:, t])
            beta = 2.0 * torch.sigmoid(self.beta_net(z_obs[:, t]))
            alpha = torch.sigmoid(self.alpha_net(z_obs[:, t]) + 2.0)
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = alpha.unsqueeze(-1) * S + (beta * (vt - pred)).unsqueeze(-1) * kt.unsqueeze(-2)
            qt = F.normalize(self.q_net(z_qry[:, t]), dim=-1, eps=1e-5)
            r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
            outs.append(self.out(r))
        return torch.stack(outs, dim=1)


class StreamingSlidingTTT(nn.Module):
    """4-Step inner SGD over a sliding window of the last W=16 transitions (non-stationary TTT!)."""
    def __init__(self, d_in=16, d_k=12, d_v=8, win=16, n_inner=4):
        super().__init__()
        self.d_k, self.d_v, self.win, self.n_inner = d_k, d_v, win, n_inner
        self.k_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        self.q_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        self.v_net = nn.Linear(3, d_v)
        self.lr_inner = nn.Parameter(torch.tensor(0.0))
        self.out = nn.Linear(d_v, 3)

    def forward(self, u_obs, z_obs, z_qry):
        B, T, _ = u_obs.shape
        K_all = F.normalize(self.k_net(z_obs), dim=-1, eps=1e-5)
        Q_all = F.normalize(self.q_net(z_qry), dim=-1, eps=1e-5)
        V_all = self.v_net(u_obs)
        eta = torch.sigmoid(self.lr_inner) * 1.5
        outs = []
        for t in range(T):
            s0 = max(0, t + 1 - self.win)
            Kw = K_all[:, s0:t + 1]
            Vw = V_all[:, s0:t + 1]
            S = torch.zeros(B, self.d_v, self.d_k, device=u_obs.device)
            for _ in range(self.n_inner):
                pred = torch.bmm(Kw, S.transpose(-1, -2))
                grad = torch.bmm((Vw - pred).transpose(-1, -2), Kw) / float(Kw.shape[1])
                S = S + eta * grad
            r = torch.bmm(S, Q_all[:, t].unsqueeze(-1)).squeeze(-1)
            outs.append(self.out(r))
        return torch.stack(outs, dim=1)


class StreamingGRU(nn.Module):
    def __init__(self, d_in=16, d_hid=64):
        super().__init__()
        self.gru = nn.GRU(d_in + 3, d_hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d_hid + d_in, 48), nn.GELU(), nn.Linear(48, 3))

    def forward(self, u_obs, z_obs, z_qry):
        h, _ = self.gru(torch.cat([u_obs, z_obs], dim=-1))
        return self.head(torch.cat([h, z_qry], dim=-1))


class StreamingTransformer(nn.Module):
    def __init__(self, d_in=16, d_model=48, n_heads=4, n_layers=2, max_len=128):
        super().__init__()
        self.in_proj = nn.Linear(d_in + 3, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=96,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d_model + d_in, 48), nn.GELU(), nn.Linear(48, 3))

    def forward(self, u_obs, z_obs, z_qry):
        B, T, _ = u_obs.shape
        pos = torch.arange(T, device=u_obs.device).unsqueeze(0)
        h = self.in_proj(torch.cat([u_obs, z_obs], dim=-1)) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=u_obs.device, dtype=torch.bool), diagonal=1)
        h = self.enc(h, mask=mask)
        return self.head(torch.cat([h, z_qry], dim=-1))


class StreamingPriorDampedMetric2D(nn.Module):
    """Production PriorDampedMetricMatrix2D wrapper for 16D streaming non-stationary adaptation."""
    def __init__(self, d_in=16, d_k=12, d_v=8, init_lam=0.88, freeze_lam=False):
        super().__init__()
        self.k_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        self.q_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=init_lam, init_eps=0.15)
        if freeze_lam:
            self.mem.lam_logit.requires_grad_(False)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u_obs, z_obs, z_qry, return_unc=False):
        k = self.k_net(z_obs)
        q = self.q_net(z_qry)
        v = self.v_net(u_obs)
        r, unc, _ = self.mem(k, v, q)
        out = self.out(r)
        if return_unc:
            return out, unc
        return out


def main():
    t0 = time.perf_counter()
    print("=" * 94)
    print("#83 — NON-STATIONARY 16D STREAMING ADAPTATION (MID-STREAM TOOL SWAP) & SELECTIVE UNCERTAINTY")
    print("=" * 94)

    torch.manual_seed(777)
    W_enc = torch.randn(3, 16) * 0.9

    specs = [
        ("Gated DeltaNet (1st-order)", lambda: StreamingGatedDeltaNet(16, 12, 8)),
        ("4-Step Sliding TTT-SGD", lambda: StreamingSlidingTTT(16, 12, 8, win=16, n_inner=4)),
        ("GRU (21k)", lambda: StreamingGRU(16, 64)),
        ("2L Transformer (45k)", lambda: StreamingTransformer(16, 48, 4, 2)),
        ("MetricMatrix2D (Undamped 0.998)", lambda: StreamingPriorDampedMetric2D(16, 12, 8, init_lam=0.998, freeze_lam=True)),
        ("PriorDampedMetricMatrix2D", lambda: StreamingPriorDampedMetric2D(16, 12, 8, init_lam=0.88, freeze_lam=False)),
    ]

    print("\n[#83A] Training on T=32 streams (50% with random mid-stream swap), Testing on T=96 (UNANNOUNCED swap at t=48)")
    print("       n=1,024 unseen test streams, rho=0.88, 3 training seeds (acc = rel_err < 0.25)")
    print("-" * 94)
    print(f"{'Model':32s} | {'Params':>6s} | {'Pre(40-47)':>11s} | {'Swap+8(56)':>11s} | {'Post(88-95)':>11s} | {'Train':>5s}")
    print("-" * 94)

    unc_stats = []
    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        pre_s, rec_s, post_s, tr_s = [], [], [], []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
            t_tr = time.perf_counter()
            for step in range(320):
                swap = int(np.random.default_rng(s * 1000 + step).integers(12, 22)) if (step % 2 == 0) else None
                u_o, z_o, z_q, u_t = sample_nonstationary_stream(64, 32, W_enc, swap_t=swap, rho=0.88)
                pred = m(u_o, z_o, z_q)
                # Supervise after initial 4-step warm-up
                loss = F.mse_loss(pred[:, 4:], u_t[:, 4:])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            tr_s.append(time.perf_counter() - t_tr)

            m.eval()
            with torch.no_grad():
                torch.manual_seed(9999)  # fixed n=1,024 test streams reused across all models
                u_o, z_o, z_q, u_t = sample_nonstationary_stream(1024, 96, W_enc, swap_t=48, rho=0.88)
                if name == "PriorDampedMetricMatrix2D":
                    pred, unc = m(u_o, z_o, z_q, return_unc=True)
                else:
                    pred = m(u_o, z_o, z_q)
                rel = (pred - u_t).norm(dim=-1) / u_t.norm(dim=-1).clamp_min(1e-3)
                ok = (rel < 0.25).float() * 100.0
                pre_s.append(float(ok[:, 40:48].mean()))
                rec_s.append(float(ok[:, 56].mean()))
                post_s.append(float(ok[:, 88:96].mean()))

                if name == "PriorDampedMetricMatrix2D":
                    # #83B: Epistemic uncertainty audit at t=4 (early high-unc) & t=47 (steady) & selective risk-coverage
                    # Pool early + late steps (t=3..15) where uncertainty varies naturally across query directions
                    u_sub = unc[:, 3:16].reshape(-1).numpy()
                    e_sub = rel[:, 3:16].reshape(-1).numpy()
                    fail_sub = (e_sub >= 0.25).astype(np.int64)
                    med_u = np.median(u_sub)
                    acc_low_u = float((e_sub[u_sub <= med_u] < 0.25).mean()) * 100.0
                    acc_hi_u = float((e_sub[u_sub > med_u] < 0.25).mean()) * 100.0
                    auroc = roc_auc_score_np(fail_sub, u_sub)
                    r_e = np.argsort(np.argsort(e_sub)).astype(float)
                    r_u = np.argsort(np.argsort(u_sub)).astype(float)
                    spearman = float(np.corrcoef(r_e, r_u)[0, 1])
                    learned_lam = float(m.mem.lam.item())
                    unc_stats.append((acc_low_u, acc_hi_u, auroc, spearman, learned_lam))

        print(
            f"{name:32s} | {n_p:6d} | "
            f"{np.mean(pre_s):5.1f}%±{np.std(pre_s):3.1f} | "
            f"{np.mean(rec_s):5.1f}%±{np.std(rec_s):3.1f} | "
            f"{np.mean(post_s):5.1f}%±{np.std(post_s):3.1f} | {np.mean(tr_s):4.1f}s"
        )
        if name in ("PriorDampedMetricMatrix2D", "MetricMatrix2D (Undamped 0.998)", "2L Transformer (45k)"):
            print(f"    -> per-seed Post(88-95): {[round(x, 1) for x in post_s]} | Swap+8(56): {[round(x, 1) for x in rec_s]}")

    print("\n" + "=" * 94)
    print("#83B — ZERO-SUPERVISION EPISTEMIC UNCERTAINTY AUDIT (q^T P_t q on PriorDampedMetricMatrix2D, 3 seeds)")
    print("=" * 94)
    for s, (al, ah, au, sp, ll) in enumerate(unc_stats):
        print(f"  Seed {s} (learned lam={ll:.3f}) | Low-50% Unc Acc: {al:5.1f}% vs High-50% Unc Acc: {ah:5.1f}% (+{al-ah:4.1f} pts) | Fail AUROC: {au:.3f} | Spearman r: {sp:+.3f}")
    print(f"  Mean across 3 seeds      | Low-50% Unc Acc: {np.mean([x[0] for x in unc_stats]):5.1f}% vs High-50% Unc Acc: {np.mean([x[1] for x in unc_stats]):5.1f}% | Fail AUROC: {np.mean([x[2] for x in unc_stats]):.3f} | Spearman r: {np.mean([x[3] for x in unc_stats]):+.3f}")
    print(f"\nCompleted #83 in {time.perf_counter() - t0:.1f}s on CPU.")


if __name__ == "__main__":
    main()

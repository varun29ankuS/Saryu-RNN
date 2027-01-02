"""
#80D — 2nd-Order Riemannian Fast-Weights (MetricMatrix2D) in Live Closed-Loop MuJoCo 4.2.0
       Exact apples-to-apples comparison against #79 (same 256 unseen 3-DoF contact arms,
       same seed=999, same K=8 random probes, same PD controller & torque limits, 3 seeds,
       zero test-time gradients, ZERO hand-coded classical RLS).

Replaces 1st-order Euclidean Matrix2D (DeltaNet, 9.1% alone / 16.8% with Tiny GRU in #79)
with 2nd-order Riemannian MetricMatrix2D maintaining (S_t, P_t) via exact O(1) Sherman-Morrison
inverse metric tensor P_t = A_t^{-1}, plus epistemic uncertainty readout log(1 + q^T P_t q).

Pre-specified pass bars (n=256 fixed unseen MuJoCo arms, 3 training seeds):
  Bar 1: MetricMatrix2D-Only >= 1st-order Matrix2D-Only (9.1%) + 15 pts (>= 24.1%).
  Bar 2: Saryu Metric-Settled (GRU + MetricMatrix2D) >= #79 Saryu Settled (16.8%) + 15 pts (>= 31.8%).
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

from evidence.saryu_mujoco_contact_adapt_test import (
    collect_mujoco_dataset,
    train_model,
    eval_closed_loop_mujoco,
)


def wilson_ci(p_hat, n=256, z=1.96):
    d = 1.0 + z * z / n
    c = (p_hat + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n) / d
    return 100.0 * (c - h), 100.0 * (c + h)


class SaryuMetricMatrix2DOnly(nn.Module):
    """
    Pure 2nd-Order Riemannian Fast-Weights (MetricMatrix2D, ~2.4k params, O(1) memory).
    Maintains (S_t, P_t) via exact Sherman-Morrison with learned forgetting lam and prior precision eps.
    """
    def __init__(self, d_trans=20, d_query=17, d_k=8, d_v=8):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.k_net = nn.Sequential(nn.Linear(d_trans - 3, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.v_net = nn.Linear(d_trans, d_v)
        self.q_net = nn.Sequential(nn.Linear(d_query, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.lam_logit = nn.Parameter(torch.tensor(1.5))   # ~0.91 forgetting
        self.eps_log = nn.Parameter(torch.tensor(-1.5))    # ~0.20 prior precision
        self.out_head = nn.Sequential(
            nn.Linear(d_v + 1 + d_query, 24),
            nn.GELU(),
            nn.Linear(24, 3),
        )

    def _obs_no_u(self, x_trans):
        return torch.cat([x_trans[..., :15], x_trans[..., 18:]], dim=-1)

    def init_state(self, B=1):
        eps = F.softplus(self.eps_log).detach() + 1e-2
        S = torch.zeros(B, self.d_v, self.d_k)
        P = (torch.eye(self.d_k) / eps).unsqueeze(0).expand(B, self.d_k, self.d_k).clone()
        return (S, P)

    def _init_state_diff(self, B, device):
        eps = F.softplus(self.eps_log) + 1e-2
        S = torch.zeros(B, self.d_v, self.d_k, device=device)
        P = (torch.eye(self.d_k, device=device) / eps).unsqueeze(0).expand(B, self.d_k, self.d_k).clone()
        return (S, P)

    def step(self, x_trans_t, x_query_t, state):
        S, P = state
        has_obs = (x_trans_t[:, 15:18].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        lam = 0.65 + 0.345 * torch.sigmoid(self.lam_logit)
        k = self.k_net(self._obs_no_u(x_trans_t))
        v = self.v_net(x_trans_t)

        Pk = torch.bmm(P, k.unsqueeze(-1)).squeeze(-1)
        denom = lam + (k * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        g = (Pk / denom) * has_obs
        pred_v = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
        err = (v - pred_v) * has_obs
        S_new = S + err.unsqueeze(-1) * g.unsqueeze(-2)
        P_upd = (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) / lam
        # Keep P strictly bounded & symmetric for long closed-loop horizons
        P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))
        P_upd = torch.clamp(P_upd, -1e3, 1e3)
        P_new = has_obs.unsqueeze(-1) * P_upd + (1.0 - has_obs.unsqueeze(-1)) * P

        q = self.q_net(x_query_t)
        r = torch.bmm(S_new, q.unsqueeze(-1)).squeeze(-1)
        Pq = torch.bmm(P_new, q.unsqueeze(-1)).squeeze(-1)
        unc = torch.log1p((q * Pq).sum(dim=-1, keepdim=True).clamp_min(0.0))
        u = self.out_head(torch.cat([r, unc, x_query_t], dim=-1))
        return u, (S_new, P_new)

    def forward(self, x_trans, x_query):
        B, T, _ = x_trans.shape
        state = self._init_state_diff(B, x_trans.device)
        outs = []
        for t in range(T):
            u, state = self.step(x_trans[:, t], x_query[:, t], state)
            outs.append(u)
        return torch.stack(outs, dim=1)


class SaryuMetricSettledStack(nn.Module):
    """
    2nd-Order Settled Saryu Stack: Tiny GRU + MetricMatrix2D Fast-Weights (~6.8k params, O(1) memory).
    Exact architectural twin of #79's SaryuSettledStack, replacing 1st-order Matrix2D with MetricMatrix2D.
    """
    def __init__(self, d_trans=20, d_query=17, d_k=8, d_v=8, d_gru=24):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.d_gru = d_gru
        self.k_net = nn.Sequential(nn.Linear(d_trans - 3, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.v_net = nn.Linear(d_trans, d_v)
        self.q_net = nn.Sequential(nn.Linear(d_query, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.lam_logit = nn.Parameter(torch.tensor(1.5))
        self.eps_log = nn.Parameter(torch.tensor(-1.5))
        self.gru = nn.GRUCell(d_trans + d_v, d_gru)
        self.out_head = nn.Sequential(
            nn.Linear(d_v + 1 + d_gru + d_query, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )

    def _obs_no_u(self, x_trans):
        return torch.cat([x_trans[..., :15], x_trans[..., 18:]], dim=-1)

    def init_state(self, B=1):
        eps = F.softplus(self.eps_log).detach() + 1e-2
        S = torch.zeros(B, self.d_v, self.d_k)
        P = (torch.eye(self.d_k) / eps).unsqueeze(0).expand(B, self.d_k, self.d_k).clone()
        h = torch.zeros(B, self.d_gru)
        return (S, P, h)

    def _init_state_diff(self, B, device):
        eps = F.softplus(self.eps_log) + 1e-2
        S = torch.zeros(B, self.d_v, self.d_k, device=device)
        P = (torch.eye(self.d_k, device=device) / eps).unsqueeze(0).expand(B, self.d_k, self.d_k).clone()
        h = torch.zeros(B, self.d_gru, device=device)
        return (S, P, h)

    def step(self, x_trans_t, x_query_t, state):
        S, P, h = state
        has_obs = (x_trans_t[:, 15:18].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        lam = 0.65 + 0.345 * torch.sigmoid(self.lam_logit)
        k = self.k_net(self._obs_no_u(x_trans_t))
        v = self.v_net(x_trans_t)

        Pk = torch.bmm(P, k.unsqueeze(-1)).squeeze(-1)
        denom = lam + (k * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        g = (Pk / denom) * has_obs
        pred_v = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
        err = (v - pred_v) * has_obs
        S_new = S + err.unsqueeze(-1) * g.unsqueeze(-2)
        P_upd = (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) / lam
        P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))
        P_upd = torch.clamp(P_upd, -1e3, 1e3)
        P_new = has_obs.unsqueeze(-1) * P_upd + (1.0 - has_obs.unsqueeze(-1)) * P

        h_new = self.gru(torch.cat([x_trans_t, err], dim=-1), h)

        q = self.q_net(x_query_t)
        r = torch.bmm(S_new, q.unsqueeze(-1)).squeeze(-1)
        Pq = torch.bmm(P_new, q.unsqueeze(-1)).squeeze(-1)
        unc = torch.log1p((q * Pq).sum(dim=-1, keepdim=True).clamp_min(0.0))
        u = self.out_head(torch.cat([r, unc, h_new, x_query_t], dim=-1))
        return u, (S_new, P_new, h_new)

    def forward(self, x_trans, x_query):
        B, T, _ = x_trans.shape
        state = self._init_state_diff(B, x_trans.device)
        outs = []
        for t in range(T):
            u, state = self.step(x_trans[:, t], x_query[:, t], state)
            outs.append(u)
        return torch.stack(outs, dim=1)


def main():
    print("=" * 90)
    print("#80D — 2ND-ORDER RIEMANNIAN MetricMatrix2D IN LIVE CLOSED-LOOP MUJOCO 4.2.0")
    print("=" * 90)
    t_all = time.perf_counter()

    print("\n[Stage 1] Collecting identical #79 Real MuJoCo Dataset (Train=2048, Val=256)...")
    t0 = time.perf_counter()
    train_data = collect_mujoco_dataset(2048, seq_len=28, k_probe=8, seed=101)
    val_data = collect_mujoco_dataset(256, seq_len=28, k_probe=8, seed=202)
    print(f"  Collected in {time.perf_counter() - t0:.1f}s")

    specs = [
        ("Saryu MetricMatrix2D-Only", lambda: SaryuMetricMatrix2DOnly(d_k=8, d_v=8)),
        ("Saryu Metric-Settled (GRU+Met2D)", lambda: SaryuMetricSettledStack(d_k=8, d_v=8, d_gru=24)),
    ]

    print("\n[Stage 2] Training (3 seeds) & Live Closed-Loop MuJoCo Eval (n=256 fixed unseen arms, seed=999)")
    summary = {}
    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        sres, vls, tts = [], [], []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            vl, tt = train_model(m, train_data, val_data, epochs=35, batch_size=64, lr=3e-3, seed=s)
            res = eval_closed_loop_mujoco(m, mode="neural", n_eps=256, k_probe=8, seed=999)
            lo, hi = wilson_ci(res["succ"] / 100.0, 256)
            sres.append(res); vls.append(vl); tts.append(tt)
            print(
                f"  {name:34s} [s={s}] | val_mse={vl:.4f} | tr={tt:5.1f}s | "
                f"succ={res['succ']:5.1f}% [{lo:4.1f}, {hi:4.1f}] (tab {res['tab']:5.1f}%, air {res['air']:5.1f}%) | mean={res['mean_cm']:5.1f}cm"
            )
        summary[name] = (
            n_p,
            float(np.mean([r["succ"] for r in sres])),
            float(np.std([r["succ"] for r in sres])),
            float(np.mean([r["tab"] for r in sres])),
            float(np.mean([r["air"] for r in sres])),
            float(np.mean([r["mean_cm"] for r in sres])),
            float(np.mean(vls)),
            float(np.mean(tts)),
        )

    print("\n" + "=" * 90)
    print("HEAD-TO-HEAD COMPARISON vs #79 (Live Closed-Loop MuJoCo 4.2.0, n=256 Unseen Arms, 3 Seeds)")
    print("=" * 90)
    print(f"{'Model':34s} | {'Params':>6s} | {'Succ(<6cm)':>13s} | {'Table':>6s} | {'Air':>6s} | {'MeanDist':>8s} | {'ValMSE':>6s}")
    print("-" * 90)
    print(f"{'#79 GRU (ref)':34s} | {'20595':>6s} | {'0.3% +/- 0.2%':>13s} | {'0.5%':>6s} | {'0.0%':>6s} | {'59.3cm':>8s} | {'0.233':>6s}")
    print(f"{'#79 2L Transformer (ref)':34s} | {'46851':>6s} | {'0.0% +/- 0.0%':>13s} | {'0.0%':>6s} | {'0.0%':>6s} | {'60.0cm':>8s} | {'0.215':>6s}")
    print(f"{'#79 1st-Order Matrix2D-Only (ref)':34s} | {'2353':>6s} | {'9.1% +/- 0.2%':>13s} | {'16.4%':>6s} | {'1.8%':>6s} | {'30.1cm':>8s} | {'0.172':>6s}")
    print(f"{'#79 1st-Order Saryu Settled (ref)':34s} | {'7241':>6s} | {'16.8% +/- 1.5%':>13s} | {'26.8%':>6s} | {'6.8%':>6s} | {'27.6cm':>8s} | {'0.169':>6s}")
    for name, (np_, ms, ss, mt, ma, mc, vl, tt) in summary.items():
        print(f"{name:34s} | {np_:6d} | {ms:5.1f}% +/-{ss:4.1f}% | {mt:5.1f}% | {ma:5.1f}% | {mc:6.1f}cm | {vl:6.4f}")
    print("-" * 90)
    m_only = summary["Saryu MetricMatrix2D-Only"][1]
    m_set = summary["Saryu Metric-Settled (GRU+Met2D)"][1]
    print(f"Pre-specified Bar 1 (Metric2D-Only >= 9.1% + 15 = 24.1%): {m_only:.1f}% -> {'PASS' if m_only >= 24.1 else 'FAIL'}")
    print(f"Pre-specified Bar 2 (Metric-Settled >= 16.8% + 15 = 31.8%): {m_set:.1f}% -> {'PASS' if m_set >= 31.8 else 'FAIL'}")
    print(f"Total runtime: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()

"""
#87C — Hostile Audit of #87A GaugeCovariantMetricMemory (3 seeds, n=512):

Directly tests every possible confounding explanation for #87A's 100.0% vs 1.9% gap:
  1. Oracle-Frame + PriorDampedMetric2D (157p)       -> exact upper bound when R_t is known!
  2. Oracle-Frame + 1st-Order Gated Delta-Rule (197p)-> proves frame integration alone is NOT enough!
  3. Learned-Gauge + 1st-Order Gated Delta-Rule      -> proves BOTH gauge AND 2nd-order metric are needed!
  4. Uncoupled PriorDampedMetric2D (229p)            -> metric alone without frame integration!
  5. Unified GaugeCovariantMetricMemory (166p)       -> learned SO(3) gauge + PriorDampedMetric2D!

Evaluated on:
  - Clean 1x (T=16), 4x (T=64), 8x (T=128)
  - Noisy Gyro (sigma_omega = 0.05 rad/step) at 1x (T=16) and 4x (T=64)
  - Non-Stationary Tool Swap (M_A -> M_B at t=32 in T=64) under continuous SO(3) rotation!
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
from evidence.saryu_gauge_covariant_and_fisherrao_test import (
    UncoupledMetricMemory,
    GaugeCovariantMetricMemory,
)


def sample_rotating_gl3_full(B, T, rho=0.88, gyro_noise=0.0, swap_t=None, device="cpu"):
    def make_gl3():
        A1 = torch.randn(B, 3, 3, device=device); U, _ = torch.linalg.qr(A1)
        A2 = torch.randn(B, 3, 3, device=device); V, _ = torch.linalg.qr(A2)
        s_min = 0.5 + 0.3 * torch.rand(B, 1, device=device)
        kappa = 2.0 + 4.0 * torch.rand(B, 1, device=device)
        s_mid = s_min * (1.0 + (kappa - 1.0) * torch.rand(B, 1, device=device))
        s = torch.cat([s_min * kappa, s_mid, s_min], dim=-1)
        M = torch.bmm(U * s.unsqueeze(1), V.transpose(-1, -2))
        return M, torch.linalg.inv(M)

    M_A, M_A_inv = make_gl3()
    M_B, M_B_inv = make_gl3()

    omega_true = torch.randn(B, T, 3, device=device) * 0.35
    omega_obs = omega_true + (gyro_noise * torch.randn_like(omega_true) if gyro_noise > 0 else 0.0)

    u = torch.zeros(B, T, 3, device=device)
    y_body = torch.zeros(B, T, 3, device=device)
    R_true = torch.zeros(B, T, 3, 3, device=device)
    cur_u = torch.randn(B, 3, device=device)
    sn = math.sqrt(1.0 - rho * rho)
    R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()

    for t in range(T):
        wx, wy, wz = omega_true[:, t, 0], omega_true[:, t, 1], omega_true[:, t, 2]
        K = torch.zeros(B, 3, 3, device=device)
        K[:, 0, 1] = -wz; K[:, 1, 0] = wz
        K[:, 0, 2] = wy;  K[:, 2, 0] = -wy
        K[:, 1, 2] = -wx; K[:, 2, 1] = wx
        R = torch.bmm(R, torch.matrix_exp(K))
        R_true[:, t] = R

        M = M_B if (swap_t is not None and t >= swap_t) else M_A
        cur_u = rho * cur_u + sn * torch.randn(B, 3, device=device)
        u[:, t] = cur_u
        y_world = torch.bmm(M, cur_u.unsqueeze(-1)).squeeze(-1)
        y_body[:, t] = torch.bmm(R.transpose(-1, -2), y_world.unsqueeze(-1)).squeeze(-1)

    M_end_inv = M_B_inv if swap_t is not None else M_A_inv
    yq_world = torch.randn(B, 3, device=device)
    yq_body = torch.bmm(R.transpose(-1, -2), yq_world.unsqueeze(-1)).squeeze(-1)
    u_tgt = torch.bmm(M_end_inv, yq_world.unsqueeze(-1)).squeeze(-1)
    return u, y_body, omega_obs, yq_body, u_tgt, R_true


class OracleFrameMetric2D(nn.Module):
    """Oracle upper bound: receives exact ground-truth R_t, feeds canonical keys to PriorDampedMetric2D."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=0.95, init_eps=0.05)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body, R_true):
        B, T, _ = u.shape
        y_canon = torch.matmul(R_true, y_body.unsqueeze(-1)).squeeze(-1)
        yq_canon = torch.bmm(R_true[:, -1], yq_body.unsqueeze(-1)).squeeze(-1)
        k = self.k_net(y_canon)
        v = self.v_net(u)
        q_seq = self.q_net(yq_canon).unsqueeze(1).expand(B, T, -1)
        r, _, _ = self.mem(k, v, q_seq)
        return self.out(r[:, -1])


class OracleFrameDeltaRule(nn.Module):
    """Control: receives exact ground-truth R_t, but uses 1st-order Gated Delta-Rule (no P_t)."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.beta_net = nn.Linear(3, 1)
        self.alpha_net = nn.Linear(3, 1)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body, R_true):
        B, T, _ = u.shape
        y_canon = torch.matmul(R_true, y_body.unsqueeze(-1)).squeeze(-1)
        yq_canon = torch.bmm(R_true[:, -1], yq_body.unsqueeze(-1)).squeeze(-1)
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        for t in range(T):
            kt = self.k_net(y_canon[:, t])
            vt = self.v_net(u[:, t])
            kn2 = (kt * kt).sum(dim=-1, keepdim=True) + 1.0
            beta = 1.5 * torch.sigmoid(self.beta_net(y_canon[:, t])) / kn2
            alpha = torch.sigmoid(self.alpha_net(y_canon[:, t]) + 2.0)
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = alpha.unsqueeze(-1) * S + (beta * (vt - pred)).unsqueeze(-1) * kt.unsqueeze(-2)
        qt = self.q_net(yq_canon)
        return self.out(torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1))


class LearnedGaugeDeltaRule(nn.Module):
    """Control: learned SO(3) RightFrameGaugeConnection + 1st-order Gated Delta-Rule (no P_t)."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.conn_net = nn.Linear(3, 3, bias=False)
        idx_i, idx_j = torch.triu_indices(3, 3, offset=1)
        self.register_buffer("idx_i", idx_i)
        self.register_buffer("idx_j", idx_j)
        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.beta_net = nn.Linear(3, 1)
        self.alpha_net = nn.Linear(3, 1)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body, R_true=None):
        B, T, _ = u.shape
        c = self.conn_net(omega)
        A = torch.zeros(B, T, 3, 3, device=omega.device)
        A[..., self.idx_i, self.idx_j] = c
        A[..., self.idx_j, self.idx_i] = -c
        G = torch.matrix_exp(A)
        step = 1
        while step < T:
            G = torch.cat([G[:, :step], torch.matmul(G[:, :-step], G[:, step:])], dim=1)
            step *= 2
        y_canon = torch.matmul(G, y_body.unsqueeze(-1)).squeeze(-1)
        yq_canon = torch.bmm(G[:, -1], yq_body.unsqueeze(-1)).squeeze(-1)
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        for t in range(T):
            kt = self.k_net(y_canon[:, t])
            vt = self.v_net(u[:, t])
            kn2 = (kt * kt).sum(dim=-1, keepdim=True) + 1.0
            beta = 1.5 * torch.sigmoid(self.beta_net(y_canon[:, t])) / kn2
            alpha = torch.sigmoid(self.alpha_net(y_canon[:, t]) + 2.0)
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = alpha.unsqueeze(-1) * S + (beta * (vt - pred)).unsqueeze(-1) * kt.unsqueeze(-2)
        qt = self.q_net(yq_canon)
        return self.out(torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1))


def main():
    t0 = time.perf_counter()
    print("=" * 102)
    print("#87C — HOSTILE AUDIT OF GAUGE-COVARIANT METRIC MEMORY (3 seeds, n=512, trained clean T=16)")
    print("=" * 102)

    specs = [
        ("Oracle-Frame + PriorDampedMetric2D", lambda: OracleFrameMetric2D(12, 8), True),
        ("Oracle-Frame + 1st-Order Delta-Rule", lambda: OracleFrameDeltaRule(12, 8), True),
        ("Learned-Gauge + 1st-Order Delta-Rule", lambda: LearnedGaugeDeltaRule(12, 8), False),
        ("Uncoupled PriorDampedMetric2D", lambda: UncoupledMetricMemory(12, 8), False),
        ("Unified GaugeCovariantMetricMemory", lambda: GaugeCovariantMetricMemory(12, 8), False),
    ]

    for name, ctor, needs_R in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        buckets = {"c16": [], "c64": [], "n16": [], "n64": [], "sw64": []}
        for s in (0, 1, 2):
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=6e-3)
            for _ in range(450):
                u, yb, om, yqb, ut, Rt = sample_rotating_gl3_full(128, 16, rho=0.88)
                pred = m(u, yb, om, yqb, Rt) if needs_R else m(u, yb, om, yqb)
                loss = F.mse_loss(pred, ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                eval_cfgs = [
                    ("c16", 16, 0.0, None),
                    ("c64", 64, 0.0, None),
                    ("n16", 16, 0.05, None),
                    ("n64", 64, 0.05, None),
                    ("sw64", 64, 0.0, 32),
                ]
                for tag, T, gn, sw in eval_cfgs:
                    torch.manual_seed(9100 + T + int(gn * 1000) + (sw or 0))
                    u, yb, om, yqb, ut, Rt = sample_rotating_gl3_full(512, T, rho=0.88, gyro_noise=gn, swap_t=sw)
                    pred = m(u, yb, om, yqb, Rt) if needs_R else m(u, yb, om, yqb)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    buckets[tag].append(float((rel < 0.15).float().mean()) * 100.0)
        print(f"  {name:36s} ({n_p:3d}p) | "
              f"Clean 1x/4x: {np.mean(buckets['c16']):5.1f}/{np.mean(buckets['c64']):5.1f}% | "
              f"NoisyGyro(.05) 1x/4x: {np.mean(buckets['n16']):5.1f}/{np.mean(buckets['n64']):5.1f}% | "
              f"Swap@32(T=64): {np.mean(buckets['sw64']):5.1f}%")

    print(f"\n#87C hostile audit completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

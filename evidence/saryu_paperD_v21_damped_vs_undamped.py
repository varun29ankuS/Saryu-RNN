"""
#83E — Paper D V2.1 Head-to-Head Verification:
  1. PriorDampedMetricMatrix2D vs Undamped MetricMatrix2D (exact same parameter count & 3 seeds) on:
     - Correlated rotated diagonal-scale maps (rho = 0.00, 0.50, 0.85, 0.95; K=8, n=2,048)
     - General sheared GL(3) (kappa in [2, 8], rho=0.85, K=8, n=2,048)
     - Stationary 16D nonlinear tanh (K=4, 8, 16, rho=0.88, n=2,048)
  2. Validation-selected single frozen Classical 16D Linear RLS configuration on #83A:
     - Select (lam, eps) on an independent validation set (seed=8888, n=512), freeze it,
       and evaluate all 3 windows (Pre-Swap, Swap+8, Post-Swap) on the held-out test set (seed=9999, n=1,024).
"""

import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evidence.saryu_three_pillars_test import sample_correlated_robot_batch
from evidence.saryu_metric_matrix2d_stress_test import sample_nonlinear_16d_batch
from evidence.saryu_paperD_controls import sample_general_sheared_gl3_batch
from evidence.saryu_metric_matrix2d_nonstationary_benchmark import sample_nonstationary_stream


class MatchedMetricMatrix2D(nn.Module):
    """Exact same 157p (3D) or 1,941p (16D) architecture; toggle prior_damped=True vs False."""
    def __init__(self, d_in=3, d_k=12, d_v=8, nonlinear=False, prior_damped=True):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.prior_damped = prior_damped
        if nonlinear:
            self.k_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
            self.q_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        else:
            self.k_net = nn.Linear(d_in, d_k)
            self.q_net = nn.Linear(d_in, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.lam_logit = nn.Parameter(torch.tensor(3.0))
        self.eps_log = nn.Parameter(torch.tensor(-2.0))
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q):
        B, K, _ = u.shape
        lam = 0.70 + 0.299 * torch.sigmoid(self.lam_logit)
        eps = F.softplus(self.eps_log) + 1e-3
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        P0 = (torch.eye(self.d_k, device=u.device) / eps).unsqueeze(0)
        P = P0.expand(B, self.d_k, self.d_k).clone()
        for t in range(K):
            kt = self.k_net(y[:, t])
            vt = self.v_net(u[:, t])
            Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
            denom = lam + (kt * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-5)
            g = Pk / denom
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
            P_post = P - g.unsqueeze(-1) * Pk.unsqueeze(-2)
            if self.prior_damped:
                P = lam * P_post + (1.0 - lam) * P0
            else:
                P = P_post / lam
            P = 0.5 * (P + P.transpose(-1, -2))
        qt = self.q_net(y_q)
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        return self.out(r)


def run_correlated_head_to_head():
    print("=== 1A: Correlated Rotated Diagonal-Scale Maps (K=8, 3 seeds, n=2,048) ===")
    for prior_damped, label in [(False, "Undamped MetricMatrix2D (157p)"), (True, "PriorDampedMetricMatrix2D (157p)")]:
        row = []
        for rho in (0.00, 0.50, 0.85, 0.95):
            accs = []
            for s in (0, 1, 2):
                torch.manual_seed(s)
                m = MatchedMetricMatrix2D(3, 12, 8, nonlinear=False, prior_damped=prior_damped)
                opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
                for _ in range(450):
                    u, y, yq, ut = sample_correlated_robot_batch(128, 8, rho=rho)
                    loss = F.mse_loss(m(u, y, yq), ut)
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                m.eval()
                with torch.no_grad():
                    torch.manual_seed(500 + int(rho * 100))
                    u, y, yq, ut = sample_correlated_robot_batch(2048, 8, rho=rho)
                    pred = m(u, y, yq)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    accs.append(float((rel < 0.15).float().mean()) * 100.0)
            row.append(f"rho={rho:.2f}: {np.mean(accs):5.1f}+/-{np.std(accs):3.1f}%")
        print(f"  {label:34s} | " + " | ".join(row))

    print("\n=== 1B: General Sheared GL(3) (kappa in [2,8], rho=0.85, K=8, 3 seeds, n=2,048) ===")
    for prior_damped, label in [(False, "Undamped MetricMatrix2D (157p)"), (True, "PriorDampedMetricMatrix2D (157p)")]:
        accs = []
        lams = []
        for s in (0, 1, 2):
            torch.manual_seed(s)
            m = MatchedMetricMatrix2D(3, 12, 8, nonlinear=False, prior_damped=prior_damped)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
            for _ in range(450):
                u, y, yq, ut = sample_general_sheared_gl3_batch(128, 8, rho=0.85)
                loss = F.mse_loss(m(u, y, yq), ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                torch.manual_seed(585)
                u, y, yq, ut = sample_general_sheared_gl3_batch(2048, 8, rho=0.85)
                pred = m(u, y, yq)
                rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                accs.append(float((rel < 0.15).float().mean()) * 100.0)
                lams.append(float(0.70 + 0.299 * torch.sigmoid(m.lam_logit)))
        print(f"  {label:34s} | acc: {np.mean(accs):5.1f}% +/- {np.std(accs):4.1f}% "
              f"(seeds {[round(x,1) for x in accs]}, mean lam={np.mean(lams):.4f})")


def run_stationary_16d_head_to_head():
    print("\n=== 1C: Stationary 16D Nonlinear tanh (rho=0.88, K=4/8/16, 3 seeds, n=2,048) ===")
    torch.manual_seed(777)
    W_enc = torch.randn(3, 16) * 0.9
    for prior_damped, label in [(False, "Undamped MetricMatrix2D (1,941p)"), (True, "PriorDampedMetricMatrix2D (1,941p)")]:
        k4, k8, k16 = [], [], []
        for s in (0, 1, 2):
            torch.manual_seed(s)
            m = MatchedMetricMatrix2D(16, 12, 8, nonlinear=True, prior_damped=prior_damped)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
            for step in range(450):
                K_tr = int(np.random.default_rng(s * 10000 + step).choice([4, 8, 16]))
                u, z, zq, ut = sample_nonlinear_16d_batch(128, K_tr, W_enc, rho=0.88)
                loss = F.mse_loss(m(u, z, zq), ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                for K, bucket in [(4, k4), (8, k8), (16, k16)]:
                    torch.manual_seed(1200 + K)
                    u, z, zq, ut = sample_nonlinear_16d_batch(2048, K, W_enc, rho=0.88)
                    pred = m(u, z, zq)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    bucket.append(float((rel < 0.25).float().mean()) * 100.0)
        print(f"  {label:36s} | K=4: {np.mean(k4):5.1f}+/-{np.std(k4):3.1f}% | "
              f"K=8: {np.mean(k8):5.1f}+/-{np.std(k8):3.1f}% | K=16: {np.mean(k16):5.1f}+/-{np.std(k16):3.1f}%")


def eval_rls_stream(u_o, z_o, z_q, u_t, lam, eps):
    B, T = u_o.shape[0], u_o.shape[1]
    d = 17
    z1 = torch.cat([z_o, torch.ones(B, T, 1)], dim=-1)
    zq1 = torch.cat([z_q, torch.ones(B, T, 1)], dim=-1)
    S = torch.zeros(B, 3, d)
    P0 = (torch.eye(d) / eps).unsqueeze(0)
    P = P0.expand(B, d, d).clone()
    preds = []
    for t in range(T):
        kt = z1[:, t]; vt = u_o[:, t]
        Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
        g = Pk / (lam + (kt * Pk).sum(dim=-1, keepdim=True))
        pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
        S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
        P = lam * (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) + (1.0 - lam) * P0
        preds.append(torch.bmm(S, zq1[:, t].unsqueeze(-1)).squeeze(-1))
    pred_all = torch.stack(preds, dim=1)
    rel = (pred_all - u_t).norm(dim=-1) / u_t.norm(dim=-1).clamp_min(1e-3)
    ok = (rel < 0.25).float() * 100.0
    pre = float(ok[:, 40:48].mean())
    sw8 = float(ok[:, 56].mean())
    post = float(ok[:, 88:96].mean())
    overall = float(ok[:, 8:].mean())
    return pre, sw8, post, overall


def run_validation_selected_rls():
    print("\n=== 2: Validation-Selected Single Frozen Classical 16D RLS on #83A ===")
    torch.manual_seed(777)
    W_enc = torch.randn(3, 16) * 0.9

    torch.manual_seed(8888)
    u_val, z_val, zq_val, ut_val = sample_nonstationary_stream(512, 96, W_enc, swap_t=48, rho=0.88)
    torch.manual_seed(9999)
    u_te, z_te, zq_te, ut_te = sample_nonstationary_stream(1024, 96, W_enc, swap_t=48, rho=0.88)

    grid = [(0.92, 0.2), (0.88, 0.2), (0.85, 0.5), (0.90, 0.2), (0.88, 0.5)]
    best_cfg = None
    best_val = -1.0
    for lam, eps in grid:
        pre, sw8, post, ov = eval_rls_stream(u_val, z_val, zq_val, ut_val, lam, eps)
        print(f"  [VAL seed=8888] lam={lam:.2f}, eps={eps:.1f} | Pre={pre:5.1f}% | Swap+8={sw8:5.1f}% | Post={post:5.1f}% | Overall(t>=8)={ov:5.1f}%")
        if ov > best_val:
            best_val = ov
            best_cfg = (lam, eps)

    lam_b, eps_b = best_cfg
    pre, sw8, post, ov = eval_rls_stream(u_te, z_te, zq_te, ut_te, lam_b, eps_b)
    print(f"  --> FROZEN VAL-SELECTED (lam={lam_b:.2f}, eps={eps_b:.1f}) on TEST (seed=9999, n=1,024): "
          f"Pre={pre:5.1f}% | Swap+8={sw8:5.1f}% | Post={post:5.1f}% | Overall(t>=8)={ov:5.1f}%")


def main():
    t0 = time.perf_counter()
    run_correlated_head_to_head()
    run_stationary_16d_head_to_head()
    run_validation_selected_rls()
    print(f"\n#83E completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

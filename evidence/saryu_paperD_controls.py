"""
#83C — Paper D v2 P0 Controls (addressing Review v1 P0-3, P0-4, P0-5):
  1. Dimension-appropriate Classical 16D Linear RLS (16x16 inverse covariance) on #82C (stationary 16D
     nonlinear tanh, K=4/8/16) and #83A (non-stationary T=96 with t=48 swap, n=1,024).
  2. General Sheared GL(3) (non-orthogonal columns, random U diag(s) V^T with condition number kappa in [2, 8])
     at K=8, rho=0.85 (3 seeds, n=2,048).
  3. Unnormalized-key Gated Delta-Rule control on #82A (rho=0.85) to rule out normalization asymmetry.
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

from evidence.saryu_metric_matrix2d_stress_test import (
    sample_nonlinear_16d_batch,
    GatedDeltaNetAdapter,
    TransformerAdapter,
    MetricMatrix2DAdapter,
)
from evidence.saryu_metric_matrix2d_nonstationary_benchmark import sample_nonstationary_stream


def eval_classical_16d_rls_stationary(W_enc, lam=0.98, eps=0.2):
    print("--- Control 1A: Dimension-Appropriate Classical 16D Linear RLS on #82C (Stationary 16D tanh, rho=0.88) ---")
    for K in (4, 8, 16):
        torch.manual_seed(1200 + K)
        u, z, zq, ut = sample_nonlinear_16d_batch(2048, K, W_enc, rho=0.88)
        # Fit u ~ S @ [z, 1] via 17x17 ridge RLS (dimension-appropriate classical 16D baseline!)
        B = u.shape[0]
        d = 17
        z1 = torch.cat([z, torch.ones(B, K, 1)], dim=-1)
        zq1 = torch.cat([zq, torch.ones(B, 1)], dim=-1)
        # Exact closed-form weighted ridge solution (identical to RLS with lam=1.0, or loop for lam<1)
        S = torch.zeros(B, 3, d)
        P = (torch.eye(d) / eps).unsqueeze(0).expand(B, d, d).clone()
        for t in range(K):
            kt = z1[:, t]
            vt = u[:, t]
            Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
            g = Pk / (lam + (kt * Pk).sum(dim=-1, keepdim=True))
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
            P = (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) / lam
        pred_q = torch.bmm(S, zq1.unsqueeze(-1)).squeeze(-1)
        rel = (pred_q - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
        acc = float((rel < 0.25).float().mean()) * 100.0
        print(f"  Classical 16D Linear RLS (lam={lam}, eps={eps}) | K={K:2d}: {acc:5.1f}%")


def eval_classical_16d_rls_nonstationary(W_enc):
    print("\n--- Control 1B: Classical 16D Linear RLS on #83A (Non-Stationary T=96, swap at t=48, n=1,024) ---")
    torch.manual_seed(9999)
    u_o, z_o, z_q, u_t = sample_nonstationary_stream(1024, 96, W_enc, swap_t=48, rho=0.88)
    B, T = u_o.shape[0], u_o.shape[1]
    d = 17
    z1 = torch.cat([z_o, torch.ones(B, T, 1)], dim=-1)
    zq1 = torch.cat([z_q, torch.ones(B, T, 1)], dim=-1)

    for lam, eps in [(0.92, 0.2), (0.88, 0.2), (0.85, 0.5)]:
        S = torch.zeros(B, 3, d)
        P0 = (torch.eye(d) / eps).unsqueeze(0)
        P = P0.expand(B, d, d).clone()
        preds = []
        for t in range(T):
            kt = z1[:, t]
            vt = u_o[:, t]
            Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
            g = Pk / (lam + (kt * Pk).sum(dim=-1, keepdim=True))
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
            P = lam * (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) + (1.0 - lam) * P0
            preds.append(torch.bmm(S, zq1[:, t].unsqueeze(-1)).squeeze(-1))
        pred_all = torch.stack(preds, dim=1)
        rel = (pred_all - u_t).norm(dim=-1) / u_t.norm(dim=-1).clamp_min(1e-3)
        ok = (rel < 0.25).float() * 100.0
        print(
            f"  Classical 16D RLS (lam={lam}, eps={eps}) | "
            f"Pre(40-47): {float(ok[:, 40:48].mean()):5.1f}% | "
            f"Swap+8(56): {float(ok[:, 56].mean()):5.1f}% | "
            f"Post(88-95): {float(ok[:, 88:96].mean()):5.1f}%"
        )


def sample_general_sheared_gl3_batch(B, K, rho=0.85, device="cpu"):
    """Truly general GL(3) with shear & non-orthogonal columns: M = U diag(s) V^T, kappa in [2, 8]."""
    A1 = torch.randn(B, 3, 3, device=device)
    U, _ = torch.linalg.qr(A1)
    A2 = torch.randn(B, 3, 3, device=device)
    V, _ = torch.linalg.qr(A2)
    # Random singular values giving condition number kappa = s_max / s_min in [2, 8]
    s_min = 0.4 + 0.4 * torch.rand(B, 1, device=device)
    kappa = 2.0 + 6.0 * torch.rand(B, 1, device=device)
    s_mid = s_min * (1.0 + (kappa - 1.0) * torch.rand(B, 1, device=device))
    s_max = s_min * kappa
    s = torch.cat([s_max, s_mid, s_min], dim=-1)  # (B, 3)
    M = torch.bmm(U * s.unsqueeze(1), V.transpose(-1, -2))
    M_inv = torch.linalg.inv(M)

    u = torch.zeros(B, K, 3, device=device)
    cur = torch.randn(B, 3, device=device)
    sn = math.sqrt(1.0 - rho * rho)
    for t in range(K):
        cur = rho * cur + sn * torch.randn(B, 3, device=device)
        u[:, t] = cur
    y = torch.bmm(u, M.transpose(-1, -2))
    yq = torch.randn(B, 3, device=device)
    ut = torch.bmm(yq.unsqueeze(1), M_inv.transpose(-1, -2)).squeeze(1)
    return u, y, yq, ut


class UnnormGatedDeltaRule(nn.Module):
    """Unnormalized-key Gated Delta-Rule control (matching MetricMatrix2D's unnormalized keys)."""
    def __init__(self, d_in=3, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.k_net = nn.Linear(d_in, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.q_net = nn.Linear(d_in, d_k)
        self.beta_net = nn.Linear(d_in, 1)
        self.alpha_net = nn.Linear(d_in, 1)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q):
        B, K, _ = u.shape
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        for t in range(K):
            kt = self.k_net(y[:, t])
            vt = self.v_net(u[:, t])
            # Scale beta by 1 / (1 + ||k||^2) so unnormalized keys don't explode
            kn2 = (kt * kt).sum(dim=-1, keepdim=True) + 1.0
            beta = 1.5 * torch.sigmoid(self.beta_net(y[:, t])) / kn2
            alpha = torch.sigmoid(self.alpha_net(y[:, t]) + 2.0)
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = alpha.unsqueeze(-1) * S + (beta * (vt - pred)).unsqueeze(-1) * kt.unsqueeze(-2)
        qt = self.q_net(y_q)
        return self.out(torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1))


def eval_general_sheared_gl3():
    print("\n--- Control 2 & 3: General Sheared GL(3) (kappa in [2,8], rho=0.85, K=8, 3 seeds, n=2,048) ---")
    specs = [
        ("Gated Delta-Rule (L2-norm keys)", lambda: GatedDeltaNetAdapter(3, 12, 8)),
        ("Gated Delta-Rule (unnorm keys)", lambda: UnnormGatedDeltaRule(3, 12, 8)),
        ("2L Transformer Encoder (39k)", lambda: TransformerAdapter(3, 48, 4, 2)),
        ("MetricMatrix2D (157p, 2nd-order)", lambda: MetricMatrix2DAdapter(3, 12, 8, nonlinear=False)),
    ]
    for name, ctor in specs:
        accs = []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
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
        print(f"  {name:34s} | acc: {np.mean(accs):5.1f}% +/- {np.std(accs):4.1f}% (seeds {[round(x,1) for x in accs]})")


def main():
    t0 = time.perf_counter()
    torch.manual_seed(777)
    W_enc = torch.randn(3, 16) * 0.9
    eval_classical_16d_rls_stationary(W_enc)
    eval_classical_16d_rls_nonstationary(W_enc)
    eval_general_sheared_gl3()
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

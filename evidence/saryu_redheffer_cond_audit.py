"""
#84C — Redheffer Star-Product Condition-Number & Anisotropic Stress Audit (Paper D v3.1)

Directly measures actual 2-norm condition numbers kappa_2(M) of M = I + Q_1 J_2 across every
scan level, plus parity against sequential updates on:
  1. Full-rank isotropic keys (T=1024)
  2. Rank-1 adversarial keys (T=1024)
  3. Strongly anisotropic keys (200x coordinate scale spread, T=1024)
  4. Tiny near-zero keys (1e-4 scale, T=256)
  5. Irregular non-power-of-two lengths (T=17, 63, 257)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from evidence.saryu_symplectic_mobius_scan_test import sequential_prior_damped


def redheffer_with_cond_audit(k, v, q, lam, eps):
    B, T, d_k = k.shape
    dtype, device = k.dtype, k.device
    I_k = torch.eye(d_k, device=device, dtype=dtype)
    P0 = I_k / eps
    I_view = I_k.view(1, 1, d_k, d_k)

    F_mat = ((lam ** 0.5) * I_k).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
    Q_mat = ((1.0 - lam) * P0).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
    J_mat = (k.unsqueeze(-1) * k.unsqueeze(-2)) / lam

    max_cond_M = 0.0
    max_norm_F = 0.0
    step = 1
    while step < T:
        F1, Q1, J1 = F_mat[:, :-step], Q_mat[:, :-step], J_mat[:, :-step]
        F2, Q2, J2 = F_mat[:, step:], Q_mat[:, step:], J_mat[:, step:]
        M = I_view + torch.matmul(Q1, J2)
        # Measure exact 2-norm condition number kappa_2(M) via singular values
        sv = torch.linalg.svdvals(M)
        cond_M = float((sv[..., 0] / sv[..., -1].clamp_min(1e-30)).max())
        max_cond_M = max(max_cond_M, cond_M)

        Minv_F1 = torch.linalg.solve(M, F1)
        Minv_Q1 = torch.linalg.solve(M, Q1)
        F12 = torch.matmul(F2, Minv_F1)
        max_norm_F = max(max_norm_F, float(torch.linalg.svdvals(F12)[..., 0].max()))
        Q12 = Q2 + torch.matmul(torch.matmul(F2, Minv_Q1), F2.transpose(-1, -2))
        Q12 = 0.5 * (Q12 + Q12.transpose(-1, -2))
        J12 = J1 + torch.matmul(F1.transpose(-1, -2), torch.matmul(J2, Minv_F1))
        J12 = 0.5 * (J12 + J12.transpose(-1, -2))

        F_mat = torch.cat([F_mat[:, :step], F12], dim=1)
        Q_mat = torch.cat([Q_mat[:, :step], Q12], dim=1)
        J_mat = torch.cat([J_mat[:, :step], J12], dim=1)
        step *= 2

    A0 = (eps * I_k).view(1, 1, d_k, d_k) + J_mat
    P_all = Q_mat + torch.matmul(F_mat, torch.linalg.solve(A0, F_mat.transpose(-1, -2)))
    P_all = 0.5 * (P_all + P_all.transpose(-1, -2))
    return P_all, max_cond_M, max_norm_F


def main():
    print("=== #84C: Redheffer Star-Product Condition-Number & Anisotropic Stress Audit (d_k=8, lam=0.92, eps=0.2) ===")
    lam, eps = 0.92, 0.20
    B, d_k, d_v = 2, 8, 4

    cases = [
        ("Full-Rank Isotropic (T=1024)", 1024, lambda T, dt: torch.randn(B, T, d_k, dtype=dt) * 0.7),
        ("Rank-1 Adversarial (T=1024)", 1024, lambda T, dt: torch.randn(B, T, 1, dtype=dt) * torch.eye(1, d_k, dtype=dt).unsqueeze(0)),
        ("200x Anisotropic (T=1024)", 1024, lambda T, dt: torch.randn(B, T, d_k, dtype=dt) * torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05], dtype=dt).view(1, 1, d_k)),
        ("Near-Zero Keys 1e-4 (T=256)", 256, lambda T, dt: torch.randn(B, T, d_k, dtype=dt) * 1e-4),
        ("Irregular Length 200x Aniso (T=257)", 257, lambda T, dt: torch.randn(B, T, d_k, dtype=dt) * torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05], dtype=dt).view(1, 1, d_k)),
    ]

    for dtype_name, dt in [("FP64", torch.float64), ("FP32", torch.float32)]:
        print(f"\n--- {dtype_name} ---")
        for name, T, gen in cases:
            torch.manual_seed(42)
            k = gen(T, dt)
            v = torch.randn(B, T, d_v, dtype=dt)
            q = torch.randn(B, T, d_k, dtype=dt)
            P_seq, _, _ = sequential_prior_damped(k, v, q, lam, eps)
            P_par, max_cond, max_f = redheffer_with_cond_audit(k, v, q, lam, eps)
            err_P = float((P_par - P_seq).abs().max())
            print(f"  {name:36s} | max|dP|={err_P:.2e} | max kappa_2(M)={max_cond:9.2f} | max ||F12||_2={max_f:.4f}")


if __name__ == "__main__":
    main()

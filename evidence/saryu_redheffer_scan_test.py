"""
#84B — Redheffer Star-Product (Quantum Scattering) O(log T) Parallel Prefix Scan
       for PriorDampedMetricMatrix2D (Redheffer 1959 / Saryu 2027)

Why naive GL(2d) Mobius transfer-matrix scan (#84A) failed at T=64 in FP32:
  Transfer matrices have exponentially growing + decaying eigenvalues -> cond ~ ((1+c)/lam)^T -> NaN!

Physics Fix (Redheffer Star Product / Contractive Riccati Scattering Composition):
  Represent each interval [a, b] as a strictly contractive Riccati map:
      R_{(F, Q, J)}(P) = Q + F (P^{-1} + J)^{-1} F^T
  Single step of PriorDampedMetricMatrix2D:
      F_t = sqrt(lam) * I,   Q_t = (1 - lam) * P0,   J_t = lam^{-1} k_t k_t^T.
  Exact associative Redheffer Star Product (F1, Q1, J1) * (F2, Q2, J2):
      M = I + Q1 @ J2   (all eigenvalues >= 1 since Q1 >= 0, J2 >= 0 -> NEVER singular!)
      F12 = F2 @ M^{-1} @ F1
      Q12 = Q2 + F2 @ M^{-1} @ Q1 @ F2^T
      J12 = J1 + F1^T @ J2 @ M^{-1} @ F1

  Every single intermediate matrix stays strictly bounded and well-conditioned for ALL T -> infinity!
"""

import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from evidence.saryu_symplectic_mobius_scan_test import sequential_prior_damped


def parallel_redheffer_prior_damped(k, v, q, lam, eps):
    """
    Exact, unconditionally stable O(log T)-depth Redheffer Star-Product parallel prefix scan
    for PriorDampedMetricMatrix2D (both P_t and S_t)!
    """
    B, T, d_k = k.shape
    d_v = v.shape[-1]
    dtype = k.dtype
    device = k.device

    I_k = torch.eye(d_k, device=device, dtype=dtype)
    P0 = I_k / eps

    # Step scattering elements (F_t, Q_t, J_t) for all t in parallel:
    sqrt_lam = torch.sqrt(lam) if torch.is_tensor(lam) else (lam ** 0.5)
    F_mat = (sqrt_lam * I_k).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
    Q_mat = ((1.0 - lam) * P0).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
    J_mat = (k.unsqueeze(-1) * k.unsqueeze(-2)) / lam  # (B, T, d_k, d_k)

    # Stage 1: Exact O(log T)-depth associative Redheffer Star-Product scan!
    I_view = I_k.view(1, 1, d_k, d_k)
    step = 1
    while step < T:
        F1, Q1, J1 = F_mat[:, :-step], Q_mat[:, :-step], J_mat[:, :-step]
        F2, Q2, J2 = F_mat[:, step:],  Q_mat[:, step:],  J_mat[:, step:]

        # M = I + Q1 @ J2  (eigenvalues >= 1, always well-conditioned!)
        M = I_view + torch.matmul(Q1, J2)
        # Solve M @ X_F = F1  and  M @ X_Q = Q1  simultaneously via batched solve!
        Minv_F1 = torch.linalg.solve(M, F1)
        Minv_Q1 = torch.linalg.solve(M, Q1)

        F12 = torch.matmul(F2, Minv_F1)
        Q12 = Q2 + torch.matmul(torch.matmul(F2, Minv_Q1), F2.transpose(-1, -2))
        Q12 = 0.5 * (Q12 + Q12.transpose(-1, -2))
        J12 = J1 + torch.matmul(F1.transpose(-1, -2), torch.matmul(J2, Minv_F1))
        J12 = 0.5 * (J12 + J12.transpose(-1, -2))

        F_mat = torch.cat([F_mat[:, :step], F12], dim=1)
        Q_mat = torch.cat([Q_mat[:, :step], Q12], dim=1)
        J_mat = torch.cat([J_mat[:, :step], J12], dim=1)
        step *= 2

    # Recover all P_t = Q_cum + F_cum @ (P0^{-1} + J_cum)^{-1} @ F_cum^T in parallel!
    # Since P0 = eps^{-1} I, P0^{-1} = eps * I:
    A0 = (eps * I_k).view(1, 1, d_k, d_k) + J_mat
    A0inv_FT = torch.linalg.solve(A0, F_mat.transpose(-1, -2))
    P_all = Q_mat + torch.matmul(F_mat, A0inv_FT)
    P_all = 0.5 * (P_all + P_all.transpose(-1, -2))

    # P_prev[t] = P_{t-1}
    P0_b = P0.view(1, 1, d_k, d_k).expand(B, 1, d_k, d_k)
    P_prev = torch.cat([P0_b, P_all[:, :-1]], dim=1)

    # Compute all gains g_t, transitions (I - k_t g_t^T), and updates (v_t g_t^T) in parallel
    Pk = torch.matmul(P_prev, k.unsqueeze(-1)).squeeze(-1)
    denom = lam + (k * Pk).sum(dim=-1, keepdim=True)
    g = Pk / denom

    A_s = I_view - k.unsqueeze(-1) * g.unsqueeze(-2)
    U_s = v.unsqueeze(-1) * g.unsqueeze(-2)

    # Stage 2: Exact O(log T) linear affine prefix scan for S_t = S_{t-1} A_s + U_s
    step = 1
    while step < T:
        A_l, A_r = A_s[:, :-step], A_s[:, step:]
        U_l, U_r = U_s[:, :-step], U_s[:, step:]
        A_s = torch.cat([A_s[:, :step], torch.matmul(A_l, A_r)], dim=1)
        U_s = torch.cat([U_s[:, :step], torch.matmul(U_l, A_r) + U_r], dim=1)
        step *= 2

    S_all = U_s
    r_all = torch.matmul(S_all, q.unsqueeze(-1)).squeeze(-1)
    return P_all, S_all, r_all


def main():
    t0 = time.perf_counter()
    print("=== #84B: Redheffer Star-Product O(log T) Parallel Scan Parity (FP64 & FP32 up to T=2048!) ===")
    d_k, d_v = 8, 6
    B = 4
    lam = 0.92
    eps = 0.20

    for dtype_name, dtype in [("FP64", torch.float64), ("FP32", torch.float32)]:
        print(f"\n--- Precision: {dtype_name} (d_k={d_k}, lam={lam}, eps={eps}) ---")
        for regime in ["Full-Rank", "Rank-1 Adversarial"]:
            for T in (16, 64, 128, 256, 512, 1024, 2048):
                torch.manual_seed(100 + T)
                if regime == "Full-Rank":
                    k = torch.randn(B, T, d_k, dtype=dtype) * 0.7
                else:
                    u0 = torch.zeros(1, 1, d_k, dtype=dtype); u0[0, 0, 0] = 1.0
                    k = torch.randn(B, T, 1, dtype=dtype) * u0
                v = torch.randn(B, T, d_v, dtype=dtype)
                q = torch.randn(B, T, d_k, dtype=dtype)

                P_seq, S_seq, r_seq = sequential_prior_damped(k, v, q, lam, eps)
                P_par, S_par, r_par = parallel_redheffer_prior_damped(k, v, q, lam, eps)
                err_P = float((P_par - P_seq).abs().max())
                err_S = float((S_par - S_seq).abs().max())
                err_r = float((r_par - r_seq).abs().max())
                print(f"  [{regime:18s}] T={T:4d} | max|dP|={err_P:.2e} | max|dS|={err_S:.2e} | max|dr|={err_r:.2e}")

    print("\n=== #84B-Grad: Exact Autograd Gradient Parity (FP64 & FP32, T=256, d_k=8) ===")
    for dtype_name, dtype in [("FP64", torch.float64), ("FP32", torch.float32)]:
        torch.manual_seed(7)
        B, T, d_k, d_v = 4, 256, 8, 6
        k0 = torch.randn(B, T, d_k, dtype=dtype) * 0.7
        v0 = torch.randn(B, T, d_v, dtype=dtype)
        q0 = torch.randn(B, T, d_k, dtype=dtype)

        k1, v1, q1 = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
        lam1 = torch.tensor(0.92, dtype=dtype, requires_grad=True)
        eps1 = torch.tensor(0.20, dtype=dtype, requires_grad=True)
        _, _, r1 = sequential_prior_damped(k1, v1, q1, lam1, eps1)
        (r1 ** 2).mean().backward()

        k2, v2, q2 = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
        lam2 = torch.tensor(0.92, dtype=dtype, requires_grad=True)
        eps2 = torch.tensor(0.20, dtype=dtype, requires_grad=True)
        _, _, r2 = parallel_redheffer_prior_damped(k2, v2, q2, lam2, eps2)
        (r2 ** 2).mean().backward()

        print(f"  [{dtype_name}] T=256 | max|dk|={(k1.grad-k2.grad).abs().max():.2e} | "
              f"max|dv|={(v1.grad-v2.grad).abs().max():.2e} | "
              f"max|dq|={(q1.grad-q2.grad).abs().max():.2e} | "
              f"|dlam|={(lam1.grad-lam2.grad).abs().max():.2e} | "
              f"|deps|={(eps1.grad-eps2.grad).abs().max():.2e}")

    print(f"\n#84B completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

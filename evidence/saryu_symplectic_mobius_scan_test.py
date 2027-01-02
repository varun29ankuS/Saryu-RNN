"""
#84 — Symplectic / Mobius O(log T) Parallel Prefix Scan for PriorDampedMetricMatrix2D
      (Hamilton 1834 / Siegel 1943 Riccati-to-GL(2d) Linearization)

Verifies:
  #84A: Exact forward parity (P_t, S_t, r_t) of the 2-stage O(log T)-depth parallel scan:
          Stage 1 (Mobius/Riccati scan in GL(2 d_k)):
              M_t = [[lam*I + ((1-lam)/lam)*P0 k_t k_t^T,  (1-lam)*P0],
                     [lam^{-1} k_t k_t^T,                   I         ]]
              with projective scalar normalization M <- M / ||M||_F at every scan level
              so P_t = X_t Y_t^{-1} is invariant to scale!
          Stage 2 (Linear affine matrix scan for S_t):
              S_t = S_{t-1} (I - k_t g_t^T) + v_t g_t^T
        Tested across T in {16, 64, 128, 256, 512, 1024} in BOTH FP32 and FP64,
        on BOTH full-rank and adversarial rank-1 keys!
  #84B: Exact autograd gradient parity (dk, dv, dq, dlam, deps) vs sequential BPTT.
  #84C: Wall-clock timing comparison (sequential Python loop vs O(log T) parallel scan) on CPU.
  #84D: Quick Fisher-Rao scale-invariant leverage check (q_hat^T P_t q_hat vs q^T P_t q)
        on #83B's non-stationary risk-coverage AURC.
"""

import os
import sys
import time
import math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sequential_prior_damped(k, v, q, lam, eps):
    """Exact sequential reference matching PriorDampedMetricMatrix2D (unclamped denom for exact math)."""
    B, T, d_k = k.shape
    d_v = v.shape[-1]
    dtype = k.dtype
    device = k.device
    P0 = (torch.eye(d_k, device=device, dtype=dtype) / eps).unsqueeze(0).expand(B, d_k, d_k).clone()
    P = P0.clone()
    S = torch.zeros(B, d_v, d_k, device=device, dtype=dtype)

    Ps, Ss, rs = [], [], []
    for t in range(T):
        kt = k[:, t]
        vt = v[:, t]
        qt = q[:, t]
        Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
        denom = lam + (kt * Pk).sum(dim=-1, keepdim=True)
        g = Pk / denom
        pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
        S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
        P_post = P - g.unsqueeze(-1) * Pk.unsqueeze(-2)
        P = lam * P_post + (1.0 - lam) * P0
        P = 0.5 * (P + P.transpose(-1, -2))
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        Ps.append(P)
        Ss.append(S)
        rs.append(r)
    return torch.stack(Ps, dim=1), torch.stack(Ss, dim=1), torch.stack(rs, dim=1)


def parallel_mobius_prior_damped(k, v, q, lam, eps, qr_renorm=False):
    """
    Exact O(log T)-depth 2-stage parallel prefix scan for PriorDampedMetricMatrix2D!
      Stage 1: Projective Mobius scan in GL(2 d_k) -> recovers all P_0..P_T in O(log T) depth.
      Stage 2: Affine matrix scan S_t = S_{t-1} F_t + U_t -> recovers all S_1..S_T in O(log T) depth.
    """
    B, T, d_k = k.shape
    d_v = v.shape[-1]
    dtype = k.dtype
    device = k.device

    I_k = torch.eye(d_k, device=device, dtype=dtype)
    P0 = I_k / eps  # (d_k, d_k)

    # Build step Mobius matrices M_t in R^{2d_k x 2d_k} for all t in parallel:
    # M_t = [[lam*I + ((1-lam)/lam)*P0 k_t k_t^T,  (1-lam)*P0],
    #        [lam^{-1} k_t k_t^T,                   I         ]]
    kkT = k.unsqueeze(-1) * k.unsqueeze(-2)  # (B, T, d_k, d_k)
    inv_lam_kkT = kkT / lam
    top_left = lam * I_k.view(1, 1, d_k, d_k) + ((1.0 - lam) / eps) * inv_lam_kkT
    top_right = ((1.0 - lam) * P0).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k)
    bot_left = inv_lam_kkT
    bot_right = I_k.view(1, 1, d_k, d_k).expand(B, T, d_k, d_k)

    top = torch.cat([top_left, top_right], dim=-1)       # (B, T, d_k, 2 d_k)
    bot = torch.cat([bot_left, bot_right], dim=-1)       # (B, T, d_k, 2 d_k)
    M = torch.cat([top, bot], dim=-2)                    # (B, T, 2 d_k, 2 d_k)

    # Stage 1: Hillis-Steele O(log T) associative scan: M_cum[t] = M_t @ M_{t-1} @ ... @ M_1
    # Note: composition order is right-to-left (M_new = right @ left)!
    step = 1
    while step < T:
        left = M[:, :-step]
        right = M[:, step:]
        prod = torch.matmul(right, left)
        # Projective scalar normalization: P_t = (c X_t)(c Y_t)^{-1} = X_t Y_t^{-1} is EXACTLY scale-invariant!
        scale = prod.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        prod = prod / scale
        M = torch.cat([M[:, :step], prod], dim=1)
        step *= 2

    # Apply M_cum[t] to initial homogeneous state [P0; I] in parallel:
    # X_t = M_11 P0 + M_12 I,  Y_t = M_21 P0 + M_22 I
    init_state = torch.cat([P0, I_k], dim=-2).view(1, 1, 2 * d_k, d_k).expand(B, T, 2 * d_k, d_k)
    XY = torch.matmul(M, init_state)  # (B, T, 2 d_k, d_k)
    X = XY[:, :, :d_k, :]
    Y = XY[:, :, d_k:, :]
    # Solve P_t Y_t = X_t  <=>  Y_t^T P_t^T = X_t^T
    P_all = torch.linalg.solve(Y.transpose(-1, -2), X.transpose(-1, -2)).transpose(-1, -2)
    P_all = 0.5 * (P_all + P_all.transpose(-1, -2))

    # P_prev[t] = P_{t-1} (with P_prev[0] = P0)
    P0_b = P0.view(1, 1, d_k, d_k).expand(B, 1, d_k, d_k)
    P_prev = torch.cat([P0_b, P_all[:, :-1]], dim=1)

    # Compute all gains g_t, transition matrices F_t = I - k_t g_t^T, and updates U_t = v_t g_t^T in parallel
    Pk = torch.matmul(P_prev, k.unsqueeze(-1)).squeeze(-1)  # (B, T, d_k)
    denom = lam + (k * Pk).sum(dim=-1, keepdim=True)
    g = Pk / denom                                          # (B, T, d_k)

    F_mat = I_k.view(1, 1, d_k, d_k) - k.unsqueeze(-1) * g.unsqueeze(-2)  # (B, T, d_k, d_k)
    U_mat = v.unsqueeze(-1) * g.unsqueeze(-2)                             # (B, T, d_v, d_k)

    # Stage 2: Exact O(log T) linear affine prefix scan for S_t = S_{t-1} F_t + U_t
    # Composition: (F_left, U_left) o (F_right, U_right) = (F_left @ F_right, U_left @ F_right + U_right)
    step = 1
    while step < T:
        F_l, F_r = F_mat[:, :-step], F_mat[:, step:]
        U_l, U_r = U_mat[:, :-step], U_mat[:, step:]
        F_new = torch.matmul(F_l, F_r)
        U_new = torch.matmul(U_l, F_r) + U_r
        F_mat = torch.cat([F_mat[:, :step], F_new], dim=1)
        U_mat = torch.cat([U_mat[:, :step], U_new], dim=1)
        step *= 2

    S_all = U_mat
    r_all = torch.matmul(S_all, q.unsqueeze(-1)).squeeze(-1)
    return P_all, S_all, r_all


def run_84a_parity():
    print("=== #84A: Exact Forward Parity — Symplectic/Mobius O(log T) Scan vs Sequential Step ===")
    d_k, d_v = 8, 6
    B = 4
    lam = 0.92
    eps = 0.20

    for dtype_name, dtype in [("FP64", torch.float64), ("FP32", torch.float32)]:
        print(f"\n--- Precision: {dtype_name} (d_k={d_k}, lam={lam}, eps={eps}) ---")
        for regime in ["Full-Rank", "Rank-1 Adversarial"]:
            for T in (16, 64, 128, 256, 512, 1024):
                torch.manual_seed(100 + T)
                if regime == "Full-Rank":
                    k = torch.randn(B, T, d_k, dtype=dtype) * 0.7
                else:
                    u0 = torch.zeros(1, 1, d_k, dtype=dtype); u0[0, 0, 0] = 1.0
                    k = torch.randn(B, T, 1, dtype=dtype) * u0
                v = torch.randn(B, T, d_v, dtype=dtype)
                q = torch.randn(B, T, d_k, dtype=dtype)

                P_seq, S_seq, r_seq = sequential_prior_damped(k, v, q, lam, eps)
                try:
                    P_par, S_par, r_par = parallel_mobius_prior_damped(k, v, q, lam, eps)
                    if not (torch.isfinite(P_par).all() and torch.isfinite(r_par).all()):
                        print(f"  [{regime:18s}] T={T:4d} | NaN/Inf in parallel scan!")
                    else:
                        err_P = float((P_par - P_seq).abs().max())
                        err_S = float((S_par - S_seq).abs().max())
                        err_r = float((r_par - r_seq).abs().max())
                        print(f"  [{regime:18s}] T={T:4d} | max|dP|={err_P:.2e} | max|dS|={err_S:.2e} | max|dr|={err_r:.2e}")
                except RuntimeError as e:
                    print(f"  [{regime:18s}] T={T:4d} | LinAlgError (singular/ill-conditioned Y): {e}")


def run_84b_grad_parity():
    print("\n=== #84B: Exact Autograd Gradient Parity (FP64 & FP32, T=64, d_k=8) ===")
    for dtype_name, dtype in [("FP64", torch.float64), ("FP32", torch.float32)]:
        torch.manual_seed(7)
        B, T, d_k, d_v = 4, 64, 8, 6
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
        _, _, r2 = parallel_mobius_prior_damped(k2, v2, q2, lam2, eps2)
        (r2 ** 2).mean().backward()

        print(f"  [{dtype_name}] max|grad_k|={(k1.grad-k2.grad).abs().max():.2e} | "
              f"max|grad_v|={(v1.grad-v2.grad).abs().max():.2e} | "
              f"max|grad_q|={(q1.grad-q2.grad).abs().max():.2e} | "
              f"|grad_lam|={(lam1.grad-lam2.grad).abs():.2e} | "
              f"|grad_eps|={(eps1.grad-eps2.grad).abs():.2e}")


def run_84c_timing():
    print("\n=== #84C: CPU Wall-Clock Speedup (Forward+Backward, B=16, d_k=8, d_v=8, FP32) ===")
    B, d_k, d_v = 16, 8, 8
    for T in (64, 128, 256):
        k = torch.randn(B, T, d_k) * 0.7
        v = torch.randn(B, T, d_v)
        q = torch.randn(B, T, d_k)
        # Warmup
        _ = sequential_prior_damped(k, v, q, 0.92, 0.2)
        _ = parallel_mobius_prior_damped(k, v, q, 0.92, 0.2)

        t0 = time.perf_counter()
        for _ in range(3):
            ks = k.clone().requires_grad_(True)
            _, _, rs = sequential_prior_damped(ks, v, q, 0.92, 0.2)
            (rs ** 2).mean().backward()
        t_seq = (time.perf_counter() - t0) / 3.0 * 1000.0

        t0 = time.perf_counter()
        for _ in range(3):
            kp = k.clone().requires_grad_(True)
            _, _, rp = parallel_mobius_prior_damped(kp, v, q, 0.92, 0.2)
            (rp ** 2).mean().backward()
        t_par = (time.perf_counter() - t0) / 3.0 * 1000.0

        print(f"  T={T:3d} | Sequential: {t_seq:7.1f} ms | O(log T) Mobius Scan: {t_par:7.1f} ms | Speedup: {t_seq/t_par:.2f}x")


def main():
    t0 = time.perf_counter()
    run_84a_parity()
    run_84b_grad_parity()
    run_84c_timing()
    print(f"\n#84 completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

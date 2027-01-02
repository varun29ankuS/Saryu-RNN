"""
#85 — Kaggle T4 GPU Benchmark:
  #85A: Wall-Clock Forward+Backward Throughput & Peak VRAM for PriorDampedMetricMatrix2D:
        Sequential vs Hillis-Steele O(log T) Redheffer Scan vs Work-Efficient Blelloch O(log T) Redheffer Scan
        across T in {128, 256, 512, 1024, 2048} and d_k in {8, 16} (B=16, H=4 heads, FP32).
  #85B: Multi-Head Block-Diagonal PriorDampedMetricMatrix2D (H=4, d_k=16) vs
        Multi-Head Gated Delta-Rule (1st-order) vs Multi-Head Diagonal Preconditioned Delta-Rule
        on Correlated Multi-Query Associative Recall (rho=0.88, 3 seeds).
"""

import os
import sys
import time
import math
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================================
# Core Redheffer Combine + Stage-2 Affine Combine
# ======================================================================================

def redheffer_combine(F1, Q1, J1, F2, Q2, J2, I_view):
    """Associative Redheffer Star Product (F1, Q1, J1) * (F2, Q2, J2)."""
    M = I_view + torch.matmul(Q1, J2)
    # Single batched solve for [F1, Q1] concatenated along last dim -> 2x faster than two solves!
    FQ1 = torch.cat([F1, Q1], dim=-1)
    Minv_FQ1 = torch.linalg.solve(M, FQ1)
    d = F1.shape[-1]
    Minv_F1 = Minv_FQ1[..., :d]
    Minv_Q1 = Minv_FQ1[..., d:]
    F12 = torch.matmul(F2, Minv_F1)
    Q12 = Q2 + torch.matmul(torch.matmul(F2, Minv_Q1), F2.transpose(-1, -2))
    Q12 = 0.5 * (Q12 + Q12.transpose(-1, -2))
    J12 = J1 + torch.matmul(F1.transpose(-1, -2), torch.matmul(J2, Minv_F1))
    J12 = 0.5 * (J12 + J12.transpose(-1, -2))
    return F12, Q12, J12


def affine_combine(A1, U1, A2, U2):
    return torch.matmul(A1, A2), torch.matmul(U1, A2) + U2


def blelloch_inclusive_scan(elems, combine_fn):
    """
    Work-efficient O(T) work, O(log T) depth recursive Blelloch inclusive prefix scan
    for arbitrary associative tuples of tensors of shape (B, T, ...).
    """
    T = elems[0].shape[1]
    if T == 1:
        return elems
    # Pad to even length if needed
    pad = (T % 2 == 1)
    if pad:
        elems = tuple(torch.cat([e, e[:, -1:]], dim=1) for e in elems)
    even = tuple(e[:, 0::2] for e in elems)
    odd = tuple(e[:, 1::2] for e in elems)
    paired = combine_fn(*even, *odd)
    scanned_odd = blelloch_inclusive_scan(paired, combine_fn)
    # Compute even positions > 0: scanned_even[i] = scanned_odd[i-1] * even[i]
    first_even = tuple(e[:, :1] for e in even)
    if even[0].shape[1] > 1:
        rest_even = combine_fn(*(s[:, :-1] for s in scanned_odd), *(e[:, 1:] for e in even))
        scanned_even = tuple(torch.cat([f, r], dim=1) for f, r in zip(first_even, rest_even))
    else:
        scanned_even = first_even
    # Interleave scanned_even and scanned_odd
    out = []
    for se, so in zip(scanned_even, scanned_odd):
        B_dim = se.shape[0]
        half = se.shape[1]
        tail = se.shape[2:]
        inter = torch.stack([se, so], dim=2).reshape(B_dim, 2 * half, *tail)
        out.append(inter[:, :T] if pad else inter)
    return tuple(out)


def hillis_steele_scan(elems, combine_fn):
    T = elems[0].shape[1]
    cur = elems
    step = 1
    while step < T:
        left = tuple(e[:, :-step] for e in cur)
        right = tuple(e[:, step:] for e in cur)
        comb = combine_fn(*left, *right)
        cur = tuple(torch.cat([e[:, :step], c], dim=1) for e, c in zip(cur, comb))
        step *= 2
    return cur


# ======================================================================================
# Sequential, Hillis-Steele Redheffer, and Blelloch Redheffer Forward Passes
# ======================================================================================

def forward_sequential(k, v, q, lam, eps):
    """k, q: (B, T, d_k), v: (B, T, d_v)."""
    B, T, d_k = k.shape
    d_v = v.shape[-1]
    I_k = torch.eye(d_k, device=k.device, dtype=k.dtype)
    P0 = (I_k / eps).unsqueeze(0)
    P = P0.expand(B, d_k, d_k).clone()
    S = torch.zeros(B, d_v, d_k, device=k.device, dtype=k.dtype)
    rs = []
    for t in range(T):
        kt, vt, qt = k[:, t], v[:, t], q[:, t]
        Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
        denom = lam + (kt * Pk).sum(dim=-1, keepdim=True).clamp_min(0.0)
        g = Pk / denom
        pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
        S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
        P_post = P - g.unsqueeze(-1) * Pk.unsqueeze(-2)
        P = lam * P_post + (1.0 - lam) * P0
        P = 0.5 * (P + P.transpose(-1, -2))
        rs.append(torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1))
    return torch.stack(rs, dim=1), S, P


def forward_redheffer(k, v, q, lam, eps, mode="blelloch"):
    B, T, d_k = k.shape
    device, dtype = k.device, k.dtype
    I_k = torch.eye(d_k, device=device, dtype=dtype)
    P0 = I_k / eps
    I_view = I_k.view(1, 1, d_k, d_k)

    sqrt_lam = torch.sqrt(lam) if torch.is_tensor(lam) else (lam ** 0.5)
    F_mat = (sqrt_lam * I_k).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
    Q_mat = ((1.0 - lam) * P0).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
    J_mat = (k.unsqueeze(-1) * k.unsqueeze(-2)) / lam

    scan_fn = blelloch_inclusive_scan if mode == "blelloch" else hillis_steele_scan
    F_cum, Q_cum, J_cum = scan_fn(
        (F_mat, Q_mat, J_mat),
        lambda F1, Q1, J1, F2, Q2, J2: redheffer_combine(F1, Q1, J1, F2, Q2, J2, I_view),
    )

    A0 = (eps * I_k).view(1, 1, d_k, d_k) + J_cum
    P_all = Q_cum + torch.matmul(F_cum, torch.linalg.solve(A0, F_cum.transpose(-1, -2)))
    P_all = 0.5 * (P_all + P_all.transpose(-1, -2))

    P0_b = P0.view(1, 1, d_k, d_k).expand(B, 1, d_k, d_k)
    P_prev = torch.cat([P0_b, P_all[:, :-1]], dim=1)

    Pk = torch.matmul(P_prev, k.unsqueeze(-1)).squeeze(-1)
    denom = lam + (k * Pk).sum(dim=-1, keepdim=True).clamp_min(0.0)
    g = Pk / denom

    A_s = I_view - k.unsqueeze(-1) * g.unsqueeze(-2)
    U_s = v.unsqueeze(-1) * g.unsqueeze(-2)
    _, S_all = scan_fn((A_s, U_s), affine_combine)

    r_all = torch.matmul(S_all, q.unsqueeze(-1)).squeeze(-1)
    return r_all, S_all[:, -1], P_all[:, -1]


# ======================================================================================
# #85A: GPU Throughput & Peak VRAM Benchmark
# ======================================================================================

def bench_one(fn, k, v, q, lam, eps, n_warm=2, n_iters=5):
    for _ in range(n_warm):
        ks = k.detach().clone().requires_grad_(True)
        r, _, _ = fn(ks, v, q, lam, eps)
        (r ** 2).mean().backward()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        ks = k.detach().clone().requires_grad_(True)
        r, _, _ = fn(ks, v, q, lam, eps)
        (r ** 2).mean().backward()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        vram_mb = 0.0
    ms = (time.perf_counter() - t0) / n_iters * 1000.0
    return ms, vram_mb


def run_85a_throughput(smoke=False):
    print("=" * 98)
    print(f"#85A — GPU THROUGHPUT & VRAM BENCHMARK ({DEVICE} | {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU'})")
    print("=" * 98)
    B_eff = 16 * 4 if not smoke else 4  # B=16, H=4 heads merged into batch dim = 64
    T_list = [64, 128] if smoke else [128, 256, 512, 1024, 2048]
    dk_list = [8] if smoke else [8, 16]
    lam, eps = 0.92, 0.20

    for d_k in dk_list:
        print(f"\n--- Head dim d_k = d_v = {d_k} (effective batch B*H = {B_eff}, FP32, Fwd+Bwd) ---")
        print(f"  {'T':>5s} | {'Seq (ms)':>9s} {'VRAM':>7s} | {'Hillis (ms)':>11s} {'Spdup':>6s} {'VRAM':>7s} | "
              f"{'Blelloch (ms)':>13s} {'Spdup':>6s} {'VRAM':>7s} | {'Blelloch err':>12s}")
        for T in T_list:
            torch.manual_seed(42 + T)
            k = torch.randn(B_eff, T, d_k, device=DEVICE) * 0.6
            v = torch.randn(B_eff, T, d_k, device=DEVICE)
            q = torch.randn(B_eff, T, d_k, device=DEVICE)

            with torch.no_grad():
                r_seq, _, P_seq = forward_sequential(k[:2], v[:2], q[:2], lam, eps)
                r_bl, _, P_bl = forward_redheffer(k[:2], v[:2], q[:2], lam, eps, mode="blelloch")
                err_bl = float((r_bl - r_seq).abs().max())

            t_seq, m_seq = bench_one(forward_sequential, k, v, q, lam, eps, n_warm=1 if smoke else 2, n_iters=2 if smoke else 5)
            try:
                t_hs, m_hs = bench_one(lambda a, b, c, l, e: forward_redheffer(a, b, c, l, e, "hillis"), k, v, q, lam, eps, n_warm=1 if smoke else 2, n_iters=2 if smoke else 5)
                hs_str = f"{t_hs:11.1f} {t_seq/t_hs:5.2f}x {m_hs:6.0f}M"
            except RuntimeError:
                hs_str = f"{'OOM':>11s} {'---':>6s} {'OOM':>7s}"
            try:
                t_bl, m_bl = bench_one(lambda a, b, c, l, e: forward_redheffer(a, b, c, l, e, "blelloch"), k, v, q, lam, eps, n_warm=1 if smoke else 2, n_iters=2 if smoke else 5)
                bl_str = f"{t_bl:13.1f} {t_seq/t_bl:5.2f}x {m_bl:6.0f}M"
            except RuntimeError:
                bl_str = f"{'OOM':>13s} {'---':>6s} {'OOM':>7s}"

            print(f"  {T:5d} | {t_seq:9.1f} {m_seq:6.0f}M | {hs_str} | {bl_str} | {err_bl:12.2e}")


# ======================================================================================
# #85B: Multi-Head Block-Diagonal PriorDampedMetricMatrix2D vs Gated & Diag-Precond Delta-Rule
# ======================================================================================

def sample_correlated_mqar_batch(B, K, d_model=32, rho=0.88, device=DEVICE):
    """
    Correlated Multi-Head Linear System ID / Associative Recall (d_model=32 = 4 heads x 8D).
    Each episode samples a random block-orthogonal/sheared 32D map M_h (H=4 independent 8x8 GL(8) blocks
    with kappa in [2, 6]), driven by AR(1) temporally correlated probes (rho=0.88) over K steps.
    """
    H, dh = 4, d_model // 4
    A1 = torch.randn(B, H, dh, dh, device=device)
    U, _ = torch.linalg.qr(A1)
    A2 = torch.randn(B, H, dh, dh, device=device)
    V, _ = torch.linalg.qr(A2)
    s_min = 0.5 + 0.3 * torch.rand(B, H, 1, device=device)
    kappa = 2.0 + 4.0 * torch.rand(B, H, 1, device=device)
    s = s_min * (1.0 + (kappa - 1.0) * torch.rand(B, H, dh, device=device))
    M = torch.matmul(U * s.unsqueeze(-2), V.transpose(-1, -2))
    M_inv = torch.linalg.inv(M)

    u = torch.zeros(B, K, H, dh, device=device)
    cur = torch.randn(B, H, dh, device=device)
    sn = math.sqrt(1.0 - rho * rho)
    for t in range(K):
        cur = rho * cur + sn * torch.randn(B, H, dh, device=device)
        u[:, t] = cur
    # y_t = M @ u_t
    y = torch.einsum("bhij,bkhj->bkhi", M, u).reshape(B, K, d_model)
    u_flat = u.reshape(B, K, d_model)
    yq = torch.randn(B, H, dh, device=device)
    ut = torch.einsum("bhij,bhj->bhi", M_inv, yq).reshape(B, d_model)
    return u_flat, y, yq.reshape(B, d_model), ut


class MultiHeadDeltaRule(nn.Module):
    """Multi-head Gated Delta-Rule (1st-order) or Diagonal-Preconditioned Delta-Rule (ICML 2026 style)."""
    def __init__(self, d_model=32, n_heads=4, diag_precond=False):
        super().__init__()
        self.H = n_heads
        self.dh = d_model // n_heads
        self.diag_precond = diag_precond
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.beta_proj = nn.Linear(d_model, n_heads)
        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.lam_logit = nn.Parameter(torch.tensor(2.5))
        self.eps_raw = nn.Parameter(torch.tensor(-1.5))
        self.out = nn.Linear(d_model, d_model)

    def forward(self, u, y, yq):
        B, K, D = u.shape
        H, dh = self.H, self.dh
        k_all = self.k_proj(y).view(B, K, H, dh)
        v_all = self.v_proj(u).view(B, K, H, dh)
        q_all = self.q_proj(yq).view(B, H, dh)
        S = torch.zeros(B, H, dh, dh, device=u.device)
        if self.diag_precond:
            lam = 0.5 + 0.499 * torch.sigmoid(self.lam_logit)
            eps = F.softplus(self.eps_raw) + 1e-2
            h_diag = torch.full((B, H, dh), float(eps.item()), device=u.device)
            for t in range(K):
                kt = k_all[:, t]
                vt = v_all[:, t]
                h_diag = lam * h_diag + kt * kt + (1.0 - lam) * eps
                g = kt / h_diag.clamp_min(1e-4)
                pred = torch.einsum("bhij,bhj->bhi", S, kt)
                S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
        else:
            for t in range(K):
                kt = F.normalize(k_all[:, t], dim=-1, eps=1e-5)
                vt = v_all[:, t]
                beta = 1.5 * torch.sigmoid(self.beta_proj(y[:, t])).unsqueeze(-1)
                alpha = torch.sigmoid(self.alpha_proj(y[:, t]) + 2.0).unsqueeze(-1).unsqueeze(-1)
                pred = torch.einsum("bhij,bhj->bhi", S, kt)
                S = alpha * S + (beta * (vt - pred)).unsqueeze(-1) * kt.unsqueeze(-2)
        q_use = q_all if self.diag_precond else F.normalize(q_all, dim=-1, eps=1e-5)
        r = torch.einsum("bhij,bhj->bhi", S, q_use).reshape(B, D)
        return self.out(r)


class MultiHeadRedhefferMetric2D(nn.Module):
    """Multi-head block-diagonal PriorDampedMetricMatrix2D trained with O(log T) Blelloch Redheffer scan."""
    def __init__(self, d_model=32, n_heads=4):
        super().__init__()
        self.H = n_heads
        self.dh = d_model // n_heads
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.lam_logit = nn.Parameter(torch.tensor(3.0))
        self.eps_raw = nn.Parameter(torch.tensor(-2.0))
        self.out = nn.Linear(d_model, d_model)

    def forward(self, u, y, yq):
        B, K, D = u.shape
        H, dh = self.H, self.dh
        lam = 0.5 + 0.499 * torch.sigmoid(self.lam_logit)
        eps = F.softplus(self.eps_raw) + 1e-3
        k = self.k_proj(y).view(B, K, H, dh).permute(0, 2, 1, 3).reshape(B * H, K, dh)
        v = self.v_proj(u).view(B, K, H, dh).permute(0, 2, 1, 3).reshape(B * H, K, dh)
        q_dummy = torch.zeros_like(k)
        _, S_last, _ = forward_redheffer(k, v, q_dummy, lam, eps, mode="blelloch")
        S_last = S_last.view(B, H, dh, dh)
        q_use = self.q_proj(yq).view(B, H, dh)
        r = torch.einsum("bhij,bhj->bhi", S_last, q_use).reshape(B, D)
        return self.out(r)


def run_85b_multihead_mqar(smoke=False):
    print("\n" + "=" * 98)
    print("#85B — MULTI-HEAD CORRELATED ASSOCIATIVE RECALL (H=4 x 8D = 32D, K=16, rho=0.88, 3 seeds)")
    print("=" * 98)
    specs = [
        ("Multi-Head Gated Delta-Rule (1st-order)", lambda: MultiHeadDeltaRule(32, 4, diag_precond=False)),
        ("Multi-Head Diag-Precond Delta-Rule (ICML26)", lambda: MultiHeadDeltaRule(32, 4, diag_precond=True)),
        ("Multi-Head PriorDampedMetric2D (Redheffer)", lambda: MultiHeadRedhefferMetric2D(32, 4)),
    ]
    n_steps = 40 if smoke else 600
    n_eval = 256 if smoke else 2048
    seeds = [0] if smoke else [0, 1, 2]
    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        accs, mses = [], []
        for s in seeds:
            torch.manual_seed(s)
            m = ctor().to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
            for _ in range(n_steps):
                u, y, yq, ut = sample_correlated_mqar_batch(128, 16, 32, rho=0.88)
                loss = F.mse_loss(m(u, y, yq), ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                torch.manual_seed(9000)
                u, y, yq, ut = sample_correlated_mqar_batch(n_eval, 16, 32, rho=0.88)
                pred = m(u, y, yq)
                rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                accs.append(float((rel < 0.20).float().mean()) * 100.0)
                mses.append(float(F.mse_loss(pred, ut)))
        print(f"  {name:44s} ({n_p:5d}p) | acc(<0.20): {np.mean(accs):5.1f} +/- {np.std(accs):4.1f}% | MSE: {np.mean(mses):.4f}")


def main():
    smoke = ("--smoke" in sys.argv)
    t0 = time.perf_counter()
    run_85a_throughput(smoke=smoke)
    run_85b_multihead_mqar(smoke=smoke)
    print(f"\n#85 completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

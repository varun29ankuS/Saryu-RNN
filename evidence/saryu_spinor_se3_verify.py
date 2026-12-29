"""Bulletproof Local CPU Stress-Tests for Saryu Spinor Transport (3 seeds, up to 16x length T=128).

Tests EVERY adversarial objection to #55:
  PART A: Adversarial Baselines + Spin^c(3) (Spin(3) x U(1)) on Simultaneous Coupled SO(3) x S_4
          up to 16x length (T=8 -> T=128, 3 seeds):
          - GRU
          - 2-Layer Causal Transformer (RoPE/learned pos-free causal attention)
          - PureHH (n_refl=4, giving PureHH 4 reflections/step to express any SO(4))
          - Cayley SO(4) Block-Diagonal Orthogonal RNN (I - A)(I + A)^{-1}
          - Lie-Spin(3) Even R(q)
          - Spin^c(3) = Spin(3) x U(1) (6D/head: 4D quaternion rotor + 2D unit complex phase,
            exact O(log T) parallel scan, single unified layer for SO(3) + O(3) reflections!)
          - Hybrid PureHH || Lie-Spin(3)

  PART B: Truly Coupled 3D Rigid-Body SE(3) Dead-Reckoning (p_t = p_{t-1} + R_t v_t, 3 seeds,
          trained T=8 -> eval 1x/4x/8x/16x = T=8/32/64/128):
          - Dual-Quaternion SE(3) Spinor (8D/head, exact O(log T) parallel scan, gauge-invariant
            (R(q_r), p = 2 Im(q_d q_r*)) readout, exact forward()==step() parity!)
          - Lie-Spin(3) Even R(q) (rotation-only spinor, no dual part)
          - PureHH (n_refl=4)
          - Cayley SO(4)
          - GRU
          - 2-Layer Causal Transformer
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from evidence.saryu_spinor_verify import (
    quat_mul,
    quat_scan_parallel,
    lie_exp_rotor,
    quat_to_even_rot9,
    LieSpin3Layer,
    HybridPureHHLieSpin3,
    axis_angle_to_rotmat,
    so3_batch,
    geodesic_deg,
    build_s4,
)


# ======================== 1. Adversarial Baselines ========================
class CausalTransformerCore(nn.Module):
    """2-Layer Pre-LN Causal Transformer (fair attention baseline, no fixed max-len pos emb so it can extrapolate)."""

    def __init__(self, d: int = 32, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d, nhead=n_heads, dim_feedforward=2 * d,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        h = x
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.norm(h)


class CayleySO4Layer(nn.Module):
    """Block-diagonal SO(4) Orthogonal RNN using exact Cayley transform Q_t = (I - A_t)(I + A_t)^{-1}.
    Each head has 6 skew-symmetric generators (dim(so(4)) = 6) acting on 4D state h_t.
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.mem_dim = 4 * n_heads
        self.skew_proj = nn.Linear(in_dim, 6 * n_heads)
        nn.init.normal_(self.skew_proj.weight, std=0.05)
        nn.init.zeros_(self.skew_proj.bias)
        h0 = torch.zeros(n_heads, 4)
        h0[:, 0] = 1.0
        self.h0 = nn.Parameter(h0)
        self.out_proj = nn.Linear(self.mem_dim, in_dim)
        # Upper-triangular indices for 4x4 skew-symmetric matrix
        self.register_buffer("iu", torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long))
        self.register_buffer("ju", torch.tensor([1, 2, 3, 2, 3, 3], dtype=torch.long))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        H = self.n_heads
        a = self.skew_proj(x_seq).view(B, T, H, 6)
        A = torch.zeros(B, T, H, 4, 4, device=x_seq.device, dtype=x_seq.dtype)
        A[..., self.iu, self.ju] = a
        A[..., self.ju, self.iu] = -a
        I = torch.eye(4, device=x_seq.device, dtype=x_seq.dtype).view(1, 1, 1, 4, 4)
        # Exact Cayley Q = (I + A)^{-1} (I - A) in SO(4)
        Q = torch.linalg.solve(I + A, I - A)  # [B, T, H, 4, 4]
        h = F.normalize(self.h0, dim=-1, eps=1e-6).unsqueeze(0).expand(B, H, 4)
        outs = []
        for t in range(T):
            h = torch.einsum("bhij,bhj->bhi", Q[:, t], h)
            outs.append(h)
        y = torch.stack(outs, dim=1).reshape(B, T, self.mem_dim)
        return self.out_proj(y)


# ======================== 2. Spin^c(3) = Spin(3) x U(1) Unified Layer ========================
def complex_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack([ar * br - ai * bi, ar * bi + ai * br], dim=-1)


def complex_scan_parallel(u_all: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
    B, T, H, _ = u_all.shape
    cur = u_all
    offset = 1
    while offset < T:
        cur = torch.cat([cur[:, :offset], complex_mul(cur[:, offset:], cur[:, :-offset])], dim=1)
        offset <<= 1
    return complex_mul(cur, z0.unsqueeze(1).expand(B, T, H, 2))


class SpinC3Layer(nn.Module):
    """Unified Spin^c(3) = Spin(3) x U(1) layer (6D/head: 4D quaternion rotor + 2D unit complex phase).
    Exact O(log T) parallel scan on BOTH components; strictly norm-preserving (||q||=1, |z|=1);
    readout includes even R(q), phase z, and parity-modulated Re(z)*R(q) (covering O(3) det=+-1!).
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.v_proj = nn.Linear(in_dim, 3 * n_heads)
        self.phi_proj = nn.Linear(in_dim, n_heads)
        nn.init.normal_(self.v_proj.weight, std=0.05)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.normal_(self.phi_proj.weight, std=0.5)
        nn.init.zeros_(self.phi_proj.bias)
        q0 = torch.zeros(n_heads, 4); q0[:, 0] = 1.0
        z0 = torch.zeros(n_heads, 2); z0[:, 0] = 1.0
        self.q0 = nn.Parameter(q0)
        self.z0 = nn.Parameter(z0)
        # Per head: 9D R(q) + 9D Re(z)*R(q) + 2D z = 20D
        self.out_proj = nn.Linear(20 * n_heads, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        H = self.n_heads
        v = self.v_proj(x_seq).view(B, T, H, 3)
        phi = self.phi_proj(x_seq).view(B, T, H, 1)
        r_all = lie_exp_rotor(v)
        u_all = torch.cat([torch.cos(phi), torch.sin(phi)], dim=-1)
        q0 = F.normalize(self.q0, dim=-1, eps=1e-6).unsqueeze(0).expand(B, -1, -1)
        z0 = F.normalize(self.z0, dim=-1, eps=1e-6).unsqueeze(0).expand(B, -1, -1)
        q_seq = quat_scan_parallel(r_all, q0)
        z_seq = complex_scan_parallel(u_all, z0)
        R9 = quat_to_even_rot9(q_seq)
        parity_R9 = R9 * z_seq[..., 0:1]  # O(3) improper reflection representation!
        feat = torch.cat([R9, parity_R9, z_seq], dim=-1)
        return self.out_proj(feat.reshape(B, T, -1))


# ======================== 3. Dual-Quaternion SE(3) Spinor Layer ========================
def quat_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def dual_quat_mul(ar: torch.Tensor, ad: torch.Tensor, br: torch.Tensor, bd: torch.Tensor):
    """Exact associative dual-quaternion product: (ar + e ad)(br + e bd) = ar*br + e(ar*bd + ad*br)."""
    cr = quat_mul(ar, br)
    cd = quat_mul(ar, bd) + quat_mul(ad, br)
    return cr, cd


def dual_quat_scan_parallel(rr_all: torch.Tensor, rd_all: torch.Tensor, qr0: torch.Tensor, qd0: torch.Tensor):
    """Exact O(log T) Hillis-Steele parallel prefix product for SE(3) Dual Quaternions!
    Right-multiplication convention (body-frame rigid-body kinematics):
      q_t = q_{t-1} (x) r_t  =>  q_t = q0 (x) r_1 (x) ... (x) r_t
    """
    B, T, H, _ = rr_all.shape
    cr, cd = rr_all, rd_all
    offset = 1
    while offset < T:
        # Right-multiplication: new[t] = cur[t - offset] (x) cur[t]
        lr, ld = cr[:, :-offset], cd[:, :-offset]
        rr, rd = cr[:, offset:], cd[:, offset:]
        pr, pd = dual_quat_mul(lr, ld, rr, rd)
        cr = torch.cat([cr[:, :offset], pr], dim=1)
        cd = torch.cat([cd[:, :offset], pd], dim=1)
        offset <<= 1
    qr0_e = qr0.unsqueeze(1).expand(B, T, H, 4)
    qd0_e = qd0.unsqueeze(1).expand(B, T, H, 4)
    return dual_quat_mul(qr0_e, qd0_e, cr, cd)


class DualQuatSE3Layer(nn.Module):
    """Exact SE(3) Dual-Quaternion Spinor Layer (8D/head: q_r in Spin(3), q_d in R^4).
    - Exact O(log T) associative parallel scan in training & O(1) exact recurrent step() at inference.
    - Double-cover gauge-invariant readout: R(q_r) in SO(3) (9D) + world translation p = 2 Im(q_d q_r*) (3D).
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.w_proj = nn.Linear(in_dim, 3 * n_heads)
        self.v_proj = nn.Linear(in_dim, 3 * n_heads)
        nn.init.normal_(self.w_proj.weight, std=0.05)
        nn.init.zeros_(self.w_proj.bias)
        nn.init.normal_(self.v_proj.weight, std=0.05)
        nn.init.zeros_(self.v_proj.bias)
        # Per-head readout: 9D rotation + 3D world translation = 12D
        self.out_proj = nn.Linear(12 * n_heads, in_dim)

    def _step_dual_rotor(self, x: torch.Tensor):
        # x: [..., in_dim]
        shape = x.shape[:-1]
        w = self.w_proj(x).view(*shape, self.n_heads, 3)
        v = self.v_proj(x).view(*shape, self.n_heads, 3)
        rr = lie_exp_rotor(w)  # [..., H, 4]
        v_pure = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)  # (0, v)
        # Body-frame translation AFTER rotation: r_d = 0.5 * r_r (x) (0, v)
        rd = 0.5 * quat_mul(rr, v_pure)
        return rr, rd

    def _readout(self, qr: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        R9 = quat_to_even_rot9(qr)  # [..., H, 9], invariant to q -> -q
        # Exact world translation: t = 2 * Im(q_d (x) q_r*), strictly invariant to (qr, qd) -> (-qr, -qd)!
        p3 = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]  # [..., H, 3]
        feat = torch.cat([R9, p3], dim=-1)  # [..., H, 12]
        return self.out_proj(feat.reshape(*qr.shape[:-2], -1))

    def init_state(self, batch_size: int, device=None, dtype=None):
        qr0 = torch.zeros(batch_size, self.n_heads, 4, device=device, dtype=dtype)
        qr0[..., 0] = 1.0
        qd0 = torch.zeros(batch_size, self.n_heads, 4, device=device, dtype=dtype)
        return qr0, qd0

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B = x_seq.shape[0]
        rr, rd = self._step_dual_rotor(x_seq)
        qr0, qd0 = self.init_state(B, x_seq.device, x_seq.dtype)
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0, qd0)
        return self._readout(qr_seq, qd_seq)

    def step(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        qr_prev, qd_prev = state
        rr, rd = self._step_dual_rotor(x_t)
        qr_next, qd_next = dual_quat_mul(qr_prev, qd_prev, rr, rd)
        return self._readout(qr_next, qd_next), (qr_next, qd_next)


# ======================== 4. Truly Coupled SE(3) Rigid-Body Kinematics ========================
def se3_batch(B: int, T: int):
    """Body-frame rigid-body dead reckoning:
      R_t = R_{t-1} @ exp([w_t]_x)
      p_t = p_{t-1} + R_t @ v_t
    Position p_t nonlinearly depends on the entire 3D rotation history R_t!
    """
    w = torch.randn(B, T, 3) * 0.5
    v = torch.randn(B, T, 3) * 0.4
    R_step = axis_angle_to_rotmat(w)  # [B, T, 3, 3]
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    Rs, ps = [], []
    for t in range(T):
        R = torch.bmm(R, R_step[:, t])
        p = p + torch.bmm(R, v[:, t].unsqueeze(-1)).squeeze(-1)
        Rs.append(R)
        ps.append(p)
    return torch.cat([w, v], dim=-1), torch.stack(Rs, dim=1), torch.stack(ps, dim=1)


# ======================== 5. Experiment Runners ========================
def build_core(kind: str, d: int = 32):
    if kind == "gru":
        return nn.GRU(d, d, batch_first=True)
    if kind == "tf2":
        return CausalTransformerCore(d=d, n_heads=4, n_layers=2)
    if kind == "purehh4":
        return PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=4)
    if kind == "cayley":
        return CayleySO4Layer(in_dim=d, n_heads=4)
    if kind == "lie_spin3":
        return LieSpin3Layer(in_dim=d, n_heads=4, even_readout=True)
    if kind == "spinc3":
        return SpinC3Layer(in_dim=d, n_heads=4)
    if kind == "hybrid":
        return HybridPureHHLieSpin3(in_dim=d, d_hh=16, n_spin_heads=2)
    if kind == "dual_se3":
        return DualQuatSE3Layer(in_dim=d, n_heads=4)
    raise ValueError(kind)


def run_part_a(kind: str, seed: int, steps: int = 800):
    torch.manual_seed(seed)
    cay, n_st, n_act = build_s4()
    d = 32
    inp = nn.Linear(3 + n_act, d)
    core = build_core(kind, d=d)
    dec_r = nn.Linear(d, 9)
    dec_s = nn.Linear(d, n_st)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_s.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)
    for _ in range(steps):
        B, T = 64, 8
        w, Rs = so3_batch(B, T)
        acts = torch.randint(0, n_act, (B, T))
        s = torch.zeros(B, dtype=torch.long)
        st = torch.zeros(B, T, dtype=torch.long)
        for t in range(T):
            s = cay[s, acts[:, t]]
            st[:, t] = s
        x = inp(torch.cat([w, F.one_hot(acts, n_act).float()], dim=-1))
        y = core(x)[0] if kind == "gru" else core(x)
        loss = F.mse_loss(dec_r(y), Rs.reshape(B, T, 9)) + 0.5 * F.cross_entropy(dec_s(y).reshape(-1, n_st), st.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (8, 32, 64, 128):
            torch.manual_seed(5000 + T_ev)
            w, Rs = so3_batch(256, T_ev)
            acts = torch.randint(0, n_act, (256, T_ev))
            s = torch.zeros(256, dtype=torch.long)
            for t in range(T_ev):
                s = cay[s, acts[:, t]]
            x = inp(torch.cat([w, F.one_hot(acts, n_act).float()], dim=-1))
            y = core(x)[0] if kind == "gru" else core(x)
            res[T_ev] = (geodesic_deg(dec_r(y[:, -1]), Rs[:, -1]), (dec_s(y[:, -1]).argmax(-1) == s).float().mean().item() * 100.0)
    return sum(p.numel() for p in params), res


def run_part_b(kind: str, seed: int, steps: int = 800):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(6, d)
    core = build_core(kind, d=d)
    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_p.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)
    for _ in range(steps):
        B, T = 64, 8
        wv, Rs, ps = se3_batch(B, T)
        x = inp(wv)
        y = core(x)[0] if kind == "gru" else core(x)
        loss = F.mse_loss(dec_r(y), Rs.reshape(B, T, 9)) + F.mse_loss(dec_p(y), ps)
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (8, 32, 64, 128):
            torch.manual_seed(6000 + T_ev)
            wv, Rs, ps = se3_batch(256, T_ev)
            x = inp(wv)
            y = core(x)[0] if kind == "gru" else core(x)
            deg = geodesic_deg(dec_r(y[:, -1]), Rs[:, -1])
            # Relative 3D position RMSE normalized by ground-truth RMS displacement so 1x..16x are comparable!
            p_err = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item()
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            res[T_ev] = (deg, p_err, p_err / max(p_rms, 1e-6))
    return sum(p.numel() for p in params), res


def check_dual_se3_parity_and_speed():
    torch.manual_seed(0)
    layer = DualQuatSE3Layer(in_dim=32, n_heads=4).eval()
    x = torch.randn(1, 128, 32)
    with torch.no_grad():
        y_par = layer(x)
        st = layer.init_state(1)
        ys = []
        t0 = time.perf_counter()
        for t in range(128):
            yt, st = layer.step(x[:, t], st)
            ys.append(yt)
        step_ms = (time.perf_counter() - t0) * 1000.0 / 128.0
        y_step = torch.stack(ys, dim=1)
        err = (y_par - y_step).abs().max().item()
    # Parallel scan speedup at T=128, B=32
    xb = torch.randn(32, 128, 32)
    with torch.no_grad():
        rr, rd = layer._step_dual_rotor(xb)
        qr0, qd0 = layer.init_state(32)
        t0 = time.perf_counter()
        qr, qd = qr0, qd0
        for t in range(128):
            qr, qd = dual_quat_mul(qr, qd, rr[:, t], rd[:, t])
        ms_seq = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        _ = dual_quat_scan_parallel(rr, rd, qr0, qd0)
        ms_par = (time.perf_counter() - t0) * 1000.0
    print(
        f"  DualQuatSE3 forward()==step() parity (T=128): max_err={err:.2e} | "
        f"step_lat={step_ms:.3f} ms ({1000.0/step_ms:.0f} Hz) | "
        f"T=128 scan speedup={ms_seq/ms_par:.2f}x ({ms_seq:.1f}ms -> {ms_par:.1f}ms)",
        flush=True,
    )


def main():
    t0 = time.time()
    seeds = (0, 1, 2)
    print("=== 0. Dual-Quaternion SE(3) Exact Parity & O(log T) Scan Speedup (CPU) ===", flush=True)
    check_dual_se3_parity_and_speed()

    print("\n=== PART A: Adversarial Baselines + Spin^c(3) on Coupled SO(3) x S_4 (3 seeds, up to 16x T=128) ===", flush=True)
    print(f"{'Model (trained T=8)':<28s} | {'Params':>6s} | {'4x (T=32)':>15s} | {'8x (T=64)':>15s} | {'16x (T=128)':>15s}", flush=True)
    print("-" * 88, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("tf2", "2L Causal Transformer"),
        ("purehh4", "PureHH (n_refl=4)"),
        ("cayley", "Cayley SO(4) Orth-RNN"),
        ("lie_spin3", "Lie-Spin(3) Even R(q)"),
        ("spinc3", "Spin^c(3) (Spin3 x U(1))"),
        ("hybrid", "Hybrid PureHH || Lie-Spin(3)"),
    ):
        rs = [run_part_a(k, s) for s in seeds]
        np_ = rs[0][0]
        cols = []
        for T_ev in (32, 64, 128):
            d_m = sum(r[1][T_ev][0] for r in rs) / len(seeds)
            a_m = sum(r[1][T_ev][1] for r in rs) / len(seeds)
            cols.append(f"{d_m:5.1f}°/{a_m:5.1f}%")
        print(f"{lbl:<28s} | {np_/1e3:4.1f}k | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s}", flush=True)

    print("\n=== PART B: Truly Coupled 3D Rigid-Body SE(3) Dead-Reckoning (p_t = p_{t-1} + R_t v_t, 3 seeds) ===", flush=True)
    print(f"{'Model (trained T=8)':<26s} | {'Params':>6s} | {'1x deg / relP':>14s} | {'4x deg / relP':>14s} | {'8x deg / relP':>14s} | {'16x deg / relP':>14s}", flush=True)
    print("-" * 102, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("tf2", "2L Causal Transformer"),
        ("purehh4", "PureHH (n_refl=4)"),
        ("cayley", "Cayley SO(4) Orth-RNN"),
        ("lie_spin3", "Lie-Spin(3) (no dual)"),
        ("dual_se3", "Dual-Quat SE(3) Spinor"),
    ):
        rs = [run_part_b(k, s) for s in seeds]
        np_ = rs[0][0]
        cols = []
        for T_ev in (8, 32, 64, 128):
            d_m = sum(r[1][T_ev][0] for r in rs) / len(seeds)
            rp_m = sum(r[1][T_ev][2] for r in rs) / len(seeds)
            cols.append(f"{d_m:5.1f}°/{rp_m:5.3f}")
        print(f"{lbl:<26s} | {np_/1e3:4.1f}k | {cols[0]:>14s} | {cols[1]:>14s} | {cols[2]:>14s} | {cols[3]:>14s}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

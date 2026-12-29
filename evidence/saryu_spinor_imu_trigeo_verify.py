"""Local CPU Stress-Test #57: Real-World Falsifiers for Dual-Quaternion SE(3) Spinor (3 seeds, up to 16x T=128).

Tests THREE real-world robotics/IMU objections that synthetic noiseless #56 did NOT test:
  TEST 1 (Uncalibrated Noisy Crooked IMU):
    Sensor suffers unknown Haar-random 3D mounting rotation R_mount, unknown +-15% scale/cross-axis skew,
    unknown constant gyro/vel bias, AND per-step Gaussian noise (sigma=0.05).
    Includes BOTH Naive Uncalibrated Physics AND Oracle Calibrated Physics (Bayes noise floor!).
  TEST 2 (Nonlinearly Scrambled 16D Latent Observations — Zero Raw (w, v)):
    Observations o_t = tanh(W2 * SiLU(W1 * [w_t, v_t])) + noise (mimicking vision/encoder latent features!).
    All models share the identical 2-layer MLP front-end -> recurrent core -> linear pose readout.
  TEST 3 (3-Geometry Unified Edge-Robotics Core: PureHH || Dual-Quat SE(3) || Matrix2D):
    ONE compact model simultaneously tracks:
      (a) 3D SE(3) rigid-body pose (rotation + coupled translation),
      (b) 24-state non-abelian discrete mode S_4, AND
      (c) 4 static associative facts written at t=0..3 and queried after 4x/8x steps!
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
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg, build_s4
from evidence.saryu_spinor_se3_verify import (
    CausalTransformerCore,
    CayleySO4Layer,
    DualQuatSE3Layer,
    se3_batch,
)


# ======================== 1. Realistic Sensor Corruptions ========================
def haar_so3(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(3, 3, generator=g)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, -1] *= -1
    return Q


class CrookedNoisyIMUSensor:
    """Fixed unknown 3D mounting rotation + scale/cross-axis skew + constant bias + per-step Gaussian noise."""

    def __init__(self, seed: int = 42, noise_std: float = 0.05):
        g = torch.Generator().manual_seed(seed)
        self.R_mount = haar_so3(seed + 100)
        # Scale + cross-axis skew around I (cond ~ 1.3)
        self.M_w = (torch.eye(3) + 0.12 * torch.randn(3, 3, generator=g)) @ self.R_mount
        self.M_v = (torch.eye(3) + 0.12 * torch.randn(3, 3, generator=g)) @ self.R_mount
        self.b_w = 0.15 * torch.randn(3, generator=g)
        self.b_v = 0.15 * torch.randn(3, generator=g)
        self.noise_std = noise_std
        self.M_w_inv = torch.linalg.inv(self.M_w)
        self.M_v_inv = torch.linalg.inv(self.M_v)

    def observe(self, wv: torch.Tensor) -> torch.Tensor:
        w, v = wv[..., :3], wv[..., 3:]
        w_obs = w @ self.M_w.T + self.b_w + self.noise_std * torch.randn_like(w)
        v_obs = v @ self.M_v.T + self.b_v + self.noise_std * torch.randn_like(v)
        return torch.cat([w_obs, v_obs], dim=-1)

    def integrate_raw(self, obs: torch.Tensor):
        """Naive uncalibrated physics integrator (plugs raw crooked/biased IMU straight into SE(3))."""
        return _integrate_se3(obs[..., :3], obs[..., 3:])

    def integrate_oracle(self, obs: torch.Tensor):
        """Oracle calibrated integrator (knows exact M_w, M_v, b_w, b_v; faces only irreducible Gaussian noise)."""
        w_hat = (obs[..., :3] - self.b_w) @ self.M_w_inv.T
        v_hat = (obs[..., 3:] - self.b_v) @ self.M_v_inv.T
        return _integrate_se3(w_hat, v_hat)


def _integrate_se3(w: torch.Tensor, v: torch.Tensor):
    B, T, _ = w.shape
    R_step = axis_angle_to_rotmat(w)
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    Rs, ps = [], []
    for t in range(T):
        R = torch.bmm(R, R_step[:, t])
        p = p + torch.bmm(R, v[:, t].unsqueeze(-1)).squeeze(-1)
        Rs.append(R)
        ps.append(p)
    return torch.stack(Rs, dim=1), torch.stack(ps, dim=1)


class NonlinearLatentSensor:
    """Invertible-in-principle nonlinear 16D latent feature map + noise (mimics vision/encoder features)."""

    def __init__(self, seed: int = 77, out_dim: int = 16, noise_std: float = 0.03):
        g = torch.Generator().manual_seed(seed)
        self.W1 = torch.randn(6, 24, generator=g) * 0.7
        self.b1 = torch.randn(24, generator=g) * 0.2
        self.W2 = torch.randn(24, out_dim, generator=g) * 0.45
        self.noise_std = noise_std

    def observe(self, wv: torch.Tensor) -> torch.Tensor:
        h = F.silu(wv @ self.W1 + self.b1)
        return torch.tanh(h @ self.W2) + self.noise_std * torch.randn(wv.shape[:-1] + (self.W2.shape[1],))


# ======================== 2. Compact Matrix2D Fast-Weight Stream ========================
class CompactMatrix2D(nn.Module):
    """Compact O(1)-state 2D Householder Delta-Rule associative memory for Test 3."""

    def __init__(self, in_dim: int = 32, d_k: int = 16):
        super().__init__()
        self.d_k = d_k
        self.k_proj = nn.Linear(in_dim, d_k)
        self.v_proj = nn.Linear(in_dim, d_k)
        self.q_proj = nn.Linear(in_dim, d_k)
        self.b_proj = nn.Linear(in_dim, 1)
        self.g_proj = nn.Linear(in_dim, d_k)
        self.out_proj = nn.Linear(d_k, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        k = F.normalize(self.k_proj(x_seq), dim=-1, eps=1e-6)
        v = self.v_proj(x_seq)
        q = F.normalize(self.q_proj(x_seq), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.b_proj(x_seq))  # [B, T, 1]
        gate = F.silu(self.g_proj(x_seq))
        S = torch.zeros(B, self.d_k, self.d_k, device=x_seq.device, dtype=x_seq.dtype)
        outs = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            bt = beta[:, t].unsqueeze(-1)
            # S_t = (I - b k k^T) S_{t-1} + b k v^T
            kS = torch.bmm(kt.unsqueeze(1), S)  # [B, 1, d_k]
            S = S + bt * torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1) - kS)
            y = torch.bmm(q[:, t].unsqueeze(1), S).squeeze(1)
            # Norm-before-gate (CLAIMS #39)
            y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gate[:, t]
            outs.append(y)
        return self.out_proj(torch.stack(outs, dim=1))


class Unified3GeometryCore(nn.Module):
    """3-Geometry Saryu Core: PureHH (reflections) || Dual-Quat SE(3) (3D pose) || Matrix2D (associative recall)."""

    def __init__(self, in_dim: int = 32):
        super().__init__()
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=16, n_heads=2, n_refl=2)
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=2)
        self.m2d = CompactMatrix2D(in_dim=in_dim, d_k=16)
        self.proj = nn.Linear(16 + in_dim + in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.hh(x_seq), self.se3(x_seq), self.m2d(x_seq)], dim=-1))


# ======================== 3. Runners ========================
def build_core(kind: str, d: int = 32):
    if kind == "gru":
        return nn.GRU(d, d, batch_first=True)
    if kind == "tf2":
        return CausalTransformerCore(d=d, n_heads=4, n_layers=2)
    if kind == "cayley":
        return CayleySO4Layer(in_dim=d, n_heads=4)
    if kind == "dual_se3":
        return DualQuatSE3Layer(in_dim=d, n_heads=4)
    if kind == "tri_geo":
        return Unified3GeometryCore(in_dim=d)
    raise ValueError(kind)


def eval_se3_physics_baselines(sensor: CrookedNoisyIMUSensor):
    res_raw, res_oracle = {}, {}
    with torch.no_grad():
        for T_ev in (8, 32, 64, 128):
            torch.manual_seed(7000 + T_ev)
            wv, Rs, ps = se3_batch(256, T_ev)
            obs = sensor.observe(wv)
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            Rr, pr = sensor.integrate_raw(obs)
            Ro, po = sensor.integrate_oracle(obs)
            res_raw[T_ev] = (geodesic_deg(Rr[:, -1], Rs[:, -1]), (pr[:, -1] - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms)
            res_oracle[T_ev] = (geodesic_deg(Ro[:, -1], Rs[:, -1]), (po[:, -1] - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms)
    return res_raw, res_oracle


def run_test1_imu(kind: str, sensor: CrookedNoisyIMUSensor, seed: int, steps: int = 800):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(6, d)
    core = build_core(kind, d=d)
    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_p.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)
    for _ in range(steps):
        wv, Rs, ps = se3_batch(64, 8)
        obs = sensor.observe(wv)
        y = core(inp(obs))[0] if kind == "gru" else core(inp(obs))
        loss = F.mse_loss(dec_r(y), Rs.reshape(64, 8, 9)) + F.mse_loss(dec_p(y), ps)
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for T_ev in (8, 32, 64, 128):
            torch.manual_seed(7000 + T_ev)
            wv, Rs, ps = se3_batch(256, T_ev)
            obs = sensor.observe(wv)
            y = core(inp(obs))[0] if kind == "gru" else core(inp(obs))
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            p_err = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item()
            res[T_ev] = (geodesic_deg(dec_r(y[:, -1]), Rs[:, -1]), p_err / p_rms)
    return sum(p.numel() for p in params), res


def run_test2_nonlinear(kind: str, sensor: NonlinearLatentSensor, seed: int, steps: int = 1000):
    torch.manual_seed(seed)
    d = 32
    # Identical 2-layer nonlinear front-end for ALL models (must invert nonlinear 16D latent obs!)
    inp = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, d))
    core = build_core(kind, d=d)
    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_p.parameters())
    opt = torch.optim.AdamW(params, lr=4e-3 if kind != "tf2" else 3e-3)
    for _ in range(steps):
        wv, Rs, ps = se3_batch(64, 8)
        obs = sensor.observe(wv)
        y = core(inp(obs))[0] if kind == "gru" else core(inp(obs))
        loss = F.mse_loss(dec_r(y), Rs.reshape(64, 8, 9)) + F.mse_loss(dec_p(y), ps)
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for T_ev in (8, 32, 64, 128):
            torch.manual_seed(8000 + T_ev)
            wv, Rs, ps = se3_batch(256, T_ev)
            obs = sensor.observe(wv)
            y = core(inp(obs))[0] if kind == "gru" else core(inp(obs))
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            p_err = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item()
            res[T_ev] = (geodesic_deg(dec_r(y[:, -1]), Rs[:, -1]), p_err / p_rms)
    return sum(p.numel() for p in params), res


def make_test3_batch(B: int, T: int, cay: torch.Tensor):
    """Simultaneous 3-geometry episode:
      - Steps 0..3: write 4 static key->val facts (keys 0..3, vals in 0..7)
      - Steps 0..T-1: continuous 3D SE(3) body motion (w, v) AND non-abelian S_4 action
      - Final step T-1: query one random key in 0..3 -> must predict its val + final SE(3) pose + final S_4 state!
    """
    wv, Rs, ps = se3_batch(B, T)
    acts = torch.randint(0, 3, (B, T))
    s = torch.zeros(B, dtype=torch.long)
    st = torch.zeros(B, T, dtype=torch.long)
    for t in range(T):
        s = cay[s, acts[:, t]]
        st[:, t] = s
    # Static facts: 4 keys (0..3), each gets a random value in 0..7
    vals = torch.randint(0, 8, (B, 4))
    q_key = torch.randint(0, 4, (B,))
    q_val = vals[torch.arange(B), q_key]
    # Build per-step fact tokens: [write_flag(1), key_oh(4), val_oh(8), query_flag(1)] = 14D
    fact = torch.zeros(B, T, 14)
    for k_idx in range(4):
        fact[:, k_idx, 0] = 1.0
        fact[:, k_idx, 1 + k_idx] = 1.0
        fact[torch.arange(B), k_idx, 5 + vals[:, k_idx]] = 1.0
    fact[:, -1, 13] = 1.0
    fact[torch.arange(B), -1, 1 + q_key] = 1.0
    x_raw = torch.cat([wv, F.one_hot(acts, 3).float(), fact], dim=-1)  # 6 + 3 + 14 = 23D
    return x_raw, Rs, ps, st, q_val


def run_test3_unified(kind: str, seed: int, steps: int = 900):
    torch.manual_seed(seed)
    cay, n_st, _ = build_s4()
    d = 32
    inp = nn.Linear(23, d)
    core = build_core(kind, d=d)
    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    dec_s = nn.Linear(d, n_st)
    dec_f = nn.Linear(d, 8)
    params = (
        list(inp.parameters()) + list(core.parameters())
        + list(dec_r.parameters()) + list(dec_p.parameters())
        + list(dec_s.parameters()) + list(dec_f.parameters())
    )
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)
    for _ in range(steps):
        x_raw, Rs, ps, st, q_val = make_test3_batch(64, 12, cay)
        y = core(inp(x_raw))[0] if kind == "gru" else core(inp(x_raw))
        loss = (
            F.mse_loss(dec_r(y), Rs.reshape(64, 12, 9))
            + F.mse_loss(dec_p(y), ps)
            + 0.5 * F.cross_entropy(dec_s(y).reshape(-1, n_st), st.reshape(-1))
            + 1.0 * F.cross_entropy(dec_f(y[:, -1]), q_val)
        )
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (12, 48, 96):
            torch.manual_seed(9000 + T_ev)
            x_raw, Rs, ps, st, q_val = make_test3_batch(256, T_ev, cay)
            y = core(inp(x_raw))[0] if kind == "gru" else core(inp(x_raw))
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            deg = geodesic_deg(dec_r(y[:, -1]), Rs[:, -1])
            relp = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms
            acc_s = (dec_s(y[:, -1]).argmax(-1) == st[:, -1]).float().mean().item() * 100.0
            acc_f = (dec_f(y[:, -1]).argmax(-1) == q_val).float().mean().item() * 100.0
            res[T_ev] = (deg, relp, acc_s, acc_f)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    seeds = (0, 1, 2)

    print("=== TEST 1: Uncalibrated Crooked Noisy 6-Axis IMU (R_mount + skew + bias + sigma=0.05, 3 seeds) ===", flush=True)
    imu = CrookedNoisyIMUSensor(seed=42, noise_std=0.05)
    r_raw, r_orc = eval_se3_physics_baselines(imu)
    print(f"{'Model (trained T=8)':<26s} | {'Params':>6s} | {'1x deg/relP':>12s} | {'4x deg/relP':>12s} | {'8x deg/relP':>12s} | {'16x deg/relP':>12s}", flush=True)
    print("-" * 94, flush=True)
    for lbl, rdict in (("Naive Uncalibrated SE(3)", r_raw), ("Oracle Calibrated (Floor)", r_orc)):
        cols = [f"{rdict[T][0]:4.1f}°/{rdict[T][1]:5.3f}" for T in (8, 32, 64, 128)]
        print(f"{lbl:<26s} | {'exact':>6s} | {cols[0]:>12s} | {cols[1]:>12s} | {cols[2]:>12s} | {cols[3]:>12s}", flush=True)
    for k, lbl in (("gru", "GRU"), ("tf2", "2L Causal Transformer"), ("cayley", "Cayley SO(4) Orth-RNN"), ("dual_se3", "Dual-Quat SE(3) Spinor")):
        rs = [run_test1_imu(k, imu, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:4.1f}°/{sum(r[1][T][1] for r in rs)/3:5.3f}"
            for T in (8, 32, 64, 128)
        ]
        print(f"{lbl:<26s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>12s} | {cols[1]:>12s} | {cols[2]:>12s} | {cols[3]:>12s}", flush=True)

    print("\n=== TEST 2: Nonlinearly Scrambled 16D Latent Obs + Noise (Zero Raw (w,v), 3 seeds) ===", flush=True)
    nl = NonlinearLatentSensor(seed=77, out_dim=16, noise_std=0.03)
    print(f"{'Model (shared 2L MLP in)':<26s} | {'Params':>6s} | {'1x deg/relP':>12s} | {'4x deg/relP':>12s} | {'8x deg/relP':>12s} | {'16x deg/relP':>12s}", flush=True)
    print("-" * 94, flush=True)
    for k, lbl in (("gru", "GRU"), ("tf2", "2L Causal Transformer"), ("cayley", "Cayley SO(4) Orth-RNN"), ("dual_se3", "Dual-Quat SE(3) Spinor")):
        rs = [run_test2_nonlinear(k, nl, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:4.1f}°/{sum(r[1][T][1] for r in rs)/3:5.3f}"
            for T in (8, 32, 64, 128)
        ]
        print(f"{lbl:<26s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>12s} | {cols[1]:>12s} | {cols[2]:>12s} | {cols[3]:>12s}", flush=True)

    print("\n=== TEST 3: ONE Unified 3-Geometry Model on SE(3) + S_4 + 4 Static Facts (3 seeds, T=12 -> 4x/8x) ===", flush=True)
    print(f"{'Model (1 core -> 3 tasks)':<26s} | {'Params':>6s} | {'4x (deg/relP | S4 | Fact)':>27s} | {'8x (deg/relP | S4 | Fact)':>27s}", flush=True)
    print("-" * 96, flush=True)
    for k, lbl in (("gru", "GRU"), ("tf2", "2L Causal Transformer"), ("tri_geo", "3-Geo (HH||SE3||Mat2D)")):
        rs = [run_test3_unified(k, s) for s in seeds]
        cols = []
        for T in (48, 96):
            dm = sum(r[1][T][0] for r in rs) / 3
            pm = sum(r[1][T][1] for r in rs) / 3
            sm = sum(r[1][T][2] for r in rs) / 3
            fm = sum(r[1][T][3] for r in rs) / 3
            cols.append(f"{dm:5.1f}°/{pm:4.2f} | {sm:4.1f}% | {fm:4.1f}%")
        print(f"{lbl:<26s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>27s} | {cols[1]:>27s}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

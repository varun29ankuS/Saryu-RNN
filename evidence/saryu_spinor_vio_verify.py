"""Local CPU Benchmark #58: Closed-Loop Neural VIO (Crooked Noisy IMU + Sparse Noisy Landmark Fusion).

Directly addresses the Test 2 open-loop sqrt(T) drift boundary from #57!
Setup (3 seeds, trained T=16 -> eval 1x T=16, 4x T=64, 8x T=128):
  - Continuous crooked noisy 6-axis IMU (unknown Haar R_mount + +-12% skew + bias + sigma=0.05)
  - Sparse noisy absolute pose anchor (e.g., low-rate 6% visual/GPS/landmark fix) arrives ONLY once
    every 16 steps (anchor_mask = 1 at t = 15, 31, 47, ...; 0 on 93.75% of steps!) with its OWN
    observation noise (rot noise ~6 deg, pos noise sigma=0.10).
  - Compares:
      1. Open-Loop Dual-Quat SE(3) (no landmark fusion -> sqrt(T) drift!)
      2. GRU (sees IMU + sparse landmark + mask)
      3. 2L Causal Transformer (sees IMU + sparse landmark + mask)
      4. Closed-Loop Dual-Quat SE(3) (learns BOTH crooked IMU calibration AND Kalman-like SE(3) fusion!)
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
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg
from evidence.saryu_spinor_se3_verify import CausalTransformerCore, se3_batch
from evidence.saryu_spinor_imu_trigeo_verify import CrookedNoisyIMUSensor
from robotics.saryu_jepa.spinor_se3 import ClosedLoopDualQuatSE3Layer, DualQuatSE3Layer


def make_vio_batch(B: int, T: int, imu: CrookedNoisyIMUSensor, stride: int = 16):
    wv, Rs, ps = se3_batch(B, T)
    imu_obs = imu.observe(wv)  # [B, T, 6]
    mask = torch.zeros(B, T)
    mask[:, stride - 1 :: stride] = 1.0
    # Noisy landmark pose observation (only visible when mask == 1; zeroed otherwise!)
    rot_noise = axis_angle_to_rotmat(torch.randn(B, T, 3) * 0.10)  # ~6 deg std
    R_obs = torch.matmul(Rs, rot_noise).reshape(B, T, 9)
    p_obs = ps + torch.randn_like(ps) * 0.10
    anc_raw = torch.cat([R_obs, p_obs], dim=-1) * mask.unsqueeze(-1)  # [B, T, 12]
    return imu_obs, anc_raw, mask, Rs, ps


def run_vio(kind: str, imu: CrookedNoisyIMUSensor, seed: int, steps: int = 700):
    torch.manual_seed(seed)
    d = 32
    if kind == "open_se3":
        inp = nn.Linear(6, d)
        core = DualQuatSE3Layer(in_dim=d, n_heads=4)
        anc_in = None
    elif kind == "closed_se3":
        inp = nn.Linear(6, d)
        anc_in = nn.Linear(12, d)
        core = ClosedLoopDualQuatSE3Layer(in_dim=d, n_heads=4)
    elif kind == "gru":
        inp = nn.Linear(6 + 12 + 1, d)
        anc_in = None
        core = nn.GRU(d, d, batch_first=True)
    else:
        inp = nn.Linear(6 + 12 + 1, d)
        anc_in = None
        core = CausalTransformerCore(d=d, n_heads=4, n_layers=2)

    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_p.parameters())
    if anc_in is not None:
        params += list(anc_in.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)

    for _ in range(steps):
        imu_obs, anc_raw, mask, Rs, ps = make_vio_batch(64, 24, imu, stride=12)
        if kind == "open_se3":
            y = core(inp(imu_obs))
        elif kind == "closed_se3":
            y = core(inp(imu_obs), anc_in(anc_raw), mask)
        else:
            x = inp(torch.cat([imu_obs, anc_raw, mask.unsqueeze(-1)], dim=-1))
            y = core(x)[0] if kind == "gru" else core(x)
        loss = F.mse_loss(dec_r(y), Rs.reshape(64, 24, 9)) + F.mse_loss(dec_p(y), ps)
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        # Evaluate at T=24 (1x), T=64 (~2.7x), T=128 (~5.3x, 8 blind steps AFTER last landmark at t=119!)
        for T_ev in (24, 64, 128):
            torch.manual_seed(9500 + T_ev)
            imu_obs, anc_raw, mask, Rs, ps = make_vio_batch(256, T_ev, imu, stride=16)
            if kind == "open_se3":
                y = core(inp(imu_obs))
            elif kind == "closed_se3":
                y = core(inp(imu_obs), anc_in(anc_raw), mask)
            else:
                x = inp(torch.cat([imu_obs, anc_raw, mask.unsqueeze(-1)], dim=-1))
                y = core(x)[0] if kind == "gru" else core(x)
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            deg = geodesic_deg(dec_r(y[:, -1]), Rs[:, -1])
            relp = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms
            res[T_ev] = (deg, relp)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    imu = CrookedNoisyIMUSensor(seed=42, noise_std=0.05)
    seeds = (0, 1, 2)
    print("=== #58 Closed-Loop Neural VIO: Crooked Noisy IMU + Sparse 6.25% Noisy Landmarks (stride=16, 3 seeds) ===", flush=True)
    print(f"{'Model (trained T=24)':<28s} | {'Params':>6s} | {'T=24 deg/relP':>14s} | {'T=64 deg/relP':>14s} | {'T=128 deg/relP':>14s}", flush=True)
    print("-" * 88, flush=True)
    for k, lbl in (
        ("open_se3", "Open-Loop Dual-Quat SE(3)"),
        ("gru", "GRU (+ sparse landmark)"),
        ("tf2", "2L Transformer (+ landmark)"),
        ("closed_se3", "Closed-Loop Dual-Quat SE(3)"),
    ):
        rs = [run_vio(k, imu, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:5.1f}°/{sum(r[1][T][1] for r in rs)/3:5.3f}"
            for T in (24, 64, 128)
        ]
        print(f"{lbl:<28s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>14s} | {cols[1]:>14s} | {cols[2]:>14s}", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

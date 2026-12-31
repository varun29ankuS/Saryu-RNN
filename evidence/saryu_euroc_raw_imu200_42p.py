"""#70 — 42-Parameter DirectGaugeSE23 on Raw 200 Hz Gravity-Coupled EuRoC Hardware IMU.

Head-to-head test of whether 42 parameters (full 6x6 affine gyro/accel calibration + 6 bias,
ZERO warm-start, ZERO GT bias read) beats the 73,040-param CNN+PureHH (#69) on raw 200 Hz
EuRoC `imu0/data.csv` — AND learns an unknown crooked 3D IMU mount + skew from scratch!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.spinor_se3 import quat_to_even_rot9
from evidence.saryu_spinor_verify import geodesic_deg
from evidence.saryu_euroc_audit import haar_so3
from evidence.saryu_euroc_raw_imu200_verify import (
    TRAIN_SEQS,
    TEST_SEQS,
    load_raw_euroc_200hz,
    sample_imu_windows,
    eval_imu_windows,
    se23_integrate_parallel,
    fit_classical_mean_bias,
    eval_open_loop,
    run_se23_ekf,
)


class DirectGaugeSE23(nn.Module):
    """Exactly 42 learned parameters (6x6 calibration matrix + 6 bias) inside exact O(log T)
    parallel SE_2(3) gravity-coupled kinematics. Zero hidden layers, zero warm-start!
    """

    def __init__(self, init_identity: bool = True):
        super().__init__()
        self.cal = nn.Linear(6, 6)  # 6*6 + 6 = 42 parameters!
        with torch.no_grad():
            if init_identity:
                self.cal.weight.copy_(torch.eye(6))
            else:
                nn.init.normal_(self.cal.weight, std=0.1)
            self.cal.bias.zero_()

    def calibrate(self, w_raw: torch.Tensor, a_raw: torch.Tensor):
        out = self.cal(torch.cat([w_raw, a_raw], dim=-1))
        return out[..., :3], out[..., 3:]

    def forward(self, w_raw, a_raw, dt, q0, v0, p0):
        wc, ac = self.calibrate(w_raw, a_raw)
        return se23_integrate_parallel(wc, ac, dt, q0, v0, p0)


def train_42p(train_seqs, steps: int = 500, init_identity: bool = True, M_w=None, M_v=None, seed: int = 0):
    torch.manual_seed(seed)
    model = DirectGaugeSE23(init_identity=init_identity)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2 if not init_identity else 5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        w, a, dt, q0, v0, p0, q_gt, v_gt, p_gt = sample_imu_windows(train_seqs, 32, 200)
        if M_w is not None:
            w = w @ M_w.T
            a = a @ M_v.T
        qp, vp, pp = model(w, a, dt, q0, v0, p0)
        loss = (
            F.mse_loss(quat_to_even_rot9(qp), quat_to_even_rot9(q_gt)) * 10.0
            + F.mse_loss(vp, v_gt)
            + F.mse_loss(pp, p_gt) * 2.0
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    return model


def main():
    t0 = time.time()
    data_root = Path("scratch/euroc_imu_raw/EuRoC-Dataset")
    train_seqs = [load_raw_euroc_200hz(data_root, f) for f in TRAIN_SEQS]
    test_seqs = {f: load_raw_euroc_200hz(data_root, f) for f in TEST_SEQS}
    bw_cl, ba_cl = fit_classical_mean_bias(train_seqs)

    # 1. Standard Raw 200 Hz Hardware IMU (ZERO warm-start, 3 seeds!)
    print("=== #70A: 42-PARAM DirectGaugeSE23 ON RAW 200 Hz EUROC IMU (3 seeds, zero warm-start!) ===", flush=True)
    t_tr = time.time()
    models = [train_42p(train_seqs, steps=500, init_identity=True, seed=s) for s in (0, 1, 2)]
    print(f"Trained 3 seeds of 42-param DirectGaugeSE23 in {time.time()-t_tr:.1f}s ({(time.time()-t_tr)/3:.1f}s/seed) on laptop CPU!", flush=True)

    print(f"\n{'Model (Open-Loop Raw 200 Hz)':<34s} | {'Params':>7s} | {'1.0s (T=200)':>16s} | {'2.0s (T=400)':>16s} | {'5.0s (T=1000)':>16s}", flush=True)
    print("-" * 102, flush=True)
    cl_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(w - bw_cl, a - ba_cl, dt, q0, v0, p0)
    cols_cl = [f"{eval_open_loop(cl_fn, test_seqs, T)[0]:5.2f}° / {eval_open_loop(cl_fn, test_seqs, T)[1]:5.2f}m" for T in (200, 400, 1000)]
    print(f"{'Classical Bias-Calib SE_2(3)':<34s} | {6:>7d} | {cols_cl[0]:>16s} | {cols_cl[1]:>16s} | {cols_cl[2]:>16s}", flush=True)

    cols_42 = []
    for T in (200, 400, 1000):
        rs = [eval_open_loop(m, test_seqs, T) for m in models]
        dm = sum(r[0] for r in rs) / 3
        rm = sum(r[1] for r in rs) / 3
        cols_42.append(f"{dm:5.2f}° / {rm:5.2f}m")
    print(f"{'DirectGaugeSE23 (42p, 3 seeds)':<34s} | {42:>7d} | {cols_42[0]:>16s} | {cols_42[1]:>16s} | {cols_42[2]:>16s}", flush=True)

    # Closed-loop 10.0s (T=2000) with 2 Hz fixes (seed 0)
    m0 = models[0]
    cols_cl10 = []
    for out_p in (0.0, 0.30):
        degs, rmses = [], []
        with torch.no_grad():
            for fi, fname in enumerate(TEST_SEQS):
                w, a, dt, q0, v0, p0, q_gt, _, p_gt = eval_imu_windows(test_seqs[fname], 2000, n_win=16)
                wc, ac = m0.calibrate(w, a)
                qp, pp = run_se23_ekf(wc, ac, dt, q0, v0, p0, q_gt, p_gt, fix_stride=100, outlier_prob=out_p, seed=6900 + fi)
                degs.append(geodesic_deg(quat_to_even_rot9(qp), quat_to_even_rot9(q_gt[:, -1]).view(-1, 3, 3)))
                rmses.append((pp - p_gt[:, -1]).pow(2).sum(-1).sqrt().mean().item())
        cols_cl10.append(f"{sum(degs)/len(degs):5.2f}° / {sum(rmses)/len(rmses):5.2f}m")
    print(f"Closed-loop 10.0s (T=2000, 2Hz fixes): Clean 0% = {cols_cl10[0]} | Corrupted 30% = {cols_cl10[1]}", flush=True)

    # 2. Stress Test: Unknown Crooked 3D Mount + +-8% Skew on Raw 200 Hz Hardware IMU!
    print("\n=== #70B: UNKNOWN CROOKED 3D MOUNT + +-8% SKEW ON RAW 200 Hz HARDWARE IMU (0-init!) ===", flush=True)
    g = torch.Generator().manual_seed(42)
    R_mount = haar_so3(142)
    M_w = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_mount
    M_v = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_mount
    m_crook = train_42p(train_seqs, steps=800, init_identity=False, M_w=M_w, M_v=M_v, seed=0)
    crook_raw_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(w @ M_w.T, a @ M_v.T, dt, q0, v0, p0)
    crook_42_fn = lambda w, a, dt, q0, v0, p0: m_crook(w @ M_w.T, a @ M_v.T, dt, q0, v0, p0)
    print(f"{'Model (Crooked Raw 200 Hz)':<34s} | {'Params':>7s} | {'1.0s (T=200)':>16s} | {'2.0s (T=400)':>16s} | {'5.0s (T=1000)':>16s}", flush=True)
    print("-" * 102, flush=True)
    for lbl, np_c, fn in (("Uncalibrated Crooked Raw SE_2(3)", 0, crook_raw_fn), ("DirectGaugeSE23 (42p, random init)", 42, crook_42_fn)):
        cs = [f"{eval_open_loop(fn, test_seqs, T)[0]:5.2f}° / {eval_open_loop(fn, test_seqs, T)[1]:5.2f}m" for T in (200, 400, 1000)]
        print(f"{lbl:<34s} | {np_c:>7d} | {cs[0]:>16s} | {cs[1]:>16s} | {cs[2]:>16s}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

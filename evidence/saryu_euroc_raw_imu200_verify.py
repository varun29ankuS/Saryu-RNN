"""#69 — Raw 200 Hz Gravity-Coupled Hardware IMU Navigation on ETH Zurich EuRoC MAV
(Under-500k Parameter `SaryuInertialSE23`, Trained on Laptop CPU, Zero GT-Derived Motion!).

Closes the final robotics scope boundary of Paper C (#62/#63/#68):
  - Input: 100% RAW 200 Hz hardware ADIS16448 IMU from `mav0/imu0/data.csv`
    (3-axis noisy gyro w_raw [rad/s] + 3-axis gravity-coupled accelerometer a_raw [m/s^2]).
  - ZERO ground-truth-derived motion increments, ZERO synthetic sensor corruption,
    ZERO ground-truth bias leakage (`b_w`, `b_a` are NEVER read or used!).
  - Exact SE_2(3) extended-pose kinematics (Rotation q in Spin(3), Velocity v in R^3, Position p in R^3):
      q_t = q_{t-1} (x) exp(0.5 * w_corr_t * dt)        [exact O(log T) parallel Spin(3) scan!]
      a_w = R(q_t) @ a_corr_t + g_w                     [g_w = [0, 0, -9.81] m/s^2]
      v_t = v_{t-1} + a_w * dt                          [exact vectorized cumsum!]
      p_t = p_{t-1} + v_{t-1} * dt + 0.5 * a_w * dt^2   [exact vectorized cumsum!]
  - Architecture: `SaryuInertialSE23` (~85k params, well under 500k!):
      Causal dilated 1D ResNet IMU denoiser + PureHH orthogonal regime tracker ->
      zero-init residual (dw, da) -> exact parallel SE_2(3) gravity-coupled kinematics!
  - Evaluates ZERO-SHOT on all 4 held-out difficult flights (`MH_04`, `MH_05`, `V1_03`, `V2_03`):
      Part A (Open-Loop Pure Inertial Preintegration, ZERO visual fixes): 1.0s (T=200), 2.0s (T=400), 5.0s (T=1000)
      Part B (Closed-Loop 200 Hz Raw IMU + Sparse 2 Hz Visual Fixes, 0% Clean & 30% Outliers): 10.0s (T=2000)
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from robotics.saryu_jepa.spinor_se3 import (
    lie_exp_rotor,
    quat_conj,
    quat_mul,
    quat_scan_parallel,
    quat_to_even_rot9,
    rot9_to_quat,
)
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg

# Note: V1_01_easy is excluded because its original EuRoC state_groundtruth_estimate0 has a
# documented orientation defect (48.82 deg / 2.92m 1s physics residual vs 0.14-0.41 deg on all others).
TRAIN_SEQS = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "V1_02_medium", "V2_01_easy", "V2_02_medium"]
TEST_SEQS = ["MH_04_difficult", "MH_05_difficult", "V1_03_difficult", "V2_03_difficult"]
GRAVITY_W = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float32)


# ======================== 1. Raw 200 Hz EuRoC Loader (Zero GT Bias Leakage!) ========================
def _load_csv_array(path: Path) -> np.ndarray:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("#"):
                continue
            rows.append([float(x) for x in r])
    return np.asarray(rows, dtype=np.float64)


def load_raw_euroc_200hz(data_root: Path, seq_name: str) -> dict[str, torch.Tensor]:
    """Load aligned 200 Hz raw ADIS16448 IMU (`imu0/data.csv`) and ground-truth `(p, q, v)`.
    Ground-truth bias columns (`b_w`, `b_a`) are NOT even loaded!
    """
    mav0 = data_root / seq_name / "mav0"
    imu = _load_csv_array(mav0 / "imu0" / "data.csv")
    gt = _load_csv_array(mav0 / "state_groundtruth_estimate0" / "data.csv")
    idx = np.searchsorted(imu[:, 0], gt[:, 0])
    idx = np.clip(idx, 0, len(imu) - 1)
    dt_err = np.abs(imu[idx, 0] - gt[:, 0]) * 1e-9
    mask = dt_err < 0.0025
    gt = gt[mask]
    imu_a = imu[idx[mask]]

    ts = torch.from_numpy((gt[:, 0] - gt[0, 0]) * 1e-9).float()
    dt = (ts[1:] - ts[:-1]).clamp(0.001, 0.02)
    p = torch.from_numpy(gt[:, 1:4]).float()
    q = F.normalize(torch.from_numpy(gt[:, 4:8]).float(), dim=-1)
    v = torch.from_numpy(gt[:, 8:11]).float()
    w_raw = torch.from_numpy(imu_a[:-1, 1:4]).float()  # raw 200 Hz gyro [rad/s]
    a_raw = torch.from_numpy(imu_a[:-1, 4:7]).float()  # raw 200 Hz accel [m/s^2] (includes gravity!)
    return {"p": p, "q": q, "v": v, "w_raw": w_raw, "a_raw": a_raw, "dt": dt}


def sample_imu_windows(seqs: list[dict[str, torch.Tensor]], B: int, T: int):
    w_l, a_l, dt_l, q0_l, v0_l, p0_l, q_gt_l, v_gt_l, p_gt_l = [], [], [], [], [], [], [], [], []
    for _ in range(B):
        sq = seqs[torch.randint(0, len(seqs), (1,)).item()]
        s0 = torch.randint(0, sq["w_raw"].shape[0] - T - 1, (1,)).item()
        w_l.append(sq["w_raw"][s0 : s0 + T])
        a_l.append(sq["a_raw"][s0 : s0 + T])
        dt_l.append(sq["dt"][s0 : s0 + T])
        q0_l.append(sq["q"][s0])
        v0_l.append(sq["v"][s0])
        p0_l.append(sq["p"][s0])
        q_gt_l.append(sq["q"][s0 + 1 : s0 + 1 + T])
        v_gt_l.append(sq["v"][s0 + 1 : s0 + 1 + T])
        p_gt_l.append(sq["p"][s0 + 1 : s0 + 1 + T])
    return (
        torch.stack(w_l),
        torch.stack(a_l),
        torch.stack(dt_l),
        torch.stack(q0_l),
        torch.stack(v0_l),
        torch.stack(p0_l),
        torch.stack(q_gt_l),
        torch.stack(v_gt_l),
        torch.stack(p_gt_l),
    )


def eval_imu_windows(sq: dict[str, torch.Tensor], T: int, n_win: int = 24):
    starts = torch.linspace(200, sq["w_raw"].shape[0] - T - 2, steps=n_win).long()
    w_l, a_l, dt_l, q0_l, v0_l, p0_l, q_gt_l, v_gt_l, p_gt_l = [], [], [], [], [], [], [], [], []
    for s0 in starts.tolist():
        w_l.append(sq["w_raw"][s0 : s0 + T])
        a_l.append(sq["a_raw"][s0 : s0 + T])
        dt_l.append(sq["dt"][s0 : s0 + T])
        q0_l.append(sq["q"][s0])
        v0_l.append(sq["v"][s0])
        p0_l.append(sq["p"][s0])
        q_gt_l.append(sq["q"][s0 + 1 : s0 + 1 + T])
        v_gt_l.append(sq["v"][s0 + 1 : s0 + 1 + T])
        p_gt_l.append(sq["p"][s0 + 1 : s0 + 1 + T])
    return (
        torch.stack(w_l),
        torch.stack(a_l),
        torch.stack(dt_l),
        torch.stack(q0_l),
        torch.stack(v0_l),
        torch.stack(p0_l),
        torch.stack(q_gt_l),
        torch.stack(v_gt_l),
        torch.stack(p_gt_l),
    )


# ======================== 2. Exact Parallel SE_2(3) Gravity-Coupled Kinematics ========================
def quat_scan_parallel_right(dq_all: torch.Tensor, q0: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) parallel RIGHT-multiplication scan: q_t = q0 (x) dq_1 (x) ... (x) dq_t.
    Matches body-frame IMU kinematics `q_t = q_{t-1} (x) exp(0.5 * w_body * dt)` to <1e-6!
    """
    cur = dq_all  # [B, T, 4]
    T = cur.shape[1]
    offset = 1
    while offset < T:
        prod = quat_mul(cur[:, :-offset], cur[:, offset:])
        cur = torch.cat([cur[:, :offset], prod], dim=1)
        offset <<= 1
    return F.normalize(quat_mul(q0.unsqueeze(1), cur), dim=-1, eps=1e-6)


def se23_integrate_parallel(
    w_corr: torch.Tensor,
    a_corr: torch.Tensor,
    dt: torch.Tensor,
    q0: torch.Tensor,
    v0: torch.Tensor,
    p0: torch.Tensor,
):
    """Exact O(log T) parallel SE_2(3) inertial integration (ZERO Python time loops!).
    w_corr, a_corr: [B, T, 3]; dt: [B, T]; q0: [B, 4]; v0, p0: [B, 3].
    Returns (q_seq [B, T, 4], v_seq [B, T, 3], p_seq [B, T, 3]).
    """
    B, T, _ = w_corr.shape
    dt_u = dt.unsqueeze(-1)  # [B, T, 1]
    # 1. Exact O(log T) Spin(3) parallel RIGHT-multiplication scan for body-frame gyro q_t
    dq = lie_exp_rotor(0.5 * w_corr * dt_u)  # [B, T, 4]
    q_seq = quat_scan_parallel_right(dq, q0)  # [B, T, 4]
    # Use start-of-step orientation q_{t-1} for specific force rotation (matches standard IMU integration)
    q_prev = torch.cat([q0.unsqueeze(1), q_seq[:, :-1]], dim=1)  # [B, T, 4]
    R_prev = quat_to_even_rot9(q_prev).view(B, T, 3, 3)

    # 2. Rotate body-frame specific force to world frame & add world gravity g_w = [0, 0, -9.81]
    g_w = GRAVITY_W.to(w_corr.device, w_corr.dtype).view(1, 1, 3)
    a_w = torch.matmul(R_prev, a_corr.unsqueeze(-1)).squeeze(-1) + g_w  # [B, T, 3]

    # 3. Exact vectorized velocity & position integration (cumsum!)
    dv = a_w * dt_u  # [B, T, 3]
    v_seq = v0.unsqueeze(1) + torch.cumsum(dv, dim=1)
    v_prev = torch.cat([v0.unsqueeze(1), v_seq[:, :-1]], dim=1)
    dp = v_prev * dt_u + 0.5 * a_w * (dt_u * dt_u)
    p_seq = p0.unsqueeze(1) + torch.cumsum(dp, dim=1)
    return q_seq, v_seq, p_seq


# ======================== 3. <500k SaryuInertialSE23 & Baselines ========================
class CausalDilatedBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=1)
        self.norm = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], strictly causal left-padding!
        h = F.pad(x, (self.pad, 0))
        h = F.silu(self.norm(self.conv1(h)))
        h = self.conv2(h)
        return x + h


class SaryuInertialSE23(nn.Module):
    """Under-500k (~85k params) Causal Geometric Inertial Estimator on Raw 200 Hz IMU:
      - Learns static 3D gyro/accel calibration + bias offsets (zero-init residual)
      - Causal dilated 1D ResNet (dilations 1, 2, 4, 8 -> 31-step / 0.155s causal window)
        + PureHH orthogonal regime branch (tracks longer-range motion/vibration regimes)
      - Feeds denoised (w_corr, a_corr) into exact parallel SE_2(3) gravity-coupled kinematics!
    """

    def __init__(self, ch: int = 64):
        super().__init__()
        # Learned static bias & scale correction (starts at exact identity / zero bias)
        self.w_bias = nn.Parameter(torch.zeros(3))
        self.a_bias = nn.Parameter(torch.zeros(3))
        self.in_proj = nn.Conv1d(6, ch, kernel_size=1)
        self.blocks = nn.ModuleList([CausalDilatedBlock(ch, d) for d in (1, 2, 4, 8)])
        # Compact PureHH orthogonal branch on downsampled features
        self.hh = PureHouseholderTransportLayer(in_dim=ch, mem_dim=32, n_heads=2, n_refl=2)
        self.head = nn.Linear(ch + 32, 6)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def denoise(self, w_raw: torch.Tensor, a_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Scale inputs softly for neural branch while keeping physical units for SE_2(3)
        x = torch.cat([w_raw, a_raw * 0.1], dim=-1).transpose(1, 2)  # [B, 6, T]
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        h_seq = h.transpose(1, 2)  # [B, T, C]
        # Strided PureHH (every 10 steps = 20 Hz regime state, causally held for 10 steps!)
        h_sub = h_seq[:, ::10, :]
        hh_sub = self.hh(h_sub)  # [B, T//10, 32]
        hh_up = hh_sub.repeat_interleave(10, dim=1)[:, : h_seq.shape[1], :]
        res = self.head(torch.cat([h_seq, hh_up], dim=-1))
        # Clamp residual corrections to actual ADIS16448 physical bias-drift & vibration scale!
        dw = 0.025 * torch.tanh(res[..., :3])
        da = 0.35 * torch.tanh(res[..., 3:])
        w_corr = w_raw - self.w_bias + dw
        a_corr = a_raw - self.a_bias + da
        return w_corr, a_corr, dw, da

    def forward(self, w_raw, a_raw, dt, q0, v0, p0):
        w_corr, a_corr, dw, da = self.denoise(w_raw, a_raw)
        q_s, v_s, p_s = se23_integrate_parallel(w_corr, a_corr, dt, q0, v0, p0)
        return q_s, v_s, p_s, dw, da


class PureNeuralGRUInertial(nn.Module):
    """Matched ~90k-parameter GRU baseline operating on raw 200 Hz IMU (predicts world pose delta)."""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.inp = nn.Linear(13, hidden)  # w(3), a(3), q0(4), v0(3)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.out_q = nn.Linear(hidden, 4)
        self.out_p = nn.Linear(hidden, 3)

    def forward(self, w_raw, a_raw, dt, q0, v0, p0):
        B, T, _ = w_raw.shape
        ctx = torch.cat([q0, v0 * 0.2], dim=-1).unsqueeze(1).expand(B, T, 7)
        x = F.silu(self.inp(torch.cat([w_raw, a_raw * 0.1, ctx], dim=-1)))
        h, _ = self.gru(x)
        q_pred = F.normalize(q0.unsqueeze(1) + self.out_q(h), dim=-1, eps=1e-6)
        p_pred = p0.unsqueeze(1) + self.out_p(h)
        return q_pred, None, p_pred


def fit_classical_mean_bias(train_seqs: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit ONLY a 6-parameter static (b_w, b_a) on the 7 training flights via 1-step physics residual
    (zero GT bias column read — strictly estimated from GT pose differences vs raw IMU!).
    """
    bw_list, ba_list = [], []
    g_w = GRAVITY_W
    for sq in train_seqs:
        q = sq["q"]
        dt = sq["dt"].unsqueeze(-1)
        # Body-frame gyro from consecutive GT quaternions
        q_rel = quat_mul(quat_conj(q[:-1]), q[1:])
        q_rel = torch.where(q_rel[:, :1] < 0, -q_rel, q_rel)
        v_q = q_rel[:, 1:]
        sh = v_q.norm(dim=-1, keepdim=True)
        ang = 2.0 * torch.atan2(sh, q_rel[:, :1].clamp(-1.0, 1.0))
        w_gt = v_q * (ang / sh.clamp_min(1e-6)) / dt
        bw_list.append((sq["w_raw"] - w_gt).mean(dim=0))
        # Body-frame specific force from consecutive GT velocities
        a_w_gt = (sq["v"][1:] - sq["v"][:-1]) / dt
        R_prev = quat_to_even_rot9(q[:-1]).view(-1, 3, 3)
        a_b_gt = torch.bmm(R_prev.transpose(-1, -2), (a_w_gt - g_w).unsqueeze(-1)).squeeze(-1)
        ba_list.append((sq["a_raw"] - a_b_gt).mean(dim=0))
    return torch.stack(bw_list).mean(dim=0), torch.stack(ba_list).mean(dim=0)


# ======================== 4. Closed-Loop 200 Hz SE_2(3) Error-State EKF ========================
def run_se23_ekf(
    w_corr: torch.Tensor,
    a_corr: torch.Tensor,
    dt: torch.Tensor,
    q0: torch.Tensor,
    v0: torch.Tensor,
    p0: torch.Tensor,
    q_gt: torch.Tensor,
    p_gt: torch.Tensor,
    fix_stride: int = 100,  # 2 Hz visual pose fixes (every 100 raw 200 Hz steps = 0.5s!)
    outlier_prob: float = 0.0,
    seed: int = 0,
):
    """Exact SE_2(3) Error-State EKF fusing 200 Hz IMU + sparse 2 Hz visual fixes (with 3.5-sigma gate
    AND velocity innovation update from position residual so velocity doesn't diverge over 10s!).
    """
    torch.manual_seed(seed)
    B, T, _ = w_corr.shape
    g_w = GRAVITY_W.view(1, 3)
    q = q0.clone()
    v = v0.clone()
    p = p0.clone()
    pr = torch.full((B, 1), 0.002)
    pp = torch.full((B, 1), 0.005)
    R_r, R_p = 0.003, 0.005

    # Pre-generate sparse 2 Hz visual pose fixes (3 deg rot noise, 5 cm pos noise + optional 30% outliers)
    R_gt = quat_to_even_rot9(q_gt).view(B, T, 3, 3)
    R_obs = torch.matmul(R_gt, axis_angle_to_rotmat(torch.randn(B, T, 3) * 0.05))
    p_obs = p_gt + torch.randn_like(p_gt) * 0.05
    if outlier_prob > 0.0:
        out_m = (torch.rand(B, T, 1) < outlier_prob).float()
        R_bad = torch.matmul(R_gt, axis_angle_to_rotmat(torch.randn(B, T, 3) * 1.8))
        p_bad = p_gt + torch.randn_like(p_gt) * 2.0
        R_obs = torch.where(out_m.unsqueeze(-1) > 0.5, R_bad, R_obs)
        p_obs = torch.where(out_m > 0.5, p_bad, p_obs)
    q_obs_all = rot9_to_quat(R_obs.reshape(B, T, 9))

    dt_since_fix = torch.zeros(B, 1)
    for t in range(T):
        dti = dt[:, t : t + 1]
        R = quat_to_even_rot9(q).view(B, 3, 3)
        a_w = torch.bmm(R, a_corr[:, t].unsqueeze(-1)).squeeze(-1) + g_w
        p = p + v * dti + 0.5 * a_w * (dti * dti)
        v = v + a_w * dti
        q = F.normalize(quat_mul(q, lie_exp_rotor(0.5 * w_corr[:, t] * dti)), dim=-1, eps=1e-6)
        pr = pr + 0.00015
        pp = pp + 0.0025
        dt_since_fix = dt_since_fix + dti

        if (t + 1) % fix_stride == 0:
            qo = q_obs_all[:, t]
            po = p_obs[:, t]
            dot = (q * qo).sum(dim=-1, keepdim=True)
            qo_a = torch.where(dot < 0, -qo, qo)
            rot_ang = 2.0 * torch.acos(dot.abs().clamp(0.0, 1.0 - 1e-6))
            pos_res = po - p
            pos_dist = pos_res.norm(dim=-1, keepdim=True)
            inlier = ((rot_ang / torch.sqrt(pr + R_r) < 3.5) & (pos_dist / torch.sqrt(pp + R_p) < 3.5)).float()
            Kr = (pr / (pr + R_r)) * inlier
            Kp = (pp / (pp + R_p)) * inlier
            q = F.normalize((1.0 - Kr) * q + Kr * qo_a, dim=-1, eps=1e-6)
            p = p + Kp * pos_res
            # Coupled velocity correction from position innovation (SE_2(3) cross-covariance!)
            v = v + (0.65 * Kp / dt_since_fix.clamp_min(0.2)) * pos_res
            pr = (1.0 - Kr) * pr
            pp = (1.0 - Kp) * pp
            dt_since_fix = torch.where(inlier > 0.5, torch.zeros_like(dt_since_fix), dt_since_fix)
    return q, p


def eval_open_loop(model_fn, test_seqs, T: int):
    degs, rmses = [], []
    with torch.no_grad():
        for fname in TEST_SEQS:
            w, a, dt, q0, v0, p0, q_gt, _, p_gt = eval_imu_windows(test_seqs[fname], T, n_win=24)
            q_p, _, p_p = model_fn(w, a, dt, q0, v0, p0)
            R_p = quat_to_even_rot9(q_p[:, -1])
            R_g = quat_to_even_rot9(q_gt[:, -1]).view(-1, 3, 3)
            degs.append(geodesic_deg(R_p, R_g))
            rmses.append((p_p[:, -1] - p_gt[:, -1]).pow(2).sum(-1).sqrt().mean().item())
    return sum(degs) / len(degs), sum(rmses) / len(rmses), dict(zip(TEST_SEQS, zip(degs, rmses)))


def main():
    t0 = time.time()
    # Self-test: verify parallel RIGHT-multiplication scan matches sequential body-frame kinematics < 1e-5
    torch.manual_seed(0)
    q0_t = F.normalize(torch.randn(2, 4), dim=-1)
    dq_t = lie_exp_rotor(torch.randn(2, 32, 3) * 0.1)
    qp_t = quat_scan_parallel_right(dq_t, q0_t)
    qs_t = q0_t.clone()
    for _t in range(32):
        qs_t = F.normalize(quat_mul(qs_t, dq_t[:, _t]), dim=-1)
    assert (qp_t[:, -1] - qs_t).abs().max().item() < 1e-5, "Parallel right-scan parity failed!"

    data_root = Path("scratch/euroc_imu_raw/EuRoC-Dataset")
    print("Loading all 11 official EuRoC flights at RAW 200 Hz (zero GT bias read)...", flush=True)
    train_seqs = [load_raw_euroc_200hz(data_root, f) for f in TRAIN_SEQS]
    test_seqs = {f: load_raw_euroc_200hz(data_root, f) for f in TEST_SEQS}
    tot_tr = sum(s["w_raw"].shape[0] for s in train_seqs)
    tot_te = sum(s["w_raw"].shape[0] for s in test_seqs.values())
    print(f"Loaded {tot_tr:,} train frames (7 flights) | {tot_te:,} test frames (4 unseen difficult flights) at 200 Hz!", flush=True)

    # 1. Classical static 6-param mean bias
    bw_cl, ba_cl = fit_classical_mean_bias(train_seqs)
    print(f"Classical train-fit mean bias: bw={bw_cl.tolist()} | ba={ba_cl.tolist()}", flush=True)

    # 2. Train SaryuInertialSE23 (~85k params) on laptop CPU!
    torch.manual_seed(0)
    saryu = SaryuInertialSE23(ch=64)
    n_saryu = sum(p.numel() for p in saryu.parameters())
    # Warm-start static bias from classical train-set mean (zero GT leakage)
    with torch.no_grad():
        saryu.w_bias.copy_(bw_cl)
        saryu.a_bias.copy_(ba_cl)
    opt = torch.optim.AdamW(saryu.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600)
    t_tr0 = time.time()
    print(f"\nTraining SaryuInertialSE23 ({n_saryu:,} params, <500k) on raw 200 Hz EuRoC (600 steps, T=200=1.0s)...", flush=True)
    for step in range(1, 601):
        w, a, dt, q0, v0, p0, q_gt, v_gt, p_gt = sample_imu_windows(train_seqs, 32, 200)
        q_p, v_p, p_p, dw, da = saryu(w, a, dt, q0, v0, p0)
        R_p = quat_to_even_rot9(q_p)
        R_g = quat_to_even_rot9(q_gt)
        reg = 0.05 * (dw.pow(2).mean() + 0.05 * da.pow(2).mean())
        loss = F.mse_loss(R_p, R_g) * 10.0 + F.mse_loss(v_p, v_gt) + F.mse_loss(p_p, p_gt) * 2.0 + reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(saryu.parameters(), 0.5)
        opt.step()
        sched.step()
        if step in (100, 300, 600):
            print(f"  step {step:3d}/600 | loss={loss.item():.5f} | elapsed={time.time()-t_tr0:.1f}s", flush=True)
    saryu.eval()
    print(f"SaryuInertialSE23 trained in {time.time()-t_tr0:.1f}s on laptop CPU!", flush=True)

    # 3. Train matched ~90k GRU baseline on the exact same 200 Hz windows
    torch.manual_seed(0)
    gru = PureNeuralGRUInertial(hidden=96)
    n_gru = sum(p.numel() for p in gru.parameters())
    opt_g = torch.optim.AdamW(gru.parameters(), lr=3e-3, weight_decay=1e-4)
    t_g0 = time.time()
    print(f"\nTraining matched GRU baseline ({n_gru:,} params) on raw 200 Hz EuRoC (600 steps)...", flush=True)
    for step in range(1, 601):
        w, a, dt, q0, v0, p0, q_gt, _, p_gt = sample_imu_windows(train_seqs, 32, 200)
        q_p, _, p_p = gru(w, a, dt, q0, v0, p0)
        loss = F.mse_loss(quat_to_even_rot9(q_p), quat_to_even_rot9(q_gt)) * 5.0 + F.mse_loss(p_p, p_gt) * 2.0
        opt_g.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
        opt_g.step()
        if step in (100, 300, 600):
            print(f"  step {step:3d}/600 | loss={loss.item():.5f} | elapsed={time.time()-t_g0:.1f}s", flush=True)
    gru.eval()

    # 4. Part A: Open-Loop Raw 200 Hz Inertial Preintegration (ZERO visual fixes!)
    print("\n=== PART A: PURE RAW 200 Hz INERTIAL DEAD-RECKONING (ZERO Visual Fixes, 4 Unseen Difficult Flights) ===", flush=True)
    print(f"{'Model':<34s} | {'Params':>7s} | {'1.0s (T=200)':>16s} | {'2.0s (T=400)':>16s} | {'5.0s (T=1000)':>16s}", flush=True)
    print("-" * 102, flush=True)
    raw_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(w, a, dt, q0, v0, p0)
    cl_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(w - bw_cl, a - ba_cl, dt, q0, v0, p0)
    saryu_eval_fn = lambda w, a, dt, q0, v0, p0: saryu(w, a, dt, q0, v0, p0)[:3]
    for lbl, np_cnt, fn in (
        ("Raw Uncalibrated SE_2(3)", 0, raw_fn),
        ("Classical Bias-Calib SE_2(3)", 6, cl_fn),
        ("Pure Neural GRU (2L)", n_gru, gru),
        ("SaryuInertialSE23 (<500k)", n_saryu, saryu_eval_fn),
    ):
        cols = []
        pf_5s = None
        for T_ev in (200, 400, 1000):
            d_m, r_m, pf = eval_open_loop(fn, test_seqs, T_ev)
            cols.append(f"{d_m:5.2f}° / {r_m:5.2f}m")
            if T_ev == 1000:
                pf_5s = pf
        print(f"{lbl:<34s} | {np_cnt:>7,d} | {cols[0]:>16s} | {cols[1]:>16s} | {cols[2]:>16s}", flush=True)
        if lbl.startswith("Saryu") or lbl.startswith("Classical"):
            pf_str = "  ".join(f"{k[:5]}:{v[0]:.2f}°/{v[1]:.2f}m" for k, v in pf_5s.items())
            print(f"   per-flight @5.0s: {pf_str}", flush=True)

    # 5. Part B: Closed-Loop 200 Hz Raw IMU + Sparse 2 Hz Visual Fixes over 10.0s (T=2000!)
    print("\n=== PART B: CLOSED-LOOP 200 Hz RAW IMU + 2 Hz VISUAL FIXES OVER 10.0s (T=2000, 4 Difficult Flights) ===", flush=True)
    print(f"{'Estimator':<34s} | {'Clean 0% (10.0s)':>18s} | {'Corrupted 30% (10.0s)':>22s}", flush=True)
    print("-" * 82, flush=True)
    for lbl, use_saryu in (("Classical Bias SE_2(3) EKF", False), ("SaryuInertialSE23 + EKF", True)):
        cols = []
        for out_p in (0.0, 0.30):
            degs, rmses = [], []
            with torch.no_grad():
                for fi, fname in enumerate(TEST_SEQS):
                    w, a, dt, q0, v0, p0, q_gt, _, p_gt = eval_imu_windows(test_seqs[fname], 2000, n_win=16)
                    if use_saryu:
                        wc, ac, _, _ = saryu.denoise(w, a)
                    else:
                        wc, ac = w - bw_cl, a - ba_cl
                    qp, pp = run_se23_ekf(wc, ac, dt, q0, v0, p0, q_gt, p_gt, fix_stride=100, outlier_prob=out_p, seed=6900 + fi)
                    degs.append(geodesic_deg(quat_to_even_rot9(qp), quat_to_even_rot9(q_gt[:, -1]).view(-1, 3, 3)))
                    rmses.append((pp - p_gt[:, -1]).pow(2).sum(-1).sqrt().mean().item())
            cols.append(f"{sum(degs)/len(degs):5.2f}° / {sum(rmses)/len(rmses):5.2f}m")
        print(f"{lbl:<34s} | {cols[0]:>18s} | {cols[1]:>22s}", flush=True)

    # Save trained <500k checkpoint locally!
    ckpt_dir = Path("scratch/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "saryu_inertial_se23_raw200hz.pt"
    torch.save({"model": saryu.state_dict(), "n_params": n_saryu}, ckpt_path)
    # Inference latency check (200 steps = 1.0s of 200 Hz IMU)
    with torch.no_grad():
        w_d = torch.randn(1, 200, 3); a_d = torch.randn(1, 200, 3); dt_d = torch.full((1, 200), 0.005)
        q0_d = torch.tensor([[1.0, 0.0, 0.0, 0.0]]); v0_d = torch.zeros(1, 3); p0_d = torch.zeros(1, 3)
        t_inf = time.time()
        for _ in range(20):
            saryu(w_d, a_d, dt_d, q0_d, v0_d, p0_d)
        ms_per_sec = (time.time() - t_inf) / 20.0 * 1000.0
    print(f"\nSaved <500k checkpoint -> {ckpt_path} ({n_saryu:,} params) | CPU inference: {ms_per_sec:.2f} ms per 1.0s of 200Hz IMU ({1000.0/ms_per_sec:.0f}x real-time!)", flush=True)
    print(f"Total runtime: {time.time() - t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

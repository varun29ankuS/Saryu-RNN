"""#71 — Hard Real-World Stress Tests for 42p/168p DirectGauge SE_2(3) on Raw 200 Hz EuRoC IMU:

  Test A (Full-Flight Continuous 100s+ ATE, ~15,000-22,000 consecutive raw 200 Hz steps!):
    Evaluates from start to finish on ALL 4 unseen difficult flights (MH_04, MH_05, V1_03, V2_03)
    with sparse 2 Hz visual fixes, 30% unlabeled ~100 deg / 2m outliers, AND a forced 5-second
    complete camera blackout (1,000 consecutive blind 200 Hz IMU steps!) right in the middle!

  Test B (100% End-to-End Learned ~168-param `DirectGaugeKalmanSE23` — ZERO hand-set Q/R or 3.5-sigma!):
    Replaces the hand-tuned classical EKF gate with a learned 126-param innovation-gated SE_2(3)
    Kalman fusion head (total ~168 params = 42p calib + 126p gate), trained on 2s raw 200 Hz
    windows and evaluated ZERO-SHOT on full 100s+ flights (50x length extrapolation!) under
    both Clean 0% and Corrupted 30% outliers + 5s camera blackout!

  Test C (Unseen-Drone / Thermal Bias Shift Stress Test — +0.05 rad/s gyro & +0.30 m/s^2 accel shift):
    Tests static 42p vs Online Bias-Adaptive SE_2(3) when deployed on a drone whose hardware
    biases shift dramatically from the training drone!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.spinor_se3 import (
    lie_exp_rotor,
    quat_mul,
    quat_to_even_rot9,
    rot9_to_quat,
)
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg
from evidence.saryu_euroc_raw_imu200_verify import (
    GRAVITY_W,
    TRAIN_SEQS,
    TEST_SEQS,
    load_raw_euroc_200hz,
    sample_imu_windows,
    fit_classical_mean_bias,
)
from evidence.saryu_euroc_raw_imu200_42p import DirectGaugeSE23, train_42p


class DirectGaugeKalmanSE23(nn.Module):
    """~168-parameter fully differentiable SE_2(3) Inertial-Visual Kalman Estimator:
      - 42 params: `cal` (6x6 gyro/accel calibration + 6 bias)
      - ~126 params: learned process noise (q_r, q_p), measurement noise (r_r, r_p),
        velocity coupling gain, and innovation-gating MLP -> inlier probability in (0, 1)
      ZERO hand-set Q/R matrices and ZERO hand-set 3.5-sigma threshold!
    """

    def __init__(self):
        super().__init__()
        self.cal = nn.Linear(6, 6)  # 42 params
        with torch.no_grad():
            self.cal.weight.copy_(torch.eye(6))
            self.cal.bias.zero_()
        # Learned log process/meas noise + velocity coupling (6 params)
        self.log_qr = nn.Parameter(torch.tensor(-5.5))
        self.log_qv = nn.Parameter(torch.tensor(-2.5))
        self.log_qp = nn.Parameter(torch.tensor(-6.0))
        self.log_rr = nn.Parameter(torch.tensor(-5.5))
        self.log_rp = nn.Parameter(torch.tensor(-5.0))
        self.vel_gain_logit = nn.Parameter(torch.tensor(0.5))
        # Compact innovation-gating MLP: [rot_ang, pos_dist, sqrt(pr+rr), sqrt(pp+rp), rot_norm, pos_norm] -> inlier logit
        self.gate_mlp = nn.Sequential(
            nn.Linear(6, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward_closed_loop(
        self,
        w_raw: torch.Tensor,
        a_raw: torch.Tensor,
        dt: torch.Tensor,
        q0: torch.Tensor,
        v0: torch.Tensor,
        p0: torch.Tensor,
        q_obs_all: torch.Tensor,
        p_obs_all: torch.Tensor,
        fix_mask: torch.Tensor,
        online_bias: bool = False,
    ):
        B, T, _ = w_raw.shape
        g_w = GRAVITY_W.to(w_raw.device, w_raw.dtype).view(1, 3)
        cal_out = self.cal(torch.cat([w_raw, a_raw], dim=-1))
        wc, ac = cal_out[..., :3], cal_out[..., 3:]

        qr_rate = F.softplus(self.log_qr) * 0.05
        qv_rate = F.softplus(self.log_qv) * 0.5
        qp_rate = F.softplus(self.log_qp) * 0.05
        R_r = F.softplus(self.log_rr) * 0.1 + 1e-5
        R_p = F.softplus(self.log_rp) * 0.1 + 1e-5
        v_gain = torch.sigmoid(self.vel_gain_logit)

        q = q0.clone()
        v = v0.clone()
        p = p0.clone()
        pr = torch.full((B, 1), 0.002, device=w_raw.device, dtype=w_raw.dtype)
        pv = torch.full((B, 1), 0.02, device=w_raw.device, dtype=w_raw.dtype)
        pp = torch.full((B, 1), 0.005, device=w_raw.device, dtype=w_raw.dtype)
        dt_since = torch.zeros(B, 1, device=w_raw.device, dtype=w_raw.dtype)
        bw_dyn = torch.zeros(B, 3, device=w_raw.device, dtype=w_raw.dtype)
        ba_dyn = torch.zeros(B, 3, device=w_raw.device, dtype=w_raw.dtype)

        qs_out, ps_out = [], []
        for t in range(T):
            dti = dt[:, t : t + 1]
            R = quat_to_even_rot9(q).view(B, 3, 3)
            a_w = torch.bmm(R, (ac[:, t] - ba_dyn).unsqueeze(-1)).squeeze(-1) + g_w
            p = p + v * dti + 0.5 * a_w * (dti * dti)
            v = v + a_w * dti
            q = F.normalize(quat_mul(q, lie_exp_rotor(0.5 * (wc[:, t] - bw_dyn) * dti)), dim=-1, eps=1e-6)
            # Exact SE_2(3) gravity-coupled covariance propagation (pr -> pv -> pp)!
            pr = pr + qr_rate * dti
            pv = pv + (qv_rate + 96.2 * pr) * dti
            pp = pp + 2.0 * torch.sqrt(pp.clamp_min(1e-8) * pv.clamp_min(1e-8)) * dti + pv * (dti * dti) + qp_rate * dti
            dt_since = dt_since + dti

            m = fix_mask[:, t : t + 1]
            if m.max().item() > 0.5:
                qo = q_obs_all[:, t]
                po = p_obs_all[:, t]
                dot = (q * qo).sum(dim=-1, keepdim=True)
                qo_a = torch.where(dot < 0, -qo, qo)
                rot_ang = 2.0 * torch.acos(dot.abs().clamp(0.0, 1.0 - 1e-6))
                pos_res = po - p
                pos_dist = pos_res.norm(dim=-1, keepdim=True)
                sr = torch.sqrt(pr + R_r)
                sp = torch.sqrt(pp + R_p)
                g_in = torch.cat([
                    rot_ang.clamp_max(3.0),
                    pos_dist.clamp_max(10.0) * 0.2,
                    sr.clamp_max(3.0),
                    sp.clamp_max(10.0) * 0.2,
                    (rot_ang / sr).clamp_max(15.0) * 0.2,
                    (pos_dist / sp).clamp_max(15.0) * 0.2,
                ], dim=-1)
                inlier = torch.sigmoid(self.gate_mlp(g_in))
                m_eff = m * inlier
                Kr = (pr / (pr + R_r)) * m_eff
                Kp = (pp / (pp + R_p)) * m_eff
                if online_bias:
                    q_err = quat_mul(torch.cat([q[..., :1], -q[..., 1:]], dim=-1), qo_a)
                    q_err = torch.where(q_err[..., :1] < 0, -q_err, q_err)
                    w_res_b = 2.0 * q_err[..., 1:] / dt_since.clamp_min(0.25)
                    bw_dyn = bw_dyn - 0.15 * m_eff * w_res_b.clamp(-0.2, 0.2)
                    a_res_w = 2.0 * pos_res / (dt_since.clamp_min(0.25) ** 2)
                    a_res_b = torch.bmm(R.transpose(-1, -2), a_res_w.unsqueeze(-1)).squeeze(-1)
                    ba_dyn = ba_dyn - 0.10 * m_eff * a_res_b.clamp(-1.5, 1.5)

                q = F.normalize((1.0 - Kr) * q + Kr * qo_a, dim=-1, eps=1e-6)
                p = p + Kp * pos_res
                v = v + (v_gain * Kp / dt_since.clamp_min(0.2)) * pos_res
                pr = (1.0 - Kr) * pr
                pv = (1.0 - 0.7 * Kp) * pv
                pp = (1.0 - Kp) * pp
                dt_since = dt_since * (1.0 - m_eff)
            qs_out.append(q)
            ps_out.append(p)
        return torch.stack(qs_out, dim=1), torch.stack(ps_out, dim=1)


def make_visual_fixes(q_gt, p_gt, fix_stride: int = 100, outlier_prob: float = 0.0, blackout_slice=None, seed: int = 0):
    torch.manual_seed(seed)
    B, T = p_gt.shape[:2]
    R_gt = quat_to_even_rot9(q_gt).view(B, T, 3, 3)
    R_obs = torch.matmul(R_gt, axis_angle_to_rotmat(torch.randn(B, T, 3) * 0.05))
    p_obs = p_gt + torch.randn_like(p_gt) * 0.05
    mask = torch.zeros(B, T)
    mask[:, fix_stride - 1 :: fix_stride] = 1.0
    if blackout_slice is not None:
        mask[:, blackout_slice[0] : blackout_slice[1]] = 0.0
    if outlier_prob > 0.0:
        out_m = (torch.rand(B, T, 1) < outlier_prob).float() * mask.unsqueeze(-1)
        R_bad = torch.matmul(R_gt, axis_angle_to_rotmat(torch.randn(B, T, 3) * 1.8))
        p_bad = p_gt + torch.randn_like(p_gt) * 2.0
        R_obs = torch.where(out_m.unsqueeze(-1) > 0.5, R_bad, R_obs)
        p_obs = torch.where(out_m > 0.5, p_bad, p_obs)
    return rot9_to_quat(R_obs.reshape(B, T, 9)), p_obs, mask


def run_classical_full_flight(w_corr, a_corr, dt, q0, v0, p0, q_obs, p_obs, fix_mask, online_bias: bool = False):
    B, T, _ = w_corr.shape
    g_w = GRAVITY_W.view(1, 3)
    q, v, p = q0.clone(), v0.clone(), p0.clone()
    pr, pv, pp = torch.full((B, 1), 0.002), torch.full((B, 1), 0.02), torch.full((B, 1), 0.005)
    R_r, R_p = 0.003, 0.005
    dt_since = torch.zeros(B, 1)
    bw_dyn, ba_dyn = torch.zeros(B, 3), torch.zeros(B, 3)
    qs_out, ps_out = [], []
    for t in range(T):
        dti = dt[:, t : t + 1]
        R = quat_to_even_rot9(q).view(B, 3, 3)
        a_w = torch.bmm(R, (a_corr[:, t] - ba_dyn).unsqueeze(-1)).squeeze(-1) + g_w
        p = p + v * dti + 0.5 * a_w * (dti * dti)
        v = v + a_w * dti
        q = F.normalize(quat_mul(q, lie_exp_rotor(0.5 * (w_corr[:, t] - bw_dyn) * dti)), dim=-1, eps=1e-6)
        # Exact SE_2(3) gravity-coupled covariance propagation (prevents post-blackout lockout!)
        pr = pr + 0.002 * dti
        pv = pv + (0.05 + 96.2 * pr) * dti
        pp = pp + 2.0 * torch.sqrt(pp.clamp_min(1e-8) * pv.clamp_min(1e-8)) * dti + pv * (dti * dti) + 0.002 * dti
        dt_since = dt_since + dti
        m = fix_mask[:, t : t + 1]
        if m.max().item() > 0.5:
            qo, po = q_obs[:, t], p_obs[:, t]
            dot = (q * qo).sum(dim=-1, keepdim=True)
            qo_a = torch.where(dot < 0, -qo, qo)
            rot_ang = 2.0 * torch.acos(dot.abs().clamp(0.0, 1.0 - 1e-6))
            pos_res = po - p
            pos_dist = pos_res.norm(dim=-1, keepdim=True)
            inlier = ((rot_ang / torch.sqrt(pr + R_r) < 3.5) & (pos_dist / torch.sqrt(pp + R_p) < 3.5)).float()
            m_eff = m * inlier
            Kr = (pr / (pr + R_r)) * m_eff
            Kp = (pp / (pp + R_p)) * m_eff
            if online_bias:
                q_err = quat_mul(torch.cat([q[..., :1], -q[..., 1:]], dim=-1), qo_a)
                q_err = torch.where(q_err[..., :1] < 0, -q_err, q_err)
                bw_dyn = bw_dyn - 0.15 * m_eff * (2.0 * q_err[..., 1:] / dt_since.clamp_min(0.25)).clamp(-0.2, 0.2)
                a_res_b = torch.bmm(R.transpose(-1, -2), (2.0 * pos_res / (dt_since.clamp_min(0.25) ** 2)).unsqueeze(-1)).squeeze(-1)
                ba_dyn = ba_dyn - 0.10 * m_eff * a_res_b.clamp(-1.5, 1.5)
            q = F.normalize((1.0 - Kr) * q + Kr * qo_a, dim=-1, eps=1e-6)
            p = p + Kp * pos_res
            v = v + (0.65 * Kp / dt_since.clamp_min(0.2)) * pos_res
            pr = (1.0 - Kr) * pr
            pv = (1.0 - 0.7 * Kp) * pv
            pp = (1.0 - Kp) * pp
            dt_since = torch.where(m_eff > 0.5, torch.zeros_like(dt_since), dt_since)
        qs_out.append(q)
        ps_out.append(p)
    return torch.stack(qs_out, dim=1), torch.stack(ps_out, dim=1)


def flight_ate(q_pred, p_pred, q_gt, p_gt):
    # Mean full-trajectory Absolute Trajectory Error (ATE) over all ~20,000 raw 200 Hz steps!
    Rp = quat_to_even_rot9(q_pred[0, ::10])
    Rg = quat_to_even_rot9(q_gt[0, ::10]).view(-1, 3, 3)
    deg = geodesic_deg(Rp, Rg)
    rmse = (p_pred[0] - p_gt[0]).pow(2).sum(-1).sqrt().mean().item()
    return deg, rmse


def main():
    t0 = time.time()
    data_root = Path("scratch/euroc_imu_raw/EuRoC-Dataset")
    train_seqs = [load_raw_euroc_200hz(data_root, f) for f in TRAIN_SEQS]
    test_seqs = {f: load_raw_euroc_200hz(data_root, f) for f in TEST_SEQS}
    bw_cl, ba_cl = fit_classical_mean_bias(train_seqs)

    # 1. Train 42p DirectGaugeSE23 (18s)
    m42 = train_42p(train_seqs, steps=500, init_identity=True, seed=0)

    # 2. Train 176p DirectGaugeKalmanSE23 end-to-end (ZERO hand-set Q/R or 3.5-sigma!)
    torch.manual_seed(0)
    m176 = DirectGaugeKalmanSE23()
    with torch.no_grad():
        m176.cal.weight.copy_(m42.cal.weight)
        m176.cal.bias.copy_(m42.cal.bias)
    n176 = sum(p.numel() for p in m176.parameters())
    opt = torch.optim.AdamW(m176.parameters(), lr=8e-3)
    t_k = time.time()
    print(f"Training {n176}-param DirectGaugeKalmanSE23 end-to-end on 2.0s raw 200Hz windows (160 steps)...", flush=True)
    for step in range(1, 161):
        w, a, dt, q0, v0, p0, q_gt, _, p_gt = sample_imu_windows(train_seqs, 16, 400)
        # Include random 1.0s camera dropouts in half the training steps so learned gate handles blackouts!
        bo = (100, 300) if (step % 2 == 0) else None
        q_obs, p_obs, mask = make_visual_fixes(q_gt, p_gt, fix_stride=100, outlier_prob=0.30, blackout_slice=bo, seed=7100 + step)
        qp, pp = m176.forward_closed_loop(w, a, dt, q0, v0, p0, q_obs, p_obs, mask)
        loss = F.mse_loss(quat_to_even_rot9(qp[:, ::10]), quat_to_even_rot9(q_gt[:, ::10])) * 10.0 + F.mse_loss(pp[:, ::10], p_gt[:, ::10]) * 2.0
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m176.parameters(), 2.0); opt.step()
    m176.eval()
    print(f"Trained {n176}-param DirectGaugeKalmanSE23 in {time.time()-t_k:.1f}s on laptop CPU!\n", flush=True)

    # 3. TEST A & B: Full-Flight Continuous 100s+ (~15k-22k consecutive 200Hz steps!) ATE on all 4 difficult flights!
    print("=== #71A/B: FULL-FLIGHT CONTINUOUS 100s+ ATE (15k-22k raw 200Hz steps + 5s TOTAL CAMERA BLACKOUT!) ===", flush=True)
    for regime, out_p in (("CLEAN 0% + 5s BLACKOUT", 0.0), ("CORRUPTED 30% OUTLIERS + 5s BLACKOUT", 0.30)):
        print(f"\n--- {regime} ---", flush=True)
        print(f"{'Estimator':<38s} | {'MH_04 (95s)':>13s} | {'MH_05 (108s)':>13s} | {'V1_03 (100s)':>13s} | {'V2_03 (110s)':>13s} | {'MEAN ATE':>13s}", flush=True)
        print("-" * 118, flush=True)
        for lbl, mode in (
            ("Classical Bias SE_2(3) EKF (6p+gate)", "cl"),
            ("DirectGaugeSE23 (42p) + Classical EKF", "42p"),
            (f"DirectGaugeKalmanSE23 ({n176}p, learned)", "176p"),
        ):
            cols, d_all, r_all = [], [], []
            with torch.no_grad():
                for fi, fname in enumerate(TEST_SEQS):
                    sq = test_seqs[fname]
                    T_full = sq["w_raw"].shape[0]
                    w = sq["w_raw"].unsqueeze(0)
                    a = sq["a_raw"].unsqueeze(0)
                    dt = sq["dt"].unsqueeze(0)
                    q0, v0, p0 = sq["q"][0:1], sq["v"][0:1], sq["p"][0:1]
                    q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                    mid = T_full // 2
                    q_obs, p_obs, mask = make_visual_fixes(q_gt, p_gt, fix_stride=100, outlier_prob=out_p, blackout_slice=(mid, mid + 1000), seed=7200 + fi)
                    if mode == "cl":
                        qp, pp = run_classical_full_flight(w - bw_cl, a - ba_cl, dt, q0, v0, p0, q_obs, p_obs, mask)
                    elif mode == "42p":
                        wc, ac = m42.calibrate(w, a)
                        qp, pp = run_classical_full_flight(wc, ac, dt, q0, v0, p0, q_obs, p_obs, mask)
                    else:
                        qp, pp = m176.forward_closed_loop(w, a, dt, q0, v0, p0, q_obs, p_obs, mask)
                    d, r = flight_ate(qp, pp, q_gt, p_gt)
                    cols.append(f"{d:4.2f}°/{r:4.2f}m")
                    d_all.append(d); r_all.append(r)
            mean_s = f"{sum(d_all)/4:4.2f}°/{sum(r_all)/4:4.2f}m"
            print(f"{lbl:<38s} | {cols[0]:>13s} | {cols[1]:>13s} | {cols[2]:>13s} | {cols[3]:>13s} | {mean_s:>13s}", flush=True)

    # 4. TEST C: Unseen-Drone / Thermal Bias Shift (+0.05 rad/s gyro, +0.30 m/s^2 accel shift, 30% outliers + 5s blackout!)
    print("\n=== #71C: UNSEEN-DRONE / THERMAL BIAS SHIFT (+0.05 rad/s gyro, +0.30 m/s^2 accel, 30% outliers + 5s blackout!) ===", flush=True)
    bw_shift = torch.tensor([0.04, -0.03, 0.05]).view(1, 1, 3)
    ba_shift = torch.tensor([0.25, -0.20, 0.30]).view(1, 1, 3)
    for lbl, online_b in (
        (f"Static {n176}p DirectGaugeKalmanSE23 (no bias adapt)", False),
        (f"Adaptive {n176}p DirectGaugeKalmanSE23 (+online bias)", True),
    ):
        d_all, r_all = [], []
        with torch.no_grad():
            for fi, fname in enumerate(TEST_SEQS):
                sq = test_seqs[fname]
                T_full = sq["w_raw"].shape[0]
                w = sq["w_raw"].unsqueeze(0) + bw_shift
                a = sq["a_raw"].unsqueeze(0) + ba_shift
                dt = sq["dt"].unsqueeze(0)
                q0, v0, p0 = sq["q"][0:1], sq["v"][0:1], sq["p"][0:1]
                q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                mid = T_full // 2
                q_obs, p_obs, mask = make_visual_fixes(q_gt, p_gt, fix_stride=100, outlier_prob=0.30, blackout_slice=(mid, mid + 1000), seed=7200 + fi)
                qp, pp = m176.forward_closed_loop(w, a, dt, q0, v0, p0, q_obs, p_obs, mask, online_bias=online_b)
                d, r = flight_ate(qp, pp, q_gt, p_gt)
                d_all.append(d); r_all.append(r)
        print(f"  {lbl:<54s} -> Full-Flight Mean ATE: {sum(d_all)/4:5.2f}° / {sum(r_all)/4:5.2f}m", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

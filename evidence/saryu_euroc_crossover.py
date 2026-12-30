"""Falsifiable CPU Control (#68): EuRoC 2x2 Crossover Ablation (Calibration x Gating).

Directly isolates where the 158-parameter `DirectGaugeKalmanSE3` estimator's performance
comes from on the 4 held-out difficult EuRoC MAV flights (`MH_04`, `MH_05`, `V1_03`, `V2_03`,
3 seeds, both 0% clean and 30% outlier fixes):
  1. Debiased Classical Calib  + Classical 3.5-sigma Gate  (Fixed Classical EKF)
  2. Debiased Classical Calib  + Learned Kalman Gate       (116 learned gate params only)
  3. Learned 42p Calib         + Classical 3.5-sigma Gate  (42 learned calib params only)
  4. Learned 42p Calib         + Learned Kalman Gate       (158p DirectGaugeKalmanSE3 end-to-end)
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
    DirectGaugeDualQuatSE3,
    DirectGaugeKalmanSE3,
    dual_quat_mul,
    dual_quat_to_pose,
    lie_exp_rotor,
    pose_to_dual_quat,
    quat_conj,
    quat_mul,
    rot9_to_quat,
)
from evidence.saryu_spinor_verify import geodesic_deg
from evidence.saryu_euroc_audit import (
    TRAIN_SEQS,
    TEST_SEQS,
    RealDroneSensor,
    ClassicalSE3CovScaledEKF,
    load_euroc_sequence,
    sample_euroc_batch,
    eval_flight_windows,
    make_fixes,
    train_open_loop,
    train_closed_loop,
)


def run_classical_gate_with_learned_calib(
    calib_model: DirectGaugeDualQuatSE3,
    obs: torch.Tensor,
    anc_raw: torch.Tensor,
    mask: torch.Tensor,
):
    """Cell (Learned 42p Calib + Classical 3.5-sigma Gate): uses DirectGaugeDualQuatSE3's
    learned w_cal / v_cal (note w_cal already outputs half-angle rotor twist for lie_exp_rotor)
    and feeds it into the exact ClassicalSE3CovScaledEKF scalar-variance residual gate.
    """
    B, T, _ = obs.shape
    w = calib_model.w_cal(obs)
    v = calib_model.v_cal(obs)
    rr = lie_exp_rotor(w)
    rd = 0.5 * quat_mul(rr, torch.cat([torch.zeros(B, T, 1), v], dim=-1))

    qr = torch.zeros(B, 4); qr[:, 0] = 1.0
    qd = torch.zeros(B, 4)
    pr = torch.full((B, 1), 0.002)
    pp = torch.full((B, 1), 0.005)
    R_r, R_p = 0.003, 0.005
    q_obs_all = rot9_to_quat(anc_raw[..., :9])
    p_obs_all = anc_raw[..., 9:]

    Rs_out, ps_out = [], []
    for t in range(T):
        qr, qd = dual_quat_mul(qr, qd, rr[:, t], rd[:, t])
        pr = pr + 0.0015
        pp = pp + 0.020
        m = mask[:, t : t + 1]
        q_obs = q_obs_all[:, t]
        p_obs = p_obs_all[:, t]
        dot = (qr * q_obs).sum(dim=-1, keepdim=True)
        q_obs_a = torch.where(dot < 0, -q_obs, q_obs)
        p_pred = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]
        rot_ang = 2.0 * torch.acos(dot.abs().clamp(0.0, 1.0 - 1e-6))
        pos_dist = (p_obs - p_pred).norm(dim=-1, keepdim=True)
        nis_r = rot_ang / torch.sqrt(pr + R_r)
        nis_p = pos_dist / torch.sqrt(pp + R_p)
        inlier = ((nis_r < 3.5) & (nis_p < 3.5)).float()
        m_eff = m * inlier
        Kr = (pr / (pr + R_r)) * m_eff
        Kp = (pp / (pp + R_p)) * m_eff
        qr = F.normalize((1.0 - Kr) * qr + Kr * q_obs_a, dim=-1, eps=1e-6)
        p_fused = (1.0 - Kp) * p_pred + Kp * p_obs
        qr, qd = pose_to_dual_quat(qr, p_fused)
        pr = (1.0 - Kr) * pr
        pp = (1.0 - Kp) * pp
        R9, p3 = dual_quat_to_pose(qr, qd)
        Rs_out.append(R9); ps_out.append(p3)
    return torch.stack(Rs_out, dim=1), torch.stack(ps_out, dim=1)


def train_learned_gate_with_classical_calib(
    classical_ekf: ClassicalSE3CovScaledEKF,
    train_seqs,
    sensor: RealDroneSensor,
    seed: int,
    steps: int = 750,
):
    """Cell (Debiased Classical Calib + Learned Kalman Gate): freezes w_cal / v_cal inside
    DirectGaugeKalmanSE3 to the exact debiased classical LSQ weights (including 0.5 half-angle
    factor on w_cal), and trains ONLY the 116-parameter Kalman gating / noise head.
    """
    torch.manual_seed(seed)
    model = DirectGaugeKalmanSE3(6)
    with torch.no_grad():
        W = classical_ekf.W  # [7, 6]: rows 0..5 = obs, row 6 = bias; cols 0..2 = w, cols 3..5 = v
        model.w_cal.weight.copy_(0.5 * W[:6, :3].T)
        model.w_cal.bias.copy_(0.5 * W[6, :3])
        model.v_cal.weight.copy_(W[:6, 3:].T)
        model.v_cal.bias.copy_(W[6, 3:])
    for p in list(model.w_cal.parameters()) + list(model.v_cal.parameters()):
        p.requires_grad = False

    gate_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(gate_params, lr=1e-2)
    for _ in range(steps):
        obs, Rs, ps = sample_euroc_batch(train_seqs, 64, 32, sensor)
        anc, mask = make_fixes(Rs, ps, stride=16, outlier_prob=0.30)
        Rp, pp = model(obs, anc, mask)
        loss = F.mse_loss(Rp, Rs.reshape(64, 32, 9)) + F.mse_loss(pp, ps)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def main():
    t0 = time.time()
    data_dir = Path("scratch/euroc_data/euroc_mav")
    train_seqs = [load_euroc_sequence(data_dir, f) for f in TRAIN_SEQS]
    test_seqs = {f: load_euroc_sequence(data_dir, f) for f in TEST_SEQS}
    sensor = RealDroneSensor(seed=42, noise_w=0.015, noise_v=0.015)
    seeds = (0, 1, 2)

    print("=== #68 EUROC 2x2 CROSSOVER ABLATION (4 held-out difficult flights, 3 seeds, T=256) ===", flush=True)
    # Train once per seed (on 30% corrupted fixes, matching #63), then evaluate on BOTH Clean (0%) and Corrupted (30%)!
    trained = []
    for s in seeds:
        ekf = ClassicalSE3CovScaledEKF(train_seqs, sensor, seed=s)
        m_cl_lg = train_learned_gate_with_classical_calib(ekf, train_seqs, sensor, seed=s)
        m_lc_ol = train_open_loop("dg_se3", train_seqs, sensor, seed=s)
        m_lc_lg = train_closed_loop("dg_kalman", train_seqs, sensor, outlier_prob=0.30, seed=s)
        trained.append((ekf, m_cl_lg, m_lc_ol, m_lc_lg))

    for regime, out_p in (("CLEAN (0% outliers)", 0.0), ("CORRUPTED (30% unlabeled outliers)", 0.30)):
        print(f"\n--- {regime} ---", flush=True)
        print(f"{'Calib x Gate Cell':<46s} | {'T=248 (Mid-Gap)':>18s} | {'T=256 (Post-Fix)':>18s}", flush=True)
        print("-" * 88, flush=True)
        cells = {
            "1. Debiased Classical Calib + Classical Gate": [[], []],
            "2. Debiased Classical Calib + Learned Gate":   [[], []],
            "3. Learned 42p Calib + Classical Gate":        [[], []],
            "4. Learned 42p Calib + Learned Gate (158p)":   [[], []],
        }
        for ekf, m_cl_lg, m_lc_ol, m_lc_lg in trained:
            with torch.no_grad():
                per_cell = {k: [[], []] for k in cells}
                for f_idx, fname in enumerate(TEST_SEQS):
                    obs, Rs, ps = eval_flight_windows(test_seqs[fname], 256, 32, sensor, seed=8200 + f_idx)
                    torch.manual_seed(9200 + f_idx + (100 if out_p > 0 else 0))
                    anc, mask = make_fixes(Rs, ps, stride=16, outlier_prob=out_p)
                    outs = {
                        "1. Debiased Classical Calib + Classical Gate": ekf.run(obs, anc, mask),
                        "2. Debiased Classical Calib + Learned Gate":   m_cl_lg(obs, anc, mask),
                        "3. Learned 42p Calib + Classical Gate":        run_classical_gate_with_learned_calib(m_lc_ol, obs, anc, mask),
                        "4. Learned 42p Calib + Learned Gate (158p)":   m_lc_lg(obs, anc, mask),
                    }
                    for name, (Rp, pp) in outs.items():
                        for idx, step_i in enumerate((247, 255)):
                            deg = geodesic_deg(Rp[:, step_i], Rs[:, step_i])
                            rmse = (pp[:, step_i] - ps[:, step_i]).pow(2).sum(-1).sqrt().mean().item()
                            per_cell[name][idx].append((deg, rmse))
                for name in cells:
                    for idx in (0, 1):
                        d_m = sum(x[0] for x in per_cell[name][idx]) / len(TEST_SEQS)
                        r_m = sum(x[1] for x in per_cell[name][idx]) / len(TEST_SEQS)
                        cells[name][idx].append((d_m, r_m))

        for name in cells:
            cols = []
            for idx in (0, 1):
                ds = [x[0] for x in cells[name][idx]]
                rs = [x[1] for x in cells[name][idx]]
                cols.append(f"{sum(ds)/3:5.1f}° / {sum(rs)/3:4.2f}m")
            print(f"{name:<46s} | {cols[0]:>18s} | {cols[1]:>18s}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

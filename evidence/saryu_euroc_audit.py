"""#63 — EuRoC MAV Standalone Independent Validation & Audit Package (CPU, 3 seeds).

100% self-contained (ZERO scratch/ imports) so any external robotics researcher can clone
`varun29ankuS/Saryu-RNN`, point `--data-dir` at EuRoC MAV `state_groundtruth_estimate0/data.csv`
files, and reproduce every table, per-flight number, and seed variance verbatim:

    python evidence/saryu_euroc_audit.py --data-dir scratch/euroc_data/euroc_mav

Protocol & Fairness Guarantees:
  1. ZERO GROUND-TRUTH LEAKAGE: `b_w_RS_S` (real EuRoC time-varying ADIS16448 gyro bias) is ONLY
     ADDED to corrupt the gyro (`w_obs = (w + bw) @ M_w.T + noise`); NEVER fed to any estimator.
  2. HONEST SENSOR SCOPE: Inputs are 20 Hz body-frame odometry increments extracted from real EuRoC
     flight trajectories + real time-varying gyro bias + unknown crooked 3D mount + MEMS noise
     (NOT raw 200 Hz gravity-coupled accelerometer `imu0/data.csv`).
  3. STRONG CLASSICAL BASELINES (fitted strictly on the 7 training flights):
     - `Classical LSQ-Calib SE(3)`: closed-form ridge regression calibration + exact SE(3) scan.
     - `Classical Cov-Scaled Mahalanobis EKF`: LSQ calibration + exact SE(3) EKF with proper
       covariance-scaled chi-square outlier gating (`innov / sqrt(P + R) < chi2_thresh`) so it
       does NOT lock out after long blackouts!
  4. SEPARATE CLEAN (0% outliers) AND CORRUPTED (30% unlabeled ~90 deg / 2.0m outliers) EVALUATIONS,
     measured at BOTH blind mid-stride (`T=248`, 8 blind steps post-fix) AND `T=256` (`12.8s`),
     with per-flight breakdown across all 4 held-out difficult flights and per-seed `mean +- std`.
"""
from __future__ import annotations

import argparse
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

from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg
from evidence.saryu_spinor_se3_verify import CausalTransformerCore
from robotics.saryu_jepa.spinor_se3 import (
    DirectGaugeDualQuatSE3,
    DirectGaugeKalmanSE3,
    dual_quat_mul,
    dual_quat_to_pose,
    lie_exp_rotor,
    pose_to_dual_quat,
    quat_conj,
    quat_mul,
    quat_to_even_rot9,
    rot9_to_quat,
)

TRAIN_SEQS = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "V1_01_easy", "V1_02_medium", "V2_01_easy", "V2_02_medium"]
TEST_SEQS = ["MH_04_difficult", "MH_05_difficult", "V1_03_difficult", "V2_03_difficult"]


# ======================== 1. Self-Contained EuRoC Loader & Sensor Model ========================
def haar_so3(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(3, 3, generator=g))
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, -1] *= -1
    return Q


def quat_to_axis_angle(q: torch.Tensor) -> torch.Tensor:
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    sin_half = v.norm(dim=-1, keepdim=True)
    half_ang = torch.atan2(sin_half, q[..., :1].clamp(-1.0, 1.0))
    scale = torch.where(sin_half > 1e-6, 2.0 * half_ang / sin_half.clamp_min(1e-6), torch.full_like(sin_half, 2.0))
    return v * scale


def load_euroc_sequence(data_root: Path, seq_name: str, stride: int = 10) -> dict[str, torch.Tensor]:
    """Load real EuRoC MAV sequence downsampled to 200Hz / stride (default 20 Hz, dt ~ 0.05s)."""
    csv_path = data_root / seq_name / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. See evidence/EUROC_REPRODUCIBILITY.md for download instructions."
        )
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            rows.append([float(x) for x in row])
    arr = np.asarray(rows[::stride], dtype=np.float32)
    ts = torch.from_numpy(arr[:, 0]) * 1e-9
    dt = (ts[1:] - ts[:-1]).clamp(0.01, 0.2)
    p = torch.from_numpy(arr[:, 1:4])
    q = F.normalize(torch.from_numpy(arr[:, 4:8]), dim=-1)
    b_w = torch.from_numpy(arr[:, 11:14])  # real time-varying ADIS16448 gyro bias [rad/s]

    q_rel = quat_mul(quat_conj(q[:-1]), q[1:])
    w_body = quat_to_axis_angle(q_rel)
    R_all = quat_to_even_rot9(q).view(-1, 3, 3)
    v_body = torch.bmm(R_all[1:].transpose(-1, -2), (p[1:] - p[:-1]).unsqueeze(-1)).squeeze(-1)
    bw_step = b_w[1:] * dt.unsqueeze(-1)
    return {"R": R_all, "p": p, "w": w_body, "v": v_body, "bw": bw_step}


class RealDroneSensor:
    """Corrupts body-frame increments with real EuRoC time-varying gyro bias + crooked 3D mount + MEMS noise."""

    def __init__(self, seed: int = 42, noise_w: float = 0.015, noise_v: float = 0.015):
        g = torch.Generator().manual_seed(seed)
        self.R_mount = haar_so3(seed + 100)
        self.M_w = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ self.R_mount
        self.M_v = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ self.R_mount
        self.noise_w = noise_w
        self.noise_v = noise_v

    def observe(self, w: torch.Tensor, v: torch.Tensor, bw: torch.Tensor) -> torch.Tensor:
        w_obs = (w + bw) @ self.M_w.T + self.noise_w * torch.randn_like(w)
        v_obs = v @ self.M_v.T + self.noise_v * torch.randn_like(v)
        return torch.cat([w_obs, v_obs], dim=-1)


def sample_euroc_batch(seqs: list[dict[str, torch.Tensor]], B: int, T: int, sensor: RealDroneSensor):
    ws, vs, bws, Rs, ps = [], [], [], [], []
    for _ in range(B):
        sq = seqs[torch.randint(0, len(seqs), (1,)).item()]
        s0 = torch.randint(0, sq["w"].shape[0] - T, (1,)).item()
        R0_T = sq["R"][s0].T
        p0 = sq["p"][s0]
        Rs.append(torch.matmul(R0_T.unsqueeze(0), sq["R"][s0 + 1 : s0 + 1 + T]))
        ps.append(torch.matmul(R0_T.unsqueeze(0), (sq["p"][s0 + 1 : s0 + 1 + T] - p0).unsqueeze(-1)).squeeze(-1))
        ws.append(sq["w"][s0 : s0 + T])
        vs.append(sq["v"][s0 : s0 + T])
        bws.append(sq["bw"][s0 : s0 + T])
    obs = sensor.observe(torch.stack(ws), torch.stack(vs), torch.stack(bws))
    return obs, torch.stack(Rs), torch.stack(ps)


def eval_flight_windows(seq: dict[str, torch.Tensor], T_ev: int, n_win: int, sensor: RealDroneSensor, seed: int):
    torch.manual_seed(seed)
    starts = torch.linspace(0, seq["w"].shape[0] - T_ev - 1, steps=n_win).long()
    ws, vs, bws, Rs, ps = [], [], [], [], []
    for s0 in starts.tolist():
        R0_T = seq["R"][s0].T
        p0 = seq["p"][s0]
        Rs.append(torch.matmul(R0_T.unsqueeze(0), seq["R"][s0 + 1 : s0 + 1 + T_ev]))
        ps.append(torch.matmul(R0_T.unsqueeze(0), (seq["p"][s0 + 1 : s0 + 1 + T_ev] - p0).unsqueeze(-1)).squeeze(-1))
        ws.append(seq["w"][s0 : s0 + T_ev])
        vs.append(seq["v"][s0 : s0 + T_ev])
        bws.append(seq["bw"][s0 : s0 + T_ev])
    obs = sensor.observe(torch.stack(ws), torch.stack(vs), torch.stack(bws))
    return obs, torch.stack(Rs), torch.stack(ps)


def make_fixes(Rs: torch.Tensor, ps: torch.Tensor, stride: int = 16, outlier_prob: float = 0.0):
    B, T = Rs.shape[:2]
    mask = torch.zeros(B, T)
    for t in range(stride - 1, T, stride):
        mask[:, t] = (torch.rand(B) > 0.25).float()
    rot_n = axis_angle_to_rotmat(torch.randn(B, T, 3) * 0.05)  # ~3 deg visual fix noise
    R_obs = torch.matmul(Rs, rot_n)
    p_obs = ps + torch.randn_like(ps) * 0.05  # 5 cm visual fix noise
    if outlier_prob > 0.0:
        outlier = (torch.rand(B, T, 1) < outlier_prob).float() * mask.unsqueeze(-1)
        R_bad = torch.matmul(Rs, axis_angle_to_rotmat(torch.randn(B, T, 3) * 1.8))
        p_bad = ps + torch.randn_like(ps) * 2.0
        R_obs = torch.where(outlier.unsqueeze(-1) > 0.5, R_bad, R_obs)
        p_obs = torch.where(outlier > 0.5, p_bad, p_obs)
    anc_raw = torch.cat([R_obs.reshape(B, T, 9), p_obs], dim=-1) * mask.unsqueeze(-1)
    return anc_raw, mask


# ======================== 2. Strong Classical Baseline: Cov-Scaled Chi-Square Mahalanobis SE(3) EKF ========================
class ClassicalSE3CovScaledEKF:
    """Classical SE(3) EKF fitted strictly on the 7 training flights with:
      - Fault A fixed: `0.5 * w` half-angle passed to `lie_exp_rotor` (matches Rodrigues exact!).
      - Fault B fixed: errors-in-variables debiased least squares `X^T X - N` using known sensor
        noise variance `sigma^2 = 0.015^2` (as taken from an IMU datasheet).
      - Scalar-variance normalized-residual gate: `rot_ang/sqrt(P_r+R_r) < 3.5` and `pos_dist/sqrt(P_p+R_p) < 3.5`.
    """

    def __init__(self, train_seqs, sensor: RealDroneSensor, seed: int = 0):
        torch.manual_seed(seed + 999)
        xs, ys = [], []
        for sq in train_seqs:
            obs = sensor.observe(sq["w"], sq["v"], sq["bw"])
            xs.append(torch.cat([obs, torch.ones(obs.shape[0], 1)], dim=-1))
            ys.append(torch.cat([sq["w"], sq["v"]], dim=-1))
        X = torch.cat(xs, dim=0).double()
        Y = torch.cat(ys, dim=0).double()
        N_mat = torch.eye(7, dtype=torch.float64) * X.shape[0]
        N_mat[:3, :3] *= sensor.noise_w ** 2
        N_mat[3:6, 3:6] *= sensor.noise_v ** 2
        N_mat[6, 6] = 0.0  # constant bias column has zero noise
        self.W = torch.linalg.solve(X.T @ X - N_mat, X.T @ Y).float()

    def run(self, obs: torch.Tensor, anc_raw: torch.Tensor | None = None, mask: torch.Tensor | None = None):
        B, T, _ = obs.shape
        wv_hat = torch.cat([obs, torch.ones(B, T, 1)], dim=-1) @ self.W
        rr = lie_exp_rotor(0.5 * wv_hat[..., :3])  # exact half-angle convention!
        rd = 0.5 * quat_mul(rr, torch.cat([torch.zeros(B, T, 1), wv_hat[..., 3:]], dim=-1))

        qr = torch.zeros(B, 4); qr[:, 0] = 1.0
        qd = torch.zeros(B, 4)
        # Process & measurement variances matched to 20 Hz drone dynamics + 5cm / 3deg fixes
        pr = torch.full((B, 1), 0.002)
        pp = torch.full((B, 1), 0.005)
        R_r, R_p = 0.003, 0.005
        q_obs_all = rot9_to_quat(anc_raw[..., :9]) if anc_raw is not None else None
        p_obs_all = anc_raw[..., 9:] if anc_raw is not None else None

        Rs_out, ps_out = [], []
        for t in range(T):
            qr, qd = dual_quat_mul(qr, qd, rr[:, t], rd[:, t])
            pr = pr + 0.0015
            pp = pp + 0.020  # accounts for 20 Hz velocity/rotation-coupled drift growth
            if anc_raw is not None and mask is not None:
                m = mask[:, t : t + 1]
                q_obs = q_obs_all[:, t]
                p_obs = p_obs_all[:, t]
                dot = (qr * q_obs).sum(dim=-1, keepdim=True)
                q_obs_a = torch.where(dot < 0, -q_obs, q_obs)
                p_pred = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]
                # Covariance-scaled Mahalanobis chi-square gate (3-sigma normalized innovation!)
                rot_ang = 2.0 * torch.acos(dot.abs().clamp(0.0, 1.0 - 1e-6))  # radians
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


# ======================== 3. Training & Eval ========================
def train_open_loop(kind: str, train_seqs, sensor: RealDroneSensor, seed: int, steps: int = 700):
    torch.manual_seed(seed)
    if kind == "dg_se3":
        model = DirectGaugeDualQuatSE3(6)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(steps):
            obs, Rs, ps = sample_euroc_batch(train_seqs, 64, 16, sensor)
            Rp, pp = model(obs)
            loss = F.mse_loss(Rp, Rs.reshape(64, 16, 9)) + F.mse_loss(pp, ps)
            opt.zero_grad(); loss.backward(); opt.step()
        return model
    d = 32
    mod = nn.ModuleDict({
        "inp": nn.Linear(6, d),
        "core": nn.GRU(d, d, batch_first=True) if kind == "gru" else CausalTransformerCore(d=d, n_heads=4, n_layers=2),
        "dec_r": nn.Linear(d, 9),
        "dec_p": nn.Linear(d, 3),
    })
    opt = torch.optim.AdamW(mod.parameters(), lr=5e-3 if kind == "gru" else 3e-3)
    for _ in range(steps):
        obs, Rs, ps = sample_euroc_batch(train_seqs, 64, 16, sensor)
        y = mod["core"](mod["inp"](obs))
        if kind == "gru":
            y = y[0]
        loss = F.mse_loss(mod["dec_r"](y), Rs.reshape(64, 16, 9)) + F.mse_loss(mod["dec_p"](y), ps)
        opt.zero_grad(); loss.backward(); opt.step()
    return mod


def train_closed_loop(kind: str, train_seqs, sensor: RealDroneSensor, seed: int, outlier_prob: float, steps: int = 700):
    torch.manual_seed(seed)
    if kind == "dg_kalman":
        model = DirectGaugeKalmanSE3(6)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(steps):
            obs, Rs, ps = sample_euroc_batch(train_seqs, 64, 32, sensor)
            anc, mask = make_fixes(Rs, ps, stride=16, outlier_prob=outlier_prob)
            Rp, pp = model(obs, anc, mask)
            loss = F.mse_loss(Rp, Rs.reshape(64, 32, 9)) + F.mse_loss(pp, ps)
            opt.zero_grad(); loss.backward(); opt.step()
        return model
    d = 32
    mod = nn.ModuleDict({
        "inp": nn.Linear(19, d),
        "core": nn.GRU(d, d, batch_first=True) if kind == "gru" else CausalTransformerCore(d=d, n_heads=4, n_layers=2),
        "dec_r": nn.Linear(d, 9),
        "dec_p": nn.Linear(d, 3),
    })
    opt = torch.optim.AdamW(mod.parameters(), lr=5e-3 if kind == "gru" else 3e-3)
    for _ in range(steps):
        obs, Rs, ps = sample_euroc_batch(train_seqs, 64, 32, sensor)
        anc, mask = make_fixes(Rs, ps, stride=16, outlier_prob=outlier_prob)
        x = mod["inp"](torch.cat([obs, anc, mask.unsqueeze(-1)], dim=-1))
        y = mod["core"](x)[0] if kind == "gru" else mod["core"](x)
        loss = F.mse_loss(mod["dec_r"](y), Rs.reshape(64, 32, 9)) + F.mse_loss(mod["dec_p"](y), ps)
        opt.zero_grad(); loss.backward(); opt.step()
    return mod


def predict_open(kind: str, model, obs: torch.Tensor):
    if kind == "classical":
        return model.run(obs)
    if kind == "dg_se3":
        return model(obs)
    y = model["core"](model["inp"](obs))
    if kind == "gru":
        y = y[0]
    return model["dec_r"](y), model["dec_p"](y)


def predict_closed(kind: str, model, obs: torch.Tensor, anc: torch.Tensor, mask: torch.Tensor):
    if kind == "classical_ekf":
        return model.run(obs, anc, mask)
    if kind == "dg_kalman":
        return model(obs, anc, mask)
    x = model["inp"](torch.cat([obs, anc, mask.unsqueeze(-1)], dim=-1))
    y = model["core"](x)[0] if kind == "gru" else model["core"](x)
    return model["dec_r"](y), model["dec_p"](y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("scratch/euroc_data/euroc_mav"))
    ap.add_argument("--steps", type=int, default=700)
    args = ap.parse_args()

    t0 = time.time()
    print("=== #63 EuRoC MAV STANDALONE AUDIT & COV-SCALED CLASSICAL EKF COMPARISON ===", flush=True)
    print("INPUT SCHEMA AUDIT:", flush=True)
    print("  - Zero ground-truth leakage: b_w_RS_S is ONLY ADDED as gyro corruption; NEVER fed to any estimator.", flush=True)
    print("  - Honest sensor scope: 20 Hz body-frame odometry extracted from state_groundtruth_estimate0/data.csv", flush=True)
    print("    + real EuRoC time-varying gyro bias + unknown 3D crooked mount + MEMS noise (NOT raw 200Hz accel).", flush=True)
    print("  - Identical obs, anc_raw, mask, and initial alignment (R_0=I, p_0=0) across ALL models.", flush=True)

    train_seqs = [load_euroc_sequence(args.data_dir, s) for s in TRAIN_SEQS]
    test_dict = {s: load_euroc_sequence(args.data_dir, s) for s in TEST_SEQS}
    sensor = RealDroneSensor(seed=42, noise_w=0.015, noise_v=0.015)
    seeds = (0, 1, 2)

    eval_data = {
        T_ev: {
            name: eval_flight_windows(sq, T_ev, 64, sensor, seed=8000 + T_ev + i * 17)
            for i, (name, sq) in enumerate(test_dict.items())
        }
        for T_ev in (16, 128, 248, 256)
    }

    print("\n=== AUDIT 1: OPEN-LOOP DEAD-RECKONING (4 Unseen Difficult Flights, 3 seeds, 12.8s T=256) ===", flush=True)
    open_models = {
        k: [
            ClassicalSE3CovScaledEKF(train_seqs, sensor, s) if k == "classical" else train_open_loop(k, train_seqs, sensor, s, steps=args.steps)
            for s in seeds
        ]
        for k in ("classical", "gru", "dg_se3")
    }
    print(f"{'Model (0.8s train)':<30s} | {'Params':>6s} | {'1x (0.8s)':>18s} | {'8x (6.4s)':>18s} | {'16x (12.8s)':>18s}", flush=True)
    print("-" * 102, flush=True)
    for k, lbl, np_str in (
        ("classical", "Classical LSQ-Calib SE(3)", "42 LSQ"),
        ("gru", "GRU", "7.0k"),
        ("dg_se3", "DirectGaugeDualQuatSE3", "42"),
    ):
        cols = []
        for T_ev in (16, 128, 256):
            degs, rmses = [], []
            for m in open_models[k]:
                d_all, p_sq = [], []
                with torch.no_grad():
                    for name in TEST_SEQS:
                        obs, Rs, ps = eval_data[T_ev][name]
                        Rp, pp = predict_open(k, m, obs)
                        d_all.append(geodesic_deg(Rp[:, -1], Rs[:, -1]))
                        p_sq.append((pp[:, -1] - ps[:, -1]).pow(2).sum(-1).mean().item())
                degs.append(float(np.mean(d_all)))
                rmses.append(float(math.sqrt(np.mean(p_sq))))
            cols.append(f"{np.mean(degs):4.1f}±{np.std(degs):3.1f}°/{np.mean(rmses):4.2f}m")
        print(f"{lbl:<30s} | {np_str:>6s} | {cols[0]:>18s} | {cols[1]:>18s} | {cols[2]:>18s}", flush=True)

    for mode_name, out_p in (("CLEAN FIXES (0% outliers)", 0.0), ("CORRUPTED FIXES (30% unlabeled ~90°/2m outliers)", 0.30)):
        print(f"\n=== AUDIT 2 ({mode_name}): BLIND MID-STRIDE (T=248, 8 blind steps) & END (T=256) ===", flush=True)
        cl_models = {
            k: [
                ClassicalSE3CovScaledEKF(train_seqs, sensor, s)
                if k == "classical_ekf"
                else train_closed_loop(k, train_seqs, sensor, s, outlier_prob=out_p, steps=args.steps)
                for s in seeds
            ]
            for k in ("classical_ekf", "gru", "dg_kalman")
        }
        print(f"{'Model (1.6s train)':<32s} | {'Params':>7s} | {'T=248 (8 blind)':>20s} | {'T=256 (12.8s)':>20s}", flush=True)
        print("-" * 92, flush=True)
        per_flight_log = {}
        for k, lbl, np_str in (
            ("classical_ekf", "Classical Cov-Scaled Chi2 EKF", "42+chi2"),
            ("gru", "GRU (+ fixes)", "7.4k"),
            ("dg_kalman", "DirectGaugeKalmanSE3", "158"),
        ):
            cols = []
            for T_ev in (248, 256):
                seed_degs, seed_rmses = [], []
                pf_d = {name: [] for name in TEST_SEQS}
                pf_p = {name: [] for name in TEST_SEQS}
                for m in cl_models[k]:
                    d_all, p_sq = [], []
                    with torch.no_grad():
                        for f_i, name in enumerate(TEST_SEQS):
                            torch.manual_seed(9100 + T_ev + f_i * 31 + int(out_p * 100))
                            obs, Rs, ps = eval_data[T_ev][name]
                            anc, mask = make_fixes(Rs, ps, stride=16, outlier_prob=out_p)
                            Rp, pp = predict_closed(k, m, obs, anc, mask)
                            d_f = geodesic_deg(Rp[:, -1], Rs[:, -1])
                            p_f = (pp[:, -1] - ps[:, -1]).pow(2).sum(-1).mean().sqrt().item()
                            pf_d[name].append(d_f)
                            pf_p[name].append(p_f)
                            d_all.append(d_f)
                            p_sq.append(p_f * p_f)
                    seed_degs.append(float(np.mean(d_all)))
                    seed_rmses.append(float(math.sqrt(np.mean(p_sq))))
                cols.append(f"{np.mean(seed_degs):4.1f}±{np.std(seed_degs):3.1f}°/{np.mean(seed_rmses):4.2f}±{np.std(seed_rmses):4.2f}m")
                if T_ev == 248:
                    per_flight_log[lbl] = (pf_d, pf_p, seed_degs, seed_rmses)
            print(f"{lbl:<32s} | {np_str:>7s} | {cols[0]:>20s} | {cols[1]:>20s}", flush=True)

        print(f"  Per-Flight Breakdown at T=248 (8 blind steps post-fix, {mode_name}):", flush=True)
        for lbl, (pf_d, pf_p, sd, sp) in per_flight_log.items():
            f_str = " | ".join(f"{n[:5]}:{np.mean(pf_d[n]):4.1f}°/{np.mean(pf_p[n]):4.2f}m" for n in TEST_SEQS)
            s_str = ", ".join(f"s{i}={sd[i]:.1f}°/{sp[i]:.2f}m" for i in range(3))
            print(f"    {lbl:<30s}: {f_str}", flush=True)
            print(f"      seeds: [{s_str}]", flush=True)

    print(f"\nAudit complete in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

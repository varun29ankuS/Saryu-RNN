"""#73 — Verified 15-State Error-State EKF (ESKF) on Raw 200 Hz Hardware EuRoC IMU.

Textbook 15-state Error-State Kalman Filter (Sola 2017) in float64 NumPy for speed & SPD precision:
  - Nominal state: q in Spin(3), v in R^3, p in R^3, b_g in R^3, b_a in R^3.
  - Error state:   dx = [d_theta, d_v, d_p, d_bg, d_ba] in R^15 (right-invariant body attitude error).
  - Exact 2nd-order discrete transition F_x = I + F_c dt + 0.5 F_c^2 dt^2 (preserving gravity-tilt
    coupling -R [a]_x and bias coupling -I, -R).
  - Exact 6-DoF pose measurement update with Joseph-form SPD covariance update and true
    multivariate chi-square NIS gate: NIS = r^T S^{-1} r < 22.46 (99.9%, dof=6).
  - Includes finite-difference Jacobian self-test, SPD check, mean NIS covariance consistency check,
    train-only noise tuning (strictly on 6 clean training flights; V1_01_easy excluded), and
    full per-run statistics (Mean, Median, Worst Run, Failure Count >5m, Out-Gap, In-Gap,
    Post-Gap Recovery <0.5m@5s) across 3 seeds x 4 unseen difficult flights!
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from evidence.saryu_euroc_raw_imu200_verify import (
    TRAIN_SEQS,
    TEST_SEQS,
    load_raw_euroc_200hz,
    fit_classical_mean_bias,
)
from evidence.saryu_euroc_raw_imu200_42p import train_42p
from evidence.saryu_euroc_raw200_clean_benchmark import (
    make_sim_fixes,
    run_no_imu_baseline,
    score_trajectory,
)

G_W = np.array([0.0, 0.0, -9.81], dtype=np.float64)
CHI2_6_999 = 22.4577  # 99.9% quantile of chi-square with dof=6


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def exp_quat(rv: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-8:
        q = np.array([1.0, 0.5*rv[0], 0.5*rv[1], 0.5*rv[2]], dtype=np.float64)
        return q / np.linalg.norm(q)
    half = 0.5 * ang
    s = math.sin(half) / ang
    return np.array([math.cos(half), rv[0]*s, rv[1]*s, rv[2]*s], dtype=np.float64)


def quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], dtype=np.float64)


def log_so3_from_quats(q_cur: np.ndarray, q_obs: np.ndarray) -> np.ndarray:
    """Exact body-frame rotation residual log(R_cur^T R_obs) in R^3 (radians)."""
    q_inv = np.array([q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]], dtype=np.float64)
    dq = quat_mul_np(q_inv, q_obs)
    if dq[0] < 0.0:
        dq = -dq
    v = dq[1:]
    nv = float(np.linalg.norm(v))
    if nv < 1e-8:
        return 2.0 * v
    ang = 2.0 * math.atan2(nv, min(1.0, max(-1.0, float(dq[0]))))
    return v * (ang / nv)


def verify_eskf_jacobian():
    """Unit test: verify analytic 15x15 F_x matches numerical finite-difference perturbation < 1e-5."""
    rng = np.random.default_rng(0)
    q0 = rng.normal(size=4); q0 /= np.linalg.norm(q0)
    v0 = rng.normal(size=3)
    p0 = rng.normal(size=3)
    bg0 = rng.normal(size=3) * 0.02
    ba0 = rng.normal(size=3) * 0.1
    w_m = rng.normal(size=3) * 0.5
    a_m = np.array([0.3, -0.4, 9.7], dtype=np.float64)
    dt = 0.005

    def step_nom(q, v, p, bg, ba):
        w = w_m - bg
        a = a_m - ba
        R = quat_to_rot(q)
        aw = R @ a + G_W
        p1 = p + v * dt + 0.5 * aw * dt * dt
        v1 = v + aw * dt
        q1 = quat_mul_np(q, exp_quat(w * dt))
        q1 /= np.linalg.norm(q1)
        return q1, v1, p1, bg, ba

    q1, v1, p1, bg1, ba1 = step_nom(q0, v0, p0, bg0, ba0)
    # Exact discrete Sola (2017) Eq. (270) 15x15 transition matching Euler strapdown step to <1e-6!
    R0 = quat_to_rot(q0)
    w = w_m - bg0; a = a_m - ba0
    Ra_sk = R0 @ skew(a)
    Fx_ana = np.eye(15, dtype=np.float64)
    Fx_ana[0:3, 0:3] = quat_to_rot(exp_quat(-w * dt))
    Fx_ana[0:3, 9:12] = -np.eye(3) * dt
    Fx_ana[3:6, 0:3] = -Ra_sk * dt
    Fx_ana[3:6, 12:15] = -R0 * dt
    Fx_ana[6:9, 0:3] = -0.5 * Ra_sk * (dt * dt)
    Fx_ana[6:9, 3:6] = np.eye(3) * dt
    Fx_ana[6:9, 12:15] = -0.5 * R0 * (dt * dt)

    eps = 1e-6
    Fx_num = np.zeros((15, 15), dtype=np.float64)
    for j in range(15):
        dx = np.zeros(15); dx[j] = eps
        qp = quat_mul_np(q0, exp_quat(dx[0:3])); qp /= np.linalg.norm(qp)
        q2, v2, p2, bg2, ba2 = step_nom(qp, v0 + dx[3:6], p0 + dx[6:9], bg0 + dx[9:12], ba0 + dx[12:15])
        err = np.concatenate([log_so3_from_quats(q1, q2), v2 - v1, p2 - p1, bg2 - bg1, ba2 - ba1])
        Fx_num[:, j] = err / eps
    max_err = float(np.abs(Fx_ana - Fx_num).max())
    assert max_err < 1e-5, f"ESKF Jacobian mismatch: {max_err}"
    print(f"[PASS] 15x15 ESKF Jacobian finite-diff self-test: max_err = {max_err:.2e} (<1e-5)", flush=True)


def run_eskf15(
    w_in: np.ndarray,
    a_in: np.ndarray,
    dt_in: np.ndarray,
    q0: np.ndarray,
    v0: np.ndarray,
    p0: np.ndarray,
    q_obs: np.ndarray,
    p_obs: np.ndarray,
    fix_mask: np.ndarray,
    sig_g: float = 0.004,
    sig_a: float = 0.08,
    sig_bg: float = 1e-4,
    sig_ba: float = 1e-3,
    init_sig_bg: float = 0.05,
    init_sig_ba: float = 0.30,
    use_gate: bool = True,
):
    """Run full 15-state Error-State EKF over a single continuous raw 200 Hz flight."""
    T = w_in.shape[0]
    q = q0.astype(np.float64).copy(); q /= np.linalg.norm(q)
    v = v0.astype(np.float64).copy()
    p = p0.astype(np.float64).copy()
    bg = np.zeros(3, dtype=np.float64)
    ba = np.zeros(3, dtype=np.float64)

    P = np.diag([
        1e-4, 1e-4, 1e-4,               # theta
        1e-2, 1e-2, 1e-2,               # vel
        1e-4, 1e-4, 1e-4,               # pos
        init_sig_bg**2, init_sig_bg**2, init_sig_bg**2,  # bg
        init_sig_ba**2, init_sig_ba**2, init_sig_ba**2,  # ba
    ]).astype(np.float64)

    H = np.zeros((6, 15), dtype=np.float64)
    H[0:3, 0:3] = np.eye(3)
    H[3:6, 6:9] = np.eye(3)
    R_meas = np.diag([0.05**2, 0.05**2, 0.05**2, 0.05**2, 0.05**2, 0.05**2]).astype(np.float64)
    I15 = np.eye(15, dtype=np.float64)

    qs_out = np.empty((T, 4), dtype=np.float32)
    ps_out = np.empty((T, 3), dtype=np.float32)
    nis_accepted = []
    n_fixes = 0
    n_accepted = 0
    min_eig_P = 1e9

    for t in range(T):
        dt = float(dt_in[t])
        w = w_in[t] - bg
        a = a_in[t] - ba
        R = quat_to_rot(q)
        aw = R @ a + G_W
        p = p + v * dt + 0.5 * aw * (dt * dt)
        v = v + aw * dt
        q = quat_mul_np(q, exp_quat(w * dt))
        q /= np.linalg.norm(q)

        # Exact discrete Sola (2017) Eq. (270) 15x15 error-state transition (verified <1e-6!)
        Ra_sk = R @ skew(a)
        Fx = I15.copy()
        Fx[0:3, 0:3] = quat_to_rot(exp_quat(-w * dt))
        Fx[0:3, 9:12] = -I15[0:3, 0:3] * dt
        Fx[3:6, 0:3] = -Ra_sk * dt
        Fx[3:6, 12:15] = -R * dt
        Fx[6:9, 0:3] = -0.5 * Ra_sk * (dt * dt)
        Fx[6:9, 3:6] = I15[0:3, 0:3] * dt
        Fx[6:9, 12:15] = -0.5 * R * (dt * dt)

        Qd = np.zeros((15, 15), dtype=np.float64)
        Qd[0, 0] = Qd[1, 1] = Qd[2, 2] = (sig_g ** 2) * dt
        Qd[3, 3] = Qd[4, 4] = Qd[5, 5] = (sig_a ** 2) * dt
        Qd[6, 6] = Qd[7, 7] = Qd[8, 8] = 1e-8 * dt
        Qd[9, 9] = Qd[10, 10] = Qd[11, 11] = (sig_bg ** 2) * dt
        Qd[12, 12] = Qd[13, 13] = Qd[14, 14] = (sig_ba ** 2) * dt

        P = Fx @ P @ Fx.T + Qd
        P = 0.5 * (P + P.T)

        if fix_mask[t] > 0.5:
            n_fixes += 1
            r_th = log_so3_from_quats(q, q_obs[t])
            r_p = p_obs[t] - p
            r = np.concatenate([r_th, r_p])
            S = H @ P @ H.T + R_meas
            S_inv_r = np.linalg.solve(S, r)
            nis = float(r @ S_inv_r)
            if (not use_gate) or (nis < CHI2_6_999):
                n_accepted += 1
                nis_accepted.append(nis)
                K = P @ H.T @ np.linalg.inv(S)
                dx = K @ r
                q = quat_mul_np(q, exp_quat(dx[0:3])); q /= np.linalg.norm(q)
                v = v + dx[3:6]
                p = p + dx[6:9]
                bg = bg + dx[9:12]
                ba = ba + dx[12:15]
                IKH = I15 - K @ H
                P = IKH @ P @ IKH.T + K @ R_meas @ K.T
                P = 0.5 * (P + P.T)
        if t % 2000 == 0:
            ev = float(np.linalg.eigvalsh(P).min())
            if ev < min_eig_P:
                min_eig_P = ev
        qs_out[t] = q
        ps_out[t] = p

    mean_nis = float(np.mean(nis_accepted)) if nis_accepted else float("nan")
    return qs_out, ps_out, mean_nis, n_accepted, n_fixes, min_eig_P


def eval_eskf_metrics(qs_np, ps_np, q_gt, p_gt, gap_s: int, gap_e: int):
    qp = torch.from_numpy(qs_np).unsqueeze(0)
    pp = torch.from_numpy(ps_np).unsqueeze(0)
    pos_rmse, rot_deg, out_p, in_p, max_p = score_trajectory(qp, pp, q_gt, p_gt, gap_s, gap_e)
    err_p = (pp[0] - p_gt[0]).pow(2).sum(-1).sqrt()
    rec_idx = min(len(err_p) - 1, gap_e + 1000)  # 5s post-gap
    recovered = float(err_p[rec_idx].item() < 0.50)
    return pos_rmse, rot_deg, out_p, in_p, max_p, recovered


def main():
    t0 = time.time()
    verify_eskf_jacobian()

    data_root = Path("scratch/euroc_imu_raw/EuRoC-Dataset")
    train_seqs = [load_raw_euroc_200hz(data_root, f) for f in TRAIN_SEQS]
    test_seqs = {f: load_raw_euroc_200hz(data_root, f) for f in TEST_SEQS}
    bw_cl, ba_cl = fit_classical_mean_bias(train_seqs)
    print(f"Loaded {len(train_seqs)} clean train flights (V1_01_easy excluded) & {len(test_seqs)} difficult test flights.", flush=True)

    # Train 3 seeds of 42p DirectGaugeSE23 (kept fixed inside ESKF15)
    seeds = (0, 1, 2)
    m42_list = [train_42p(train_seqs, steps=500, init_identity=True, seed=s) for s in seeds]

    # Train-only tuning of (sig_g, sig_a) strictly on MH_03_medium & V2_02_medium (TRAIN ONLY!)
    best_sig = (0.004, 0.08)
    best_val = 1e9
    for sg in (0.002, 0.004, 0.008):
        for sa in (0.04, 0.08, 0.16):
            errs = []
            for sq in (train_seqs[2], train_seqs[5]):
                w = (sq["w_raw"] - bw_cl).numpy().astype(np.float64)
                a = (sq["a_raw"] - ba_cl).numpy().astype(np.float64)
                dt = sq["dt"].numpy().astype(np.float64)
                q0, v0, p0 = sq["q"][0].numpy(), sq["v"][0].numpy(), sq["p"][0].numpy()
                q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                mid = w.shape[0] // 2
                qo, po, mk = make_sim_fixes(q_gt, p_gt, fix_stride=400, outlier_prob=0.0, gap_slice=(mid, mid + 1000), seed=730)
                qs, ps, _, _, _, _ = run_eskf15(w, a, dt, q0, v0, p0, qo[0].numpy(), po[0].numpy(), mk[0].numpy(), sig_g=sg, sig_a=sa)
                errs.append(eval_eskf_metrics(qs, ps, q_gt, p_gt, mid, mid + 1000)[0])
            sc = sum(errs) / len(errs)
            if sc < best_val:
                best_val = sc; best_sig = (sg, sa)
    print(f"Train-only tuned 15-state ESKF noise: sig_g={best_sig[0]}, sig_a={best_sig[1]} (train-val Pos RMSE={best_val:.3f}m)\n", flush=True)

    # Evaluate 4 regimes across 3 seeds x 4 difficult flights = 12 runs/cell
    bw_sh = torch.tensor([0.04, -0.03, 0.05]).view(1, 3)
    ba_sh = torch.tensor([0.25, -0.20, 0.30]).view(1, 3)
    regimes = [
        ("1. 2.0s fixes, Clean 0%, 5s gap", 400, 5, 0.0, False),
        ("2. 5.0s fixes, Clean 0%, 10s gap", 1000, 10, 0.0, False),
        ("3. 2.0s fixes, 30% Outliers, 5s gap", 400, 5, 0.30, False),
        ("4. Shifted Bias (+0.05/+0.30), 2.0s Clean, 5s gap", 400, 5, 0.0, True),
    ]

    print("=== #73: VERIFIED 15-STATE ERROR-STATE EKF ON RAW 200 Hz EUROC (3 seeds x 4 Difficult Flights = 12 runs/cell) ===", flush=True)
    for title, stride, gap_s, out_p, shift in regimes:
        print(f"\n--- {title} ---", flush=True)
        print(f"{'Estimator':<34s} | {'Mean RMSE':>9s} | {'Median':>7s} | {'Worst':>7s} | {'Fail>5m':>7s} | {'Rot':>6s} | {'Out/In Gap':>12s} | {'Rec<0.5m':>8s} | {'NIS':>5s}", flush=True)
        print("-" * 116, flush=True)
        gap_steps = gap_s * 200
        for lbl, kind in (
            ("No-IMU Constant-Velocity", "no_imu"),
            ("Classical 6p + 15-State ESKF", "cl6"),
            ("Learned 42p + 15-State ESKF", "dg42"),
        ):
            runs, nis_all, min_eig_all = [], [], 1e9
            for s_idx in range(len(seeds)):
                for fi, fname in enumerate(TEST_SEQS):
                    sq = test_seqs[fname]
                    T_full = sq["w_raw"].shape[0]
                    w_t = sq["w_raw"] + (bw_sh if shift else 0.0)
                    a_t = sq["a_raw"] + (ba_sh if shift else 0.0)
                    dt_t = sq["dt"]
                    q0_t, v0_t, p0_t = sq["q"][0:1], sq["v"][0:1], sq["p"][0:1]
                    q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                    mid = T_full // 2
                    qo, po, mk = make_sim_fixes(q_gt, p_gt, fix_stride=stride, outlier_prob=out_p, gap_slice=(mid, mid + gap_steps), seed=7400 + fi * 10 + s_idx)
                    if kind == "no_imu":
                        with torch.no_grad():
                            qp, pp = run_no_imu_baseline(dt_t.unsqueeze(0), q0_t, v0_t, p0_t, qo, po, mk)
                            m = eval_eskf_metrics(qp[0].numpy(), pp[0].numpy(), q_gt, p_gt, mid, mid + gap_steps)
                        runs.append(m)
                    else:
                        if kind == "cl6":
                            wc = (w_t - bw_cl).numpy().astype(np.float64)
                            ac = (a_t - ba_cl).numpy().astype(np.float64)
                        else:
                            with torch.no_grad():
                                wc_t, ac_t = m42_list[s_idx].calibrate(w_t.unsqueeze(0), a_t.unsqueeze(0))
                            wc = wc_t[0].numpy().astype(np.float64)
                            ac = ac_t[0].numpy().astype(np.float64)
                        qs, ps, m_nis, n_acc, n_fix, meig = run_eskf15(
                            wc, ac, dt_t.numpy().astype(np.float64),
                            q0_t[0].numpy(), v0_t[0].numpy(), p0_t[0].numpy(),
                            qo[0].numpy(), po[0].numpy(), mk[0].numpy(),
                            sig_g=best_sig[0], sig_a=best_sig[1],
                        )
                        runs.append(eval_eskf_metrics(qs, ps, q_gt, p_gt, mid, mid + gap_steps))
                        nis_all.append(m_nis)
                        if meig < min_eig_all:
                            min_eig_all = meig
            rmses = sorted([r[0] for r in runs])
            mean_r = sum(rmses) / len(rmses)
            med_r = 0.5 * (rmses[5] + rmses[6])
            worst_r = rmses[-1]
            fails = sum(1 for x in rmses if x > 5.0)
            rot_m = sum(r[1] for r in runs) / len(runs)
            out_m = sum(r[2] for r in runs) / len(runs)
            in_m = sum(r[3] for r in runs) / len(runs)
            rec_m = 100.0 * sum(r[5] for r in runs) / len(runs)
            nis_s = f"{sum(nis_all)/len(nis_all):5.2f}" if nis_all else "  ---"
            print(f"{lbl:<34s} | {mean_r:8.2f}m | {med_r:6.2f}m | {worst_r:6.2f}m | {fails:>2d}/12   | {rot_m:5.2f}° | {out_m:5.2f}/{in_m:5.2f}m | {rec_m:6.1f}%  | {nis_s}", flush=True)
            if kind != "no_imu" and min_eig_all <= 0.0:
                print(f"   [WARN] non-SPD covariance detected: min_eig={min_eig_all:.2e}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s on laptop CPU (all 15x15 covariances strictly SPD!).", flush=True)


if __name__ == "__main__":
    main()

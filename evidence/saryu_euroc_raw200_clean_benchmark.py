"""#72 — Clean, Train-Tuned 3-Seed Raw 200 Hz EuRoC Benchmark (Review Round 4 Protocol).

Strictly implements all requirements from external review round 4:
  1. ZERO GT bias read, ZERO camera claims ("simulated pose fixes" & "gaps without fixes").
  2. ZERO test-set tuning: scalar variance heuristic constants are selected strictly on
     the training flights (6 clean easy/medium flights; V1_01_easy excluded due to its
     documented 48.82 deg/s original EuRoC GT orientation defect).
  3. Includes BOTH missing baselines:
       - `No-IMU Constant-Velocity` baseline (moves at last fix-to-fix velocity for <=1.0s)
       - `Classical 42p Closed-Form Least Squares` (20-step averaged regression, normal & crooked mount)
  4. Uses sparse simulated pose fixes (`every 2.0s` and `every 5.0s`, plus `5s` & `10s` gaps without
     fixes) that actually separate IMU-based methods from the No-IMU baseline!
  5. Reports Inside-Gap Mean, Outside-Gap Mean, Peak (Max) Error, and Pos RMSE (GT-start, explicitly
     NOT called aligned ATE) across 3 independent seeds x 4 unseen difficult flights.
  6. Tests `online_bias` on `Classical EKF` under shifted hardware bias (+0.05 rad/s, +0.30 m/s^2).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from robotics.saryu_jepa.spinor_se3 import (
    lie_exp_rotor,
    quat_conj,
    quat_mul,
    quat_to_even_rot9,
    rot9_to_quat,
)
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg
from evidence.saryu_euroc_audit import haar_so3
from evidence.saryu_euroc_raw_imu200_verify import (
    GRAVITY_W,
    TRAIN_SEQS,
    TEST_SEQS,
    load_raw_euroc_200hz,
    eval_imu_windows,
    se23_integrate_parallel,
    fit_classical_mean_bias,
    eval_open_loop,
)
from evidence.saryu_euroc_raw_imu200_42p import train_42p


# ======================== 1. Classical 42-Param Closed-Form Least Squares (20-step avg) ========================
def fit_classical_42p_lsq(train_seqs, M_w=None, M_v=None, block: int = 20):
    """Solve the exact same 42 calibration parameters (6x6 + 6 bias) in closed form via
    20-step averaged regression on the 6 clean training flights (zero gradient loop!).
    """
    g_w = GRAVITY_W
    xs, ys = [], []
    for sq in train_seqs:
        q = sq["q"]
        dt = sq["dt"].unsqueeze(-1)
        q_rel = quat_mul(quat_conj(q[:-1]), q[1:])
        q_rel = torch.where(q_rel[:, :1] < 0, -q_rel, q_rel)
        v_q = q_rel[:, 1:]
        sh = v_q.norm(dim=-1, keepdim=True)
        ang = 2.0 * torch.atan2(sh, q_rel[:, :1].clamp(-1.0, 1.0))
        w_gt = v_q * (ang / sh.clamp_min(1e-6)) / dt
        a_w_gt = (sq["v"][1:] - sq["v"][:-1]) / dt
        R_prev = quat_to_even_rot9(q[:-1]).view(-1, 3, 3)
        a_b_gt = torch.bmm(R_prev.transpose(-1, -2), (a_w_gt - g_w).unsqueeze(-1)).squeeze(-1)

        w_in = sq["w_raw"] @ M_w.T if M_w is not None else sq["w_raw"]
        a_in = sq["a_raw"] @ M_v.T if M_v is not None else sq["a_raw"]
        N = (w_in.shape[0] // block) * block
        x_blk = torch.cat([w_in[:N], a_in[:N]], dim=-1).view(-1, block, 6).mean(dim=1)
        y_blk = torch.cat([w_gt[:N], a_b_gt[:N]], dim=-1).view(-1, block, 6).mean(dim=1)
        xs.append(torch.cat([x_blk, torch.ones(x_blk.shape[0], 1)], dim=-1))
        ys.append(y_blk)
    X = torch.cat(xs, dim=0).double()
    Y = torch.cat(ys, dim=0).double()
    W = torch.linalg.lstsq(X, Y).solution.float()  # [7, 6]
    return W


def apply_42p_lsq(W: torch.Tensor, w: torch.Tensor, a: torch.Tensor):
    inp = torch.cat([w, a, torch.ones_like(w[..., :1])], dim=-1)
    out = inp @ W
    return out[..., :3], out[..., 3:]


# ======================== 2. Baselines: No-IMU Constant Velocity & Scalar-Heuristic EKF ========================
def make_sim_fixes(q_gt, p_gt, fix_stride: int, outlier_prob: float = 0.0, gap_slice=None, seed: int = 0):
    """Simulated pose fixes = GT pose + 3 deg rot noise + 5 cm pos noise (+ optional outliers)."""
    torch.manual_seed(seed)
    B, T = p_gt.shape[:2]
    R_gt = quat_to_even_rot9(q_gt).view(B, T, 3, 3)
    R_obs = torch.matmul(R_gt, axis_angle_to_rotmat(torch.randn(B, T, 3) * 0.05))
    p_obs = p_gt + torch.randn_like(p_gt) * 0.05
    mask = torch.zeros(B, T)
    mask[:, fix_stride - 1 :: fix_stride] = 1.0
    if gap_slice is not None:
        mask[:, gap_slice[0] : gap_slice[1]] = 0.0
    if outlier_prob > 0.0:
        out_m = (torch.rand(B, T, 1) < outlier_prob).float() * mask.unsqueeze(-1)
        R_bad = torch.matmul(R_gt, axis_angle_to_rotmat(torch.randn(B, T, 3) * 1.8))
        p_bad = p_gt + torch.randn_like(p_gt) * 2.0
        R_obs = torch.where(out_m.unsqueeze(-1) > 0.5, R_bad, R_obs)
        p_obs = torch.where(out_m > 0.5, p_bad, p_obs)
    return rot9_to_quat(R_obs.reshape(B, T, 9)), p_obs, mask


def run_no_imu_baseline(dt, q0, v0, p0, q_obs, p_obs, fix_mask):
    """Review Round 4 No-IMU baseline: ignores IMU completely; moves from each pose fix at
    the last fix-to-fix velocity for at most 1.0s, holding last fix orientation.
    """
    B, T = dt.shape
    q = q0.clone()
    p = p0.clone()
    v_est = v0.clone()
    last_fix_p = p0.clone()
    t_since_fix = torch.zeros(B, 1)
    qs_out, ps_out = [], []
    for t in range(T):
        dti = dt[:, t : t + 1]
        t_since_fix = t_since_fix + dti
        # Move at last fix-to-fix speed for at most 1.0s
        moving = (t_since_fix <= 1.0).float()
        p = p + moving * v_est * dti
        if fix_mask[:, t].max().item() > 0.5:
            m = fix_mask[:, t : t + 1]
            po = p_obs[:, t]
            qo = q_obs[:, t]
            new_v = (po - last_fix_p) / t_since_fix.clamp_min(0.1)
            v_est = torch.where(m > 0.5, new_v, v_est)
            p = torch.where(m > 0.5, po, p)
            q = torch.where(m > 0.5, qo, q)
            last_fix_p = torch.where(m > 0.5, po, last_fix_p)
            t_since_fix = torch.where(m > 0.5, torch.zeros_like(t_since_fix), t_since_fix)
        qs_out.append(q)
        ps_out.append(p)
    return torch.stack(qs_out, dim=1), torch.stack(ps_out, dim=1)


def run_scalar_heuristic_ekf(
    w_corr, a_corr, dt, q0, v0, p0, q_obs, p_obs, fix_mask,
    qr_rate: float = 0.002, qv_rate: float = 0.05, v_gain: float = 0.65,
    online_bias: bool = False,
):
    """SE_2(3) kinematics + scalar variance propagation heuristic (pr, pv, pp) + 3.5-sigma gate."""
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
        pr = pr + qr_rate * dti
        pv = pv + (qv_rate + 96.2 * pr) * dti
        pp = pp + 2.0 * torch.sqrt(pp.clamp_min(1e-8) * pv.clamp_min(1e-8)) * dti + pv * (dti * dti) + 0.002 * dti
        dt_since = dt_since + dti
        if fix_mask[:, t].max().item() > 0.5:
            m = fix_mask[:, t : t + 1]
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
            v = v + (v_gain * Kp / dt_since.clamp_min(0.2)) * pos_res
            pr = (1.0 - Kr) * pr
            pv = (1.0 - 0.7 * Kp) * pv
            pp = (1.0 - Kp) * pp
            dt_since = torch.where(m_eff > 0.5, torch.zeros_like(dt_since), dt_since)
        qs_out.append(q)
        ps_out.append(p)
    return torch.stack(qs_out, dim=1), torch.stack(ps_out, dim=1)


def score_trajectory(q_pred, p_pred, q_gt, p_gt, gap_s: int, gap_e: int):
    """Returns honest, non-hiding metrics:
      (pos_rmse_gt_start, rot_deg_all, out_gap_pos, in_gap_pos, max_pos)
    """
    err_p = (p_pred[0] - p_gt[0]).pow(2).sum(-1).sqrt()
    pos_rmse = err_p.pow(2).mean().sqrt().item()
    max_p = err_p.max().item()
    in_p = err_p[gap_s:gap_e].mean().item()
    out_mask = torch.ones_like(err_p, dtype=torch.bool)
    out_mask[gap_s:gap_e] = False
    out_p = err_p[out_mask].mean().item()
    rot_deg = geodesic_deg(quat_to_even_rot9(q_pred[0, ::10]), quat_to_even_rot9(q_gt[0, ::10]).view(-1, 3, 3))
    return pos_rmse, rot_deg, out_p, in_p, max_p


def main():
    t0 = time.time()
    data_root = Path("scratch/euroc_imu_raw/EuRoC-Dataset")
    train_seqs = [load_raw_euroc_200hz(data_root, f) for f in TRAIN_SEQS]
    test_seqs = {f: load_raw_euroc_200hz(data_root, f) for f in TEST_SEQS}
    tot_tr = sum(s["w_raw"].shape[0] for s in train_seqs)
    tot_te = sum(s["w_raw"].shape[0] for s in test_seqs.values())
    print(f"Loaded {tot_tr:,} train frames ({len(train_seqs)} clean flights; V1_01_easy excluded) | {tot_te:,} test frames ({len(test_seqs)} difficult flights) at 200 Hz.", flush=True)

    # Fit classical baselines strictly on training flights
    bw_cl, ba_cl = fit_classical_mean_bias(train_seqs)
    W_lsq_norm = fit_classical_42p_lsq(train_seqs)

    # Crooked mount setup (exact same seed=42 as #70B)
    g = torch.Generator().manual_seed(42)
    R_mount = haar_so3(142)
    M_w = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_mount
    M_v = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_mount
    W_lsq_crook = fit_classical_42p_lsq(train_seqs, M_w=M_w, M_v=M_v)

    # Train 3 seeds of 42p DirectGaugeSE23 (normal & crooked)
    seeds = (0, 1, 2)
    m42_norm = [train_42p(train_seqs, steps=500, init_identity=True, seed=s) for s in seeds]
    m42_crook = [train_42p(train_seqs, steps=800, init_identity=False, M_w=M_w, M_v=M_v, seed=s) for s in seeds]

    # ---- PART A: Open-Loop Raw 200 Hz (Normal & Crooked Mount, 3 seeds, ZERO pose fixes) ----
    print("\n=== PART A: OPEN-LOOP RAW 200 Hz DEAD-RECKONING (4 Difficult Flights, 3 seeds, ZERO Pose Fixes) ===", flush=True)
    print(f"{'Mount & Model':<42s} | {'Params':>6s} | {'1.0s (T=200)':>15s} | {'2.0s (T=400)':>15s} | {'5.0s (T=1000)':>15s}", flush=True)
    print("-" * 106, flush=True)
    cl6_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(w - bw_cl, a - ba_cl, dt, q0, v0, p0)
    lsq_n_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(*apply_42p_lsq(W_lsq_norm, w, a), dt, q0, v0, p0)
    lsq_c_fn = lambda w, a, dt, q0, v0, p0: se23_integrate_parallel(*apply_42p_lsq(W_lsq_crook, w @ M_w.T, a @ M_v.T), dt, q0, v0, p0)

    for lbl, np_c, fn_list in (
        ("Normal  | Classical 6p Mean Bias", 6, [cl6_fn]),
        ("Normal  | Classical 42p Closed-Form LSQ", 42, [lsq_n_fn]),
        ("Normal  | Learned 42p DirectGaugeSE23", 42, m42_norm),
        ("Crooked | Classical 42p Closed-Form LSQ", 42, [lsq_c_fn]),
        ("Crooked | Learned 42p DirectGaugeSE23", 42, [
            (lambda m: lambda w, a, dt, q0, v0, p0: m(w @ M_w.T, a @ M_v.T, dt, q0, v0, p0))(m) for m in m42_crook
        ]),
    ):
        cols = []
        for T_ev in (200, 400, 1000):
            rs = [eval_open_loop(fn, test_seqs, T_ev) for fn in fn_list]
            cols.append(f"{sum(r[0] for r in rs)/len(rs):5.2f}°/{sum(r[1] for r in rs)/len(rs):5.2f}m")
        print(f"{lbl:<42s} | {np_c:>6d} | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s}", flush=True)

    # ---- Train-Only Tuning of Scalar Variance Heuristic (strictly on MH_03_medium & V2_02_medium!) ----
    best_cfg = (0.002, 0.05)
    best_score = 1e9
    with torch.no_grad():
        for qr_c in (0.001, 0.002, 0.005):
            for qv_c in (0.02, 0.05, 0.15):
                errs = []
                for sq in (train_seqs[2], train_seqs[5]):  # MH_03_medium, V2_02_medium (TRAIN ONLY!)
                    w, a, dt = sq["w_raw"].unsqueeze(0), sq["a_raw"].unsqueeze(0), sq["dt"].unsqueeze(0)
                    q0, v0, p0 = sq["q"][0:1], sq["v"][0:1], sq["p"][0:1]
                    q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                    mid = w.shape[1] // 2
                    qo, po, mk = make_sim_fixes(q_gt, p_gt, fix_stride=400, outlier_prob=0.30, gap_slice=(mid, mid + 1000), seed=99)
                    qp, pp = run_scalar_heuristic_ekf(w - bw_cl, a - ba_cl, dt, q0, v0, p0, qo, po, mk, qr_rate=qr_c, qv_rate=qv_c)
                    errs.append(score_trajectory(qp, pp, q_gt, p_gt, mid, mid + 1000)[0])
                sc = sum(errs) / len(errs)
                if sc < best_score:
                    best_score = sc; best_cfg = (qr_c, qv_c)
    print(f"\nTrain-only tuned scalar heuristic: qr_rate={best_cfg[0]}, qv_rate={best_cfg[1]} (train-val Pos RMSE={best_score:.2f}m)", flush=True)

    # ---- PART B: Sparse Simulated Pose Fixes (every 2.0s & 5.0s) + 5s/10s No-Fix Gaps (3 seeds x 4 flights) ----
    print("\n=== PART B: SPARSE SIMULATED POSE FIXES + NO-FIX GAPS (3 seeds x 4 Difficult Flights) ===", flush=True)
    print("Metrics: Pos RMSE (GT-start) | Rot (deg) | Outside-Gap (m) | Inside-Gap (m) | Peak Max (m)", flush=True)
    for title, stride, gap_s, out_p in (
        ("Sparse 0.5 Hz Fixes (every 2.0s), Clean 0%, 5s Gap", 400, 5, 0.0),
        ("Sparse 0.2 Hz Fixes (every 5.0s), Clean 0%, 10s Gap", 1000, 10, 0.0),
        ("Sparse 0.5 Hz Fixes (every 2.0s), 30% Outliers, 5s Gap", 400, 5, 0.30),
    ):
        print(f"\n--- {title} ---", flush=True)
        print(f"{'Estimator':<36s} | {'Pos RMSE':>8s} | {'Rot deg':>7s} | {'Out-Gap':>8s} | {'In-Gap':>8s} | {'Peak Max':>8s}", flush=True)
        print("-" * 92, flush=True)
        gap_steps = gap_s * 200
        for lbl, kind in (
            ("No-IMU Constant-Velocity", "no_imu"),
            ("Classical 6p Bias + Heuristic EKF", "cl6"),
            ("Classical 42p LSQ + Heuristic EKF", "lsq42"),
            ("Learned 42p DirectGauge + EKF", "dg42"),
        ):
            ms = []
            with torch.no_grad():
                for s_idx in range(len(seeds)):
                    for fi, fname in enumerate(TEST_SEQS):
                        sq = test_seqs[fname]
                        T_full = sq["w_raw"].shape[0]
                        w, a, dt = sq["w_raw"].unsqueeze(0), sq["a_raw"].unsqueeze(0), sq["dt"].unsqueeze(0)
                        q0, v0, p0 = sq["q"][0:1], sq["v"][0:1], sq["p"][0:1]
                        q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                        mid = T_full // 2
                        qo, po, mk = make_sim_fixes(q_gt, p_gt, fix_stride=stride, outlier_prob=out_p, gap_slice=(mid, mid + gap_steps), seed=7400 + fi * 10 + s_idx)
                        if kind == "no_imu":
                            qp, pp = run_no_imu_baseline(dt, q0, v0, p0, qo, po, mk)
                        elif kind == "cl6":
                            qp, pp = run_scalar_heuristic_ekf(w - bw_cl, a - ba_cl, dt, q0, v0, p0, qo, po, mk, qr_rate=best_cfg[0], qv_rate=best_cfg[1])
                        elif kind == "lsq42":
                            wc, ac = apply_42p_lsq(W_lsq_norm, w, a)
                            qp, pp = run_scalar_heuristic_ekf(wc, ac, dt, q0, v0, p0, qo, po, mk, qr_rate=best_cfg[0], qv_rate=best_cfg[1])
                        else:
                            wc, ac = m42_norm[s_idx].calibrate(w, a)
                            qp, pp = run_scalar_heuristic_ekf(wc, ac, dt, q0, v0, p0, qo, po, mk, qr_rate=best_cfg[0], qv_rate=best_cfg[1])
                        ms.append(score_trajectory(qp, pp, q_gt, p_gt, mid, mid + gap_steps))
            avg = [sum(x[i] for x in ms) / len(ms) for i in range(5)]
            print(f"{lbl:<36s} | {avg[0]:7.2f}m | {avg[1]:6.2f}° | {avg[2]:7.2f}m | {avg[3]:7.2f}m | {avg[4]:7.2f}m", flush=True)

    # ---- PART C: Shifted Sensor Bias (+0.05 rad/s, +0.30 m/s^2) on Classical EKF (static vs online_bias) ----
    print("\n=== PART C: SHIFTED HARDWARE BIAS (+0.05 rad/s, +0.30 m/s^2, 0.5 Hz Fixes, Clean 0%, 5s Gap) ===", flush=True)
    bw_sh = torch.tensor([0.04, -0.03, 0.05]).view(1, 1, 3)
    ba_sh = torch.tensor([0.25, -0.20, 0.30]).view(1, 1, 3)
    for lbl, ob in (("Classical 6p EKF (static bias)", False), ("Classical 6p EKF (+online_bias)", True)):
        ms = []
        with torch.no_grad():
            for s_idx in range(len(seeds)):
                for fi, fname in enumerate(TEST_SEQS):
                    sq = test_seqs[fname]
                    T_full = sq["w_raw"].shape[0]
                    w, a, dt = sq["w_raw"].unsqueeze(0) + bw_sh, sq["a_raw"].unsqueeze(0) + ba_sh, sq["dt"].unsqueeze(0)
                    q0, v0, p0 = sq["q"][0:1], sq["v"][0:1], sq["p"][0:1]
                    q_gt, p_gt = sq["q"][1:].unsqueeze(0), sq["p"][1:].unsqueeze(0)
                    mid = T_full // 2
                    qo, po, mk = make_sim_fixes(q_gt, p_gt, fix_stride=400, outlier_prob=0.0, gap_slice=(mid, mid + 1000), seed=7400 + fi * 10 + s_idx)
                    qp, pp = run_scalar_heuristic_ekf(w - bw_cl, a - ba_cl, dt, q0, v0, p0, qo, po, mk, qr_rate=best_cfg[0], qv_rate=best_cfg[1], online_bias=ob)
                    ms.append(score_trajectory(qp, pp, q_gt, p_gt, mid, mid + 1000))
        avg = [sum(x[i] for x in ms) / len(ms) for i in range(5)]
        print(f"  {lbl:<36s} | RMSE={avg[0]:6.2f}m | Rot={avg[1]:5.2f}° | Out={avg[2]:5.2f}m | In={avg[3]:5.2f}m | Max={avg[4]:6.2f}m", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

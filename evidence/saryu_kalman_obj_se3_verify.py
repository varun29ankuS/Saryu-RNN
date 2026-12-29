"""Local CPU Benchmark #59: Closing Gaps 1 & 2 — Differentiable Neural EKF + Object-Centric SE(3)-Matrix2D.

  TEST A (Gap 2 — State-Dependent Uncertainty / Neural EKF under Variable Blackouts + Outlier Landmarks):
    Crooked noisy IMU (R_mount + skew + bias + sigma=0.05) + variable-interval landmarks where
    30% of landmarks are CORRUPTED OUTLIERS (large rot/pos jump, with NO ground-truth outlier label —
    only the innovation residual between prediction and observation reveals it!).
    Compares (3 seeds, trained T=24 -> eval T=24, T=64, T=128):
      1. Open-Loop Dual-Quat SE(3)
      2. GRU (+ landmark)
      3. 2L Causal Transformer (+ landmark)
      4. Fixed-Gain ClosedLoopDualQuatSE3 (#58 — cannot reject outliers!)
      5. KalmanDualQuatSE3 (per-head uncertainty P_t + innovation-gated Kalman gain K = P / (P + R(innov)))

  TEST B (Gap 1 — Object-Centric 3D Scene Memory: SE(3) <-> Matrix2D Relative-Frame Binding):
    Robot moves in 3D SE(3). At t=0..3, it observes 4 objects (keys 0..3) in its CURRENT ego frame
    (R_local, p_local). It then wanders for T=12 (1x), T=48 (4x), or T=96 (8x) steps of random 3D
    rotations & translations. At t=T-1, queried with a random object key k -> must predict object k's
    3D pose (R, p) in the robot's CURRENT ego frame: T_ego(T-1)^{-1} @ T_ego(t_k) @ T_local!
    Compares (3 seeds):
      1. GRU
      2. 2L Causal Transformer
      3. Uncoupled Dual-Quat SE(3) || Matrix2D (parallel concat, no explicit SE(3)<->Matrix2D binding)
      4. Coupled Object-Centric SE(3)-Matrix2D (lifts local obs to world frame via T_ego, stores in
         Matrix2D, recalls T_world on query, transforms back to current ego frame via T_ego^{-1}!)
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
from evidence.saryu_spinor_imu_trigeo_verify import CrookedNoisyIMUSensor, CompactMatrix2D
from robotics.saryu_jepa.spinor_se3 import (
    ClosedLoopDualQuatSE3Layer,
    DualQuatSE3Layer,
    dual_quat_mul,
    dual_quat_to_pose,
    pose_to_dual_quat,
    quat_conj,
    quat_mul,
    quat_to_even_rot9,
)


# ======================== 1. Gap 2: Differentiable Neural EKF (KalmanDualQuatSE3) ========================
class KalmanDualQuatSE3Layer(nn.Module):
    """Dual-Quaternion SE(3) Neural EKF with per-head uncertainty P_t and innovation-gated Kalman gain.

    - Blind step: P_r += q_proc_r, P_p += q_proc_p  (uncertainty grows during dead-reckoning!)
    - Landmark step: computes geometric innovation (geodesic quat distance + Euclidean pos residual),
      predicts observation noise variance R_obs = softplus(MLP(innov)), computes exact Kalman gain:
        K = P / (P + R_obs),   P <- (1 - K) * P
      Automatically trusts crisp fixes after long blackouts AND rejects corrupted outlier fixes!
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.n_heads = n_heads
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_heads)
        self.anchor_q_proj = nn.Linear(in_dim, 4 * n_heads)
        self.anchor_p_proj = nn.Linear(in_dim, 3 * n_heads)
        # Learnable process noise per step (positive via softplus)
        self.log_q_r = nn.Parameter(torch.full((n_heads, 1), -2.5))
        self.log_q_p = nn.Parameter(torch.full((n_heads, 1), -2.5))
        # Innovation -> observation noise variance R_obs (Mahalanobis-like outlier rejection!)
        self.r_net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.r_net[-1].bias)

    def init_state(self, B: int, device=None, dtype=None):
        qr0, qd0 = self.se3.init_state(B, device=device, dtype=dtype)
        pr0 = torch.full((B, self.n_heads, 1), 0.05, device=device, dtype=dtype)
        pp0 = torch.full((B, self.n_heads, 1), 0.05, device=device, dtype=dtype)
        return qr0, qd0, pr0, pp0

    def forward(self, x_seq: torch.Tensor, anchor_seq: torch.Tensor, anchor_mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        rr, rd = self.se3._step_dual_rotor(x_seq)
        qr, qd, pr, pp = self.init_state(B, x_seq.device, x_seq.dtype)
        q_proc_r = F.softplus(self.log_q_r).unsqueeze(0)  # [1, H, 1]
        q_proc_p = F.softplus(self.log_q_p).unsqueeze(0)

        outs = []
        for t in range(T):
            # 1. Predict step on SE(3) + grow uncertainty
            qr, qd = dual_quat_mul(qr, qd, rr[:, t], rd[:, t])
            pr = pr + q_proc_r
            pp = pp + q_proc_p

            # 2. Sparse innovation-gated Kalman update
            m = anchor_mask[:, t].view(B, 1, 1)
            q_obs = F.normalize(self.anchor_q_proj(anchor_seq[:, t]).view(B, self.n_heads, 4), dim=-1, eps=1e-6)
            p_obs = self.anchor_p_proj(anchor_seq[:, t]).view(B, self.n_heads, 3)

            dot = (qr * q_obs).sum(dim=-1, keepdim=True)
            q_obs_a = torch.where(dot < 0, -q_obs, q_obs)
            p_pred = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]

            # Geometric innovation features (rotation chord dist, pos dist, current uncertainties)
            innov_r = (1.0 - dot.abs().clamp(0.0, 1.0))  # [B, H, 1] in [0, 1]
            innov_p = (p_obs - p_pred).norm(dim=-1, keepdim=True)  # [B, H, 1]
            r_raw = self.r_net(torch.cat([innov_r, innov_p, pr.clamp_max(5.0), pp.clamp_max(5.0)], dim=-1))
            R_r = F.softplus(r_raw[..., 0:1]) + 1e-4
            R_p = F.softplus(r_raw[..., 1:2]) + 1e-4

            # Exact Kalman gain K = P / (P + R), gated by landmark mask
            Kr = (pr / (pr + R_r)) * m
            Kp = (pp / (pp + R_p)) * m

            qr = F.normalize((1.0 - Kr) * qr + Kr * q_obs_a, dim=-1, eps=1e-6)
            p_fused = (1.0 - Kp) * p_pred + Kp * p_obs
            qr, qd = pose_to_dual_quat(qr, p_fused)
            pr = (1.0 - Kr) * pr
            pp = (1.0 - Kp) * pp

            outs.append(self.se3._readout(qr, qd))
        return torch.stack(outs, dim=1)


def make_outlier_vio_batch(B: int, T: int, imu: CrookedNoisyIMUSensor):
    """Crooked noisy IMU + sparse landmarks (every ~12 steps) where 30% are CORRUPTED OUTLIERS!"""
    wv, Rs, ps = se3_batch(B, T)
    imu_obs = imu.observe(wv)
    mask = torch.zeros(B, T)
    # Sparse landmarks at t = 11, 23, 35, ... (plus random dropout for variable blackout length!)
    for t in range(11, T, 12):
        keep = (torch.rand(B) > 0.25).float()
        mask[:, t] = keep
    # Base noisy landmark (~4 deg, 0.06 pos)
    rot_n = axis_angle_to_rotmat(torch.randn(B, T, 3) * 0.07)
    R_obs = torch.matmul(Rs, rot_n)
    p_obs = ps + torch.randn_like(ps) * 0.06
    # 30% CORRUPTED OUTLIERS (huge ~100 deg rot glitch + 2.5m position jump — NO outlier flag given!)
    outlier = (torch.rand(B, T, 1) < 0.30).float() * mask.unsqueeze(-1)
    rot_bad = axis_angle_to_rotmat(torch.randn(B, T, 3) * 2.0)
    R_bad = torch.matmul(Rs, rot_bad)
    p_bad = ps + torch.randn_like(ps) * 2.5
    R_mix = torch.where(outlier.unsqueeze(-1) > 0.5, R_bad, R_obs).reshape(B, T, 9)
    p_mix = torch.where(outlier > 0.5, p_bad, p_obs)
    anc_raw = torch.cat([R_mix, p_mix], dim=-1) * mask.unsqueeze(-1)
    return imu_obs, anc_raw, mask, Rs, ps


def run_test_a(kind: str, imu: CrookedNoisyIMUSensor, seed: int, steps: int = 750):
    torch.manual_seed(seed)
    d = 32
    anc_in = None
    if kind == "open_se3":
        inp = nn.Linear(6, d)
        core = DualQuatSE3Layer(in_dim=d, n_heads=4)
    elif kind == "fixed_se3":
        inp = nn.Linear(6, d)
        anc_in = nn.Linear(12, d)
        core = ClosedLoopDualQuatSE3Layer(in_dim=d, n_heads=4)
    elif kind == "kalman_se3":
        inp = nn.Linear(6, d)
        anc_in = nn.Linear(12, d)
        core = KalmanDualQuatSE3Layer(in_dim=d, n_heads=4)
    elif kind == "gru":
        inp = nn.Linear(19, d)
        core = nn.GRU(d, d, batch_first=True)
    else:
        inp = nn.Linear(19, d)
        core = CausalTransformerCore(d=d, n_heads=4, n_layers=2)

    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_p.parameters())
    if anc_in is not None:
        params += list(anc_in.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)

    for _ in range(steps):
        imu_obs, anc_raw, mask, Rs, ps = make_outlier_vio_batch(64, 24, imu)
        if kind == "open_se3":
            y = core(inp(imu_obs))
        elif kind in ("fixed_se3", "kalman_se3"):
            y = core(inp(imu_obs), anc_in(anc_raw), mask)
        else:
            x = inp(torch.cat([imu_obs, anc_raw, mask.unsqueeze(-1)], dim=-1))
            y = core(x)[0] if kind == "gru" else core(x)
        loss = F.mse_loss(dec_r(y), Rs.reshape(64, 24, 9)) + F.mse_loss(dec_p(y), ps)
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (24, 64, 128):
            torch.manual_seed(9600 + T_ev)
            imu_obs, anc_raw, mask, Rs, ps = make_outlier_vio_batch(256, T_ev, imu)
            if kind == "open_se3":
                y = core(inp(imu_obs))
            elif kind in ("fixed_se3", "kalman_se3"):
                y = core(inp(imu_obs), anc_in(anc_raw), mask)
            else:
                x = inp(torch.cat([imu_obs, anc_raw, mask.unsqueeze(-1)], dim=-1))
                y = core(x)[0] if kind == "gru" else core(x)
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            res[T_ev] = (
                geodesic_deg(dec_r(y[:, -1]), Rs[:, -1]),
                (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms,
            )
    return sum(p.numel() for p in params), res


# ======================== 2. Gap 1: Object-Centric SE(3) <-> Matrix2D Scene Memory ========================
def dual_quat_inv(qr: torch.Tensor, qd: torch.Tensor):
    """Exact inverse of a unit dual quaternion: (qr*, qd*) -> satisfies (qr, qd)^{-1} (x) (qr, qd) = 1."""
    return quat_conj(qr), quat_conj(qd)


class CoupledObjectSE3Matrix2D(nn.Module):
    """Object-Centric 3D Scene Memory unifying Dual-Quat SE(3) ego-pose with Matrix2D associative storage!

    - Tracks ego-pose T_ego(t) in Dual-Quat SE(3) (exact O(log T) parallel scan!).
    - When observing an object (key k_t, local ego-frame pose T_local):
        1. Lifts local pose into WORLD frame:  T_world = T_ego(t) (x) T_local
        2. Stores world-frame pose features (R_world, p_world) in Matrix2D keyed by object key k_t!
    - On query (object key q_t):
        1. Recalls object's WORLD-frame pose T_world from Matrix2D
        2. Transforms back into CURRENT ego-frame via exact SE(3) inverse:
           T_rel(t) = T_ego(t)^{-1} (x) T_world!
    """

    def __init__(self, in_dim: int = 32, d_k: int = 8):
        super().__init__()
        self.d_k = d_k
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=2)
        # Local object observation -> dual quaternion (head 0 is canonical ego-frame)
        self.obj_q_proj = nn.Linear(in_dim, 4)
        self.obj_p_proj = nn.Linear(in_dim, 3)
        # Matrix2D key/query/write-gate storing 12D world pose (R9 + p3) per key!
        self.k_proj = nn.Linear(in_dim, d_k)
        self.q_proj = nn.Linear(in_dim, d_k)
        self.b_proj = nn.Linear(in_dim, 1)
        # Readout from ego-transformed recalled pose (12D) + ego pose (in_dim)
        self.out_proj = nn.Linear(12 + in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        # 1. Exact O(log T) parallel SE(3) ego-pose scan
        rr, rd = self.se3._step_dual_rotor(x_seq)
        qr0, qd0 = self.se3.init_state(B, x_seq.device, x_seq.dtype)
        from robotics.saryu_jepa.spinor_se3 import dual_quat_scan_parallel
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0, qd0)  # [B, T, H, 4]
        ego_feat = self.se3._readout(qr_seq, qd_seq)  # [B, T, in_dim]

        # Use head 0 as the shared 3D world-frame reference for object lifting & ego-frame querying
        eq_r, eq_d = qr_seq[:, :, 0], qd_seq[:, :, 0]  # [B, T, 4]
        R_ego = quat_to_even_rot9(eq_r).view(B, T, 3, 3)
        p_ego = 2.0 * quat_mul(eq_d, quat_conj(eq_r))[..., 1:]  # [B, T, 3]

        # 2. Lift local object observations -> WORLD frame: R_w = R_ego @ R_loc, p_w = p_ego + R_ego @ p_loc
        oq = F.normalize(self.obj_q_proj(x_seq), dim=-1, eps=1e-6)
        R_loc = quat_to_even_rot9(oq).view(B, T, 3, 3)
        p_loc = self.obj_p_proj(x_seq)  # [B, T, 3]
        R_world = torch.matmul(R_ego, R_loc).reshape(B, T, 9)
        p_world = p_ego + torch.matmul(R_ego, p_loc.unsqueeze(-1)).squeeze(-1)
        val_world = torch.cat([R_world, p_world], dim=-1)  # [B, T, 12]

        # 3. Store & recall 12D world poses in Matrix2D (d_k x 12)
        k = F.normalize(self.k_proj(x_seq), dim=-1, eps=1e-6)
        q = F.normalize(self.q_proj(x_seq), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.b_proj(x_seq))  # [B, T, 1]
        S = torch.zeros(B, self.d_k, 12, device=x_seq.device, dtype=x_seq.dtype)
        recalls = []
        for t in range(T):
            kt = k[:, t]
            vt = val_world[:, t]
            bt = beta[:, t].unsqueeze(-1)
            kS = torch.bmm(kt.unsqueeze(1), S)
            S = S + bt * torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1) - kS)
            rec = torch.bmm(q[:, t].unsqueeze(1), S).squeeze(1)  # [B, 12]
            recalls.append(rec)
        rec_world = torch.stack(recalls, dim=1)  # [B, T, 12]

        # 4. Transform recalled WORLD pose -> CURRENT EGO frame via exact SE(3) inverse!
        #    R_rel = R_ego^T @ R_rec,   p_rel = R_ego^T @ (p_rec - p_ego)
        R_rec = rec_world[..., :9].view(B, T, 3, 3)
        p_rec = rec_world[..., 9:]
        R_ego_T = R_ego.transpose(-1, -2)
        R_rel = torch.matmul(R_ego_T, R_rec).reshape(B, T, 9)
        p_rel = torch.matmul(R_ego_T, (p_rec - p_ego).unsqueeze(-1)).squeeze(-1)
        rel_pose = torch.cat([R_rel, p_rel], dim=-1)  # [B, T, 12]

        return self.out_proj(torch.cat([rel_pose, ego_feat], dim=-1))


class UncoupledSE3Matrix2D(nn.Module):
    """Fair control: same Dual-Quat SE(3) + Matrix2D running in parallel WITHOUT explicit SE(3)<->Matrix2D binding."""

    def __init__(self, in_dim: int = 32):
        super().__init__()
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=2)
        self.m2d = CompactMatrix2D(in_dim=in_dim, d_k=16)
        self.proj = nn.Linear(2 * in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.se3(x_seq), self.m2d(x_seq)], dim=-1))


def make_object_se3_batch(B: int, T: int):
    """4-object 3D ego-relative spatial memory episode:
      - Robot moves in 3D SE(3) for T steps (ego poses R_ego, p_ego).
      - At t=0..3, robot sees object k (k=0..3) at random world pose (R_obj_w, p_obj_w), observed
        ONLY in the robot's CURRENT ego frame at t=k:
          R_loc = R_ego(k)^T @ R_obj_w,  p_loc = R_ego(k)^T @ (p_obj_w - p_ego(k))
      - At t=T-1 (after 1x/4x/8x blind 3D wandering!), queried with random object key q_k ->
        must predict (R_obj_ego_final, p_obj_ego_final) in the robot's FINAL ego frame!
    """
    wv, R_ego, p_ego = se3_batch(B, T)
    # 4 random static 3D objects in the world
    R_obj_w = axis_angle_to_rotmat(torch.randn(B, 4, 3) * 1.2)  # [B, 4, 3, 3]
    p_obj_w = torch.randn(B, 4, 3) * 1.5  # [B, 4, 3]

    # Input token: [wv(6), write_flag(1), key_oh(4), R_loc(9), p_loc(3), query_flag(1)] = 24D
    obs = torch.zeros(B, T, 18)
    for k in range(4):
        R_ek_T = R_ego[:, k].transpose(-1, -2)
        R_loc = torch.bmm(R_ek_T, R_obj_w[:, k]).reshape(B, 9)
        p_loc = torch.bmm(R_ek_T, (p_obj_w[:, k] - p_ego[:, k]).unsqueeze(-1)).squeeze(-1)
        obs[:, k, 0] = 1.0
        obs[:, k, 1 + k] = 1.0
        obs[:, k, 5:14] = R_loc
        obs[:, k, 14:17] = p_loc

    q_k = torch.randint(0, 4, (B,))
    obs[:, -1, 17] = 1.0
    obs[torch.arange(B), -1, 1 + q_k] = 1.0

    # Ground-truth queried object pose in FINAL ego frame!
    R_qw = R_obj_w[torch.arange(B), q_k]
    p_qw = p_obj_w[torch.arange(B), q_k]
    R_ef_T = R_ego[:, -1].transpose(-1, -2)
    R_target = torch.bmm(R_ef_T, R_qw)  # [B, 3, 3]
    p_target = torch.bmm(R_ef_T, (p_qw - p_ego[:, -1]).unsqueeze(-1)).squeeze(-1)  # [B, 3]

    x_raw = torch.cat([wv, obs], dim=-1)  # [B, T, 24]
    return x_raw, R_ego, p_ego, R_target, p_target


def run_test_b(kind: str, seed: int, steps: int = 900):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(24, d)
    if kind == "gru":
        core = nn.GRU(d, d, batch_first=True)
    elif kind == "tf2":
        core = CausalTransformerCore(d=d, n_heads=4, n_layers=2)
    elif kind == "uncoupled":
        core = UncoupledSE3Matrix2D(in_dim=d)
    else:
        core = CoupledObjectSE3Matrix2D(in_dim=d, d_k=8)

    # Auxiliary ego-pose head (same for ALL models!) + primary queried-object ego-relative pose head
    dec_ego_r = nn.Linear(d, 9)
    dec_ego_p = nn.Linear(d, 3)
    dec_obj_r = nn.Linear(d, 9)
    dec_obj_p = nn.Linear(d, 3)
    params = (
        list(inp.parameters()) + list(core.parameters())
        + list(dec_ego_r.parameters()) + list(dec_ego_p.parameters())
        + list(dec_obj_r.parameters()) + list(dec_obj_p.parameters())
    )
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)

    for _ in range(steps):
        x_raw, R_ego, p_ego, R_tgt, p_tgt = make_object_se3_batch(64, 12)
        y = core(inp(x_raw))[0] if kind == "gru" else core(inp(x_raw))
        loss = (
            0.5 * F.mse_loss(dec_ego_r(y), R_ego.reshape(64, 12, 9))
            + 0.5 * F.mse_loss(dec_ego_p(y), p_ego)
            + 1.0 * F.mse_loss(dec_obj_r(y[:, -1]), R_tgt.reshape(64, 9))
            + 1.0 * F.mse_loss(dec_obj_p(y[:, -1]), p_tgt)
        )
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (12, 48, 96):
            torch.manual_seed(9700 + T_ev)
            x_raw, _, _, R_tgt, p_tgt = make_object_se3_batch(256, T_ev)
            y = core(inp(x_raw))[0] if kind == "gru" else core(inp(x_raw))
            p_rms = p_tgt.pow(2).mean().sqrt().item()
            deg = geodesic_deg(dec_obj_r(y[:, -1]), R_tgt)
            relp = (dec_obj_p(y[:, -1]) - p_tgt).pow(2).mean().sqrt().item() / p_rms
            res[T_ev] = (deg, relp)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    seeds = (0, 1, 2)
    imu = CrookedNoisyIMUSensor(seed=42, noise_std=0.05)

    print("=== TEST A (Gap 2): Neural EKF (KalmanDualQuatSE3) under Variable Blackouts + 30% Outlier Landmarks (3 seeds) ===", flush=True)
    print(f"{'Model (trained T=24)':<30s} | {'Params':>6s} | {'T=24 deg/relP':>14s} | {'T=64 deg/relP':>14s} | {'T=128 deg/relP':>14s}", flush=True)
    print("-" * 90, flush=True)
    for k, lbl in (
        ("open_se3", "Open-Loop Dual-Quat SE(3)"),
        ("gru", "GRU (+ outlier landmarks)"),
        ("tf2", "2L Transformer (+ outliers)"),
        ("fixed_se3", "Fixed-Gain ClosedLoop SE(3)"),
        ("kalman_se3", "Kalman Neural-EKF SE(3)"),
    ):
        rs = [run_test_a(k, imu, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:5.1f}°/{sum(r[1][T][1] for r in rs)/3:5.3f}"
            for T in (24, 64, 128)
        ]
        print(f"{lbl:<30s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>14s} | {cols[1]:>14s} | {cols[2]:>14s}", flush=True)

    print("\n=== TEST B (Gap 1): Object-Centric 3D Scene Memory (Query Object in CURRENT Ego Frame after 1x/4x/8x, 3 seeds) ===", flush=True)
    print(f"{'Model (trained T=12)':<30s} | {'Params':>6s} | {'1x (T=12)':>14s} | {'4x (T=48)':>14s} | {'8x (T=96)':>14s}", flush=True)
    print("-" * 90, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("tf2", "2L Causal Transformer"),
        ("uncoupled", "Uncoupled SE(3) || Matrix2D"),
        ("coupled", "Coupled Obj-SE(3)<->Matrix2D"),
    ):
        rs = [run_test_b(k, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:5.1f}°/{sum(r[1][T][1] for r in rs)/3:5.3f}"
            for T in (12, 48, 96)
        ]
        print(f"{lbl:<30s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>14s} | {cols[1]:>14s} | {cols[2]:>14s}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

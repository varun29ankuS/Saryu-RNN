"""#64 Component Ablation Study (CPU, 3 seeds): Isolating each geometric module in UnifiedSaryuBrain.

Tests 4 controlled variants on the EXACT same 100% closed-loop 3D occluded docking benchmark
(crooked noisy sensors + 30% unlabeled outlier fixes + hidden S_3 FREE/SLIP gain shifts):
  1. Full Unified Saryu Brain (DirectGaugeKalmanSE3 + ObjectCentricSE3-Matrix2D + PureHH)
  2. w/o PureHH (removes hidden FREE/SLIP contact-mode tracker -> zeros h_mode)
  3. w/o Kalman Outlier Gate (replaces learned innovation-gated R_obs with fixed gain K=0.5)
  4. w/o SE(3)<->Matrix2D World Binding (stores raw local p_loc without R_ego/p_ego lifting/inversion)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from evidence.saryu_unified_brain_verify import (
    CrookedSensor,
    UnifiedSaryuBrain,
    build_s3,
    eval_closed_loop,
    make_expert_episodes,
)
from robotics.saryu_jepa.spinor_se3 import (
    dual_quat_mul,
    dual_quat_to_pose,
    lie_exp_rotor,
    pose_to_dual_quat,
    quat_conj,
    quat_mul,
    rot9_to_quat,
)


class AblatedSaryuBrain(UnifiedSaryuBrain):
    """UnifiedSaryuBrain with single-component ablation toggles for causal attribution."""

    def __init__(self, ablation: str = "full", d_k: int = 6, d_hh: int = 16):
        super().__init__(d_k=d_k, d_hh=d_hh)
        self.ablation = ablation

    def _ekf_step_fixed_gain(self, imu_t, ekf_st, anc_t, mask_t):
        qr, qd, pr, pp = ekf_st
        w = self.ekf.w_cal(imu_t)
        v = self.ekf.v_cal(imu_t)
        rr = lie_exp_rotor(w)
        rd = 0.5 * quat_mul(rr, torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1))
        qr, qd = dual_quat_mul(qr, qd, rr, rd)
        m = mask_t.view(-1, 1)
        q_obs = rot9_to_quat(anc_t[..., :9])
        p_obs = anc_t[..., 9:]
        dot = (qr * q_obs).sum(dim=-1, keepdim=True)
        q_obs_a = torch.where(dot < 0, -q_obs, q_obs)
        p_pred = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]
        K = 0.5 * m  # fixed gain: no uncertainty P_t, no innovation-gated outlier rejection!
        qr = F.normalize((1.0 - K) * qr + K * q_obs_a, dim=-1, eps=1e-6)
        p_fused = (1.0 - K) * p_pred + K * p_obs
        qr, qd = pose_to_dual_quat(qr, p_fused)
        return dual_quat_to_pose(qr, qd), (qr, qd, pr, pp)

    def step(self, imu_t, anc_t, mask_t, ext_t, state):
        B = imu_t.shape[0]
        ekf_st, hh_st, S_prev = state

        if self.ablation == "no_kalman":
            (R9, p_ego), ekf_next = self._ekf_step_fixed_gain(imu_t, ekf_st, anc_t, mask_t)
        else:
            (R9, p_ego), ekf_next = self.ekf.step(imu_t, ekf_st, anc_t, mask_t)
        R_ego = R9.view(B, 3, 3)

        if self.ablation == "no_purehh":
            h_mode = torch.zeros(B, self.hh.mem_dim, device=imu_t.device, dtype=imu_t.dtype)
            hh_next = hh_st
        else:
            h_mode, hh_next = self.hh.step(self.ev_in(ext_t[:, 8:11]), hh_st)

        p_loc = ext_t[:, 4:7]
        w_feat = ext_t[:, 0:4]
        q_feat = torch.cat([ext_t[:, 7:8], ext_t[:, 1:4]], dim=-1)
        kt = F.normalize(self.k_proj(w_feat), dim=-1, eps=1e-6)
        qt = F.normalize(self.q_proj(q_feat), dim=-1, eps=1e-6)
        bt = torch.sigmoid(self.b_proj(w_feat)).unsqueeze(-1) * ext_t[:, 0:1].unsqueeze(-1)

        if self.ablation == "no_world_bind":
            # Ablation: store raw local glimpse directly without SE(3) world lifting or ego-frame inversion!
            val = p_loc
            kS = torch.bmm(kt.unsqueeze(1), S_prev)
            S_next = S_prev + bt * torch.bmm(kt.unsqueeze(2), val.unsqueeze(1) - kS)
            p_rel = torch.bmm(qt.unsqueeze(1), S_next).squeeze(1)
        else:
            p_world = p_ego + torch.bmm(R_ego, p_loc.unsqueeze(-1)).squeeze(-1)
            kS = torch.bmm(kt.unsqueeze(1), S_prev)
            S_next = S_prev + bt * torch.bmm(kt.unsqueeze(2), p_world.unsqueeze(1) - kS)
            p_rec_w = torch.bmm(qt.unsqueeze(1), S_next).squeeze(1)
            p_rel = torch.bmm(R_ego.transpose(-1, -2), (p_rec_w - p_ego).unsqueeze(-1)).squeeze(-1)

        v_cmd = self.motor(torch.cat([p_rel, h_mode, ext_t[:, 7:8]], dim=-1))
        return v_cmd, R9, p_ego, (ekf_next, hh_next, S_next)


def run_ablation(abl: str, cay, sensor, seed: int, steps: int = 750):
    torch.manual_seed(seed)
    model = AblatedSaryuBrain(ablation=abl, d_k=6, d_hh=16)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3)
    for _ in range(steps):
        imu_s, anc_s, mask_s, ext_s, act_s, Rs, ps = make_expert_episodes(48, 9, 12, cay, sensor)
        vp, Rp, pp = model(imu_s, anc_s, mask_s, ext_s)
        dock_m = ext_s[..., 7:8]
        loss_act = ((vp - act_s).pow(2) * dock_m).sum() / dock_m.sum().clamp_min(1.0)
        loss_pose = 0.5 * F.mse_loss(Rp, Rs) + 0.5 * F.mse_loss(pp, ps)
        loss = loss_act + loss_pose
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    r1 = eval_closed_loop(model, "saryu", 128, 9, 12, cay, sensor, seed=9000 + seed)
    r3 = eval_closed_loop(model, "saryu", 128, 35, 26, cay, sensor, seed=9500 + seed)
    return r1, r3


def main():
    t0 = time.time()
    cay = build_s3()
    sensor = CrookedSensor(seed=42)
    seeds = (0, 1, 2)
    print("=== #64 COMPONENT ABLATION STUDY (100% Closed-Loop 3D Occluded Docking, 3 seeds) ===", flush=True)
    print(f"{'Variant':<34s} | {'1x (T=24) Succ / Dist':>22s} | {'3x (T=64) Succ / Dist':>22s}", flush=True)
    print("-" * 84, flush=True)
    for abl, lbl in (
        ("full", "Full Unified Saryu Brain (1.9k)"),
        ("no_purehh", "  - w/o PureHH (no slip mode)"),
        ("no_kalman", "  - w/o Kalman Gate (fixed K=0.5)"),
        ("no_world_bind", "  - w/o SE(3)<->Mat2D World Bind"),
    ):
        rs = [run_ablation(abl, cay, sensor, s) for s in seeds]
        s1 = sum(r[0][0] for r in rs) / 3; d1 = sum(r[0][1] for r in rs) / 3
        s3 = sum(r[1][0] for r in rs) / 3; d3 = sum(r[1][1] for r in rs) / 3
        print(f"{lbl:<34s} | {s1:6.1f}% / {d1:5.2f}m      | {s3:6.1f}% / {d3:5.2f}m", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

"""#64 — Unified Minimal-Parameter Embodied Brain: Closed-Loop 3D Occluded Docking under
Crooked Noisy Sensors + 30% Outlier Landmarks + Hidden Contact/Slip Mode (CPU, 3 seeds).

Combines ALL THREE proven geometric primitives into ONE compact (~7k param) closed-loop agent:
  1. DirectGaugeKalmanSE3 (self-calibrating crooked noisy 6-axis sensor + 30% outlier fix rejection)
  2. ObjectCentricSE3Matrix2D (lifts t=0..2 local glimpses of 3 objects -> world frame in Matrix2D,
     recalls goal object k in CURRENT ego-frame via T_ego^{-1} o T_world during blind docking!)
  3. PureHH (tracks hidden 6-state S_3 drag/slip mode from sparse tactile events to modulate motor gain!)

Task (100% CLOSED-LOOP PHYSICS EVAL — model's own predicted actions move the 3D robot!):
  - Phase 1 (t=0..2): Robot moves in 3D SE(3) and briefly glimpses 3 static 3D targets (k=0,1,2)
    in its LOCAL ego-frame. After t=2, ALL targets are OCCLUDED (invisible)!
  - Phase 2 (blind 3D wandering: 9 steps in train T=24; 35 steps in 3x Long-Horizon T=64!):
    Robot wanders in 3D under crooked noisy sensors, sparse 30%-outlier fixes, and hidden S_3
    drag/slip mode transitions (Modes 0..2 = FREE 1.0x gain; Modes 3..5 = SLIP 0.4x gain).
  - Phase 3 (closed-loop docking: 12 steps in train; 26 steps in 3x eval):
    Goal command "dock to target k" turns on. Robot must output body-frame 3D velocity commands
    v_cmd to physically fly/dock within 0.35 m of the occluded target k!
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from evidence.saryu_spinor_verify import axis_angle_to_rotmat
from evidence.saryu_spinor_se3_verify import CausalTransformerCore
from evidence.saryu_euroc_audit import haar_so3
from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from robotics.saryu_jepa.spinor_se3 import (
    DirectGaugeKalmanSE3,
    quat_to_even_rot9,
)


def build_s3():
    perms = list(itertools.permutations(range(3)))
    idx = {p: i for i, p in enumerate(perms)}
    gens = [(0, 1, 2), (1, 0, 2), (0, 2, 1)]
    cay = torch.zeros(6, 3, dtype=torch.long)
    for i, p in enumerate(perms):
        for a, g in enumerate(gens):
            cay[i, a] = idx[tuple(p[g[k]] for k in range(3))]
    return cay


# Modes 0,1,2 = FREE (1.0x linear effectiveness); Modes 3,4,5 = SLIP (0.4x effectiveness -> must boost 2.5x!)
MODE_GAIN = torch.tensor([1.0, 1.0, 1.0, 0.4, 0.4, 0.4])


class CrookedSensor:
    def __init__(self, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        R_m = haar_so3(seed + 100)
        self.M_w = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_m
        self.M_v = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_m
        self.b_w = 0.04 * torch.randn(3, generator=g)
        self.b_v = 0.04 * torch.randn(3, generator=g)

    def observe(self, w: torch.Tensor, v_eff: torch.Tensor) -> torch.Tensor:
        w_o = w @ self.M_w.T + self.b_w + 0.02 * torch.randn_like(w)
        v_o = v_eff @ self.M_v.T + self.b_v + 0.02 * torch.randn_like(v_eff)
        return torch.cat([w_o, v_o], dim=-1)


def make_expert_episodes(B: int, T_wander: int, T_dock: int, cay: torch.Tensor, sensor: CrookedSensor):
    """Generate expert trajectories for Phase 1 (3 glimpses) + Phase 2 (wander) + Phase 3 (dock)."""
    T = 3 + T_wander + T_dock
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)

    # 3 static 3D targets in world space (within ~2.5 m)
    targets_w = torch.randn(B, 3, 3) * 1.4  # [B, 3, 3]
    goal_k = torch.randint(0, 3, (B,))
    goal_w = targets_w[torch.arange(B), goal_k]  # [B, 3]

    obs_list, anc_list, mask_list, extra_list, act_list, R_list, p_list = [], [], [], [], [], [], []
    for t in range(T):
        # Sparse tactile mode transition event
        u = torch.rand(B)
        ev = torch.zeros(B, dtype=torch.long)
        ev[u > 0.72] = 1
        ev[u > 0.86] = 2
        mode = cay[mode, ev]
        gain = MODE_GAIN[mode].unsqueeze(-1)  # [B, 1]

        # Expert body-frame twist
        if t < 3 + T_wander:
            w_cmd = torch.randn(B, 3) * 0.25
            v_cmd = torch.randn(B, 3) * 0.25
        else:
            w_cmd = torch.randn(B, 3) * 0.10  # mild rotation during docking
            # Exact body-frame vector to occluded target, compensated for SLIP gain!
            p_rel = torch.bmm(R.transpose(-1, -2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
            v_cmd = (0.55 * p_rel / gain).clamp(-0.65, 0.65)

        v_eff = v_cmd * gain
        R = torch.bmm(R, axis_angle_to_rotmat(w_cmd))
        p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)

        # Crooked noisy sensor observation
        imu_t = sensor.observe(w_cmd, v_eff)  # [B, 6]

        # Sparse landmark fix every 8 steps with 30% unlabeled outliers
        m_t = ((t > 0) and (t % 8 == 0)) * (torch.rand(B) > 0.20).float()
        rot_n = axis_angle_to_rotmat(torch.randn(B, 3) * 0.05)
        R_fix = torch.bmm(R, rot_n)
        p_fix = p + torch.randn_like(p) * 0.05
        out = (torch.rand(B, 1) < 0.30).float() * m_t.unsqueeze(-1)
        R_bad = torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 1.8))
        p_bad = p + torch.randn_like(p) * 2.0
        R_mix = torch.where(out.unsqueeze(-1) > 0.5, R_bad, R_fix).reshape(B, 9)
        p_mix = torch.where(out > 0.5, p_bad, p_fix)
        anc_t = torch.cat([R_mix, p_mix], dim=-1) * m_t.unsqueeze(-1)  # [B, 12]

        # Extra token: [write_flag(1), key_oh(3), p_loc(3), dock_flag(1), ev_oh(3)] = 11D
        ext = torch.zeros(B, 11)
        if t < 3:
            p_loc = torch.bmm(R.transpose(-1, -2), (targets_w[:, t] - p).unsqueeze(-1)).squeeze(-1)
            ext[:, 0] = 1.0
            ext[:, 1 + t] = 1.0
            ext[:, 4:7] = p_loc
        if t >= 3 + T_wander:
            ext[:, 7] = 1.0
            ext[torch.arange(B), 1 + goal_k] = 1.0
        ext[:, 8:11] = F.one_hot(ev, 3).float()

        obs_list.append(imu_t)
        anc_list.append(anc_t)
        mask_list.append(m_t)
        extra_list.append(ext)
        act_list.append(v_cmd)
        R_list.append(R.reshape(B, 9))
        p_list.append(p)

    return (
        torch.stack(obs_list, dim=1),
        torch.stack(anc_list, dim=1),
        torch.stack(mask_list, dim=1),
        torch.stack(extra_list, dim=1),
        torch.stack(act_list, dim=1),
        torch.stack(R_list, dim=1),
        torch.stack(p_list, dim=1),
    )


# ======================== 1. Unified Minimal-Parameter Saryu Embodied Brain ========================
class UnifiedSaryuBrain(nn.Module):
    """Combines DirectGaugeKalmanSE3 (158p) + ObjectCentricSE3-Matrix2D + PureHH contact-mode
    tracker + compact motor policy into ONE ~7k-param O(1)-memory closed-loop brain!
    """

    def __init__(self, d_k: int = 6, d_hh: int = 16):
        super().__init__()
        self.d_k = d_k
        # 1. Exact Direct-Gauge Neural EKF on SE(3) (158 params!)
        self.ekf = DirectGaugeKalmanSE3(in_dim=6)
        # 2. PureHH hidden contact/slip mode tracker (fed tactile events [3D])
        self.ev_in = nn.Linear(3, 16)
        self.hh = PureHouseholderTransportLayer(in_dim=16, mem_dim=d_hh, n_heads=2, n_refl=2)
        # 3. Object-Centric Matrix2D storing 3D world positions keyed by target ID (d_k x 3)
        self.k_proj = nn.Linear(4, d_k)  # [write_flag, key_oh(3)]
        self.q_proj = nn.Linear(4, d_k)  # [dock_flag, key_oh(3)]
        self.b_proj = nn.Linear(4, 1)
        # 4. Compact motor head: [p_rel_target(3), h_mode(d_hh), dock_flag(1)] -> body velocity v_cmd(3)
        self.motor = nn.Sequential(
            nn.Linear(3 + d_hh + 1, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    def init_state(self, B: int, device=None, dtype=None):
        ekf_st = self.ekf.init_state(B, device=device, dtype=dtype)
        hh_st = self.hh.init_state(B, device if device is not None else torch.device("cpu"))
        S0 = torch.zeros(B, self.d_k, 3, device=device, dtype=dtype)
        return ekf_st, hh_st, S0

    def step(self, imu_t: torch.Tensor, anc_t: torch.Tensor, mask_t: torch.Tensor, ext_t: torch.Tensor, state):
        B = imu_t.shape[0]
        ekf_st, hh_st, S_prev = state

        # 1. Update ego SE(3) pose via Direct-Gauge Neural EKF (158 params)
        (R9, p_ego), ekf_next = self.ekf.step(imu_t, ekf_st, anc_t, mask_t)
        R_ego = R9.view(B, 3, 3)

        # 2. Track hidden contact/slip mode via PureHH
        h_mode, hh_next = self.hh.step(self.ev_in(ext_t[:, 8:11]), hh_st)

        # 3. Object-Centric Matrix2D: lift local target glimpse -> WORLD frame, store, & transform query -> EGO frame!
        p_loc = ext_t[:, 4:7]
        p_world = p_ego + torch.bmm(R_ego, p_loc.unsqueeze(-1)).squeeze(-1)  # [B, 3]
        w_feat = ext_t[:, 0:4]  # [write_flag, key_oh(3)]
        q_feat = torch.cat([ext_t[:, 7:8], ext_t[:, 1:4]], dim=-1)  # [dock_flag, key_oh(3)]
        kt = F.normalize(self.k_proj(w_feat), dim=-1, eps=1e-6)
        qt = F.normalize(self.q_proj(q_feat), dim=-1, eps=1e-6)
        bt = torch.sigmoid(self.b_proj(w_feat)).unsqueeze(-1) * ext_t[:, 0:1].unsqueeze(-1)
        kS = torch.bmm(kt.unsqueeze(1), S_prev)
        S_next = S_prev + bt * torch.bmm(kt.unsqueeze(2), p_world.unsqueeze(1) - kS)
        p_rec_w = torch.bmm(qt.unsqueeze(1), S_next).squeeze(1)  # [B, 3]
        p_rel = torch.bmm(R_ego.transpose(-1, -2), (p_rec_w - p_ego).unsqueeze(-1)).squeeze(-1)  # [B, 3]

        # 4. Closed-loop motor command modulated by contact/slip mode
        v_cmd = self.motor(torch.cat([p_rel, h_mode, ext_t[:, 7:8]], dim=-1))
        return v_cmd, R9, p_ego, (ekf_next, hh_next, S_next)

    def forward(self, imu_s: torch.Tensor, anc_s: torch.Tensor, mask_s: torch.Tensor, ext_s: torch.Tensor):
        B, T, _ = imu_s.shape
        st = self.init_state(B, imu_s.device, imu_s.dtype)
        vs, Rs, ps = [], [], []
        for t in range(T):
            vt, Rt, pt, st = self.step(imu_s[:, t], anc_s[:, t], mask_s[:, t], ext_s[:, t], st)
            vs.append(vt); Rs.append(Rt); ps.append(pt)
        return torch.stack(vs, dim=1), torch.stack(Rs, dim=1), torch.stack(ps, dim=1)


# ======================== 2. Fair Larger Baselines (GRU & 2L Transformer) ========================
class BaselineBrain(nn.Module):
    def __init__(self, kind: str, d: int = 48):
        super().__init__()
        self.kind = kind
        # Exact same 6 + 12 + 1 + 11 = 30D input as UnifiedSaryuBrain!
        self.inp = nn.Linear(30, d)
        if kind == "gru":
            self.core = nn.GRU(d, d, batch_first=True)
        else:
            self.core = CausalTransformerCore(d=d, n_heads=4, n_layers=2)
        self.dec_v = nn.Linear(d, 3)
        self.dec_r = nn.Linear(d, 9)
        self.dec_p = nn.Linear(d, 3)

    def forward(self, imu_s, anc_s, mask_s, ext_s):
        x = self.inp(torch.cat([imu_s, anc_s, mask_s.unsqueeze(-1), ext_s], dim=-1))
        y = self.core(x)[0] if self.kind == "gru" else self.core(x)
        return self.dec_v(y), self.dec_r(y), self.dec_p(y)


# ======================== 3. 100% CLOSED-LOOP 3D PHYSICS ROLLOUT EVAL ========================
@torch.no_grad()
def eval_closed_loop(model, kind: str, B: int, T_wander: int, T_dock: int, cay: torch.Tensor, sensor: CrookedSensor, seed: int):
    """Run 100% CLOSED-LOOP 3D rollouts where the model's OWN predicted actions move the robot in Phase 3!"""
    torch.manual_seed(seed)
    T = 3 + T_wander + T_dock
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)

    targets_w = torch.randn(B, 3, 3) * 1.4
    goal_k = torch.randint(0, 3, (B,))
    goal_w = targets_w[torch.arange(B), goal_k]

    # Online state for UnifiedSaryuBrain / GRU; growing history buffer for Transformer
    st = model.init_state(B) if kind == "saryu" else None
    gru_h = None
    hist_x = []
    v_prev = torch.zeros(B, 3)

    t_inf0 = time.perf_counter()
    for t in range(T):
        u = torch.rand(B)
        ev = torch.zeros(B, dtype=torch.long)
        ev[u > 0.72] = 1
        ev[u > 0.86] = 2
        mode = cay[mode, ev]
        gain = MODE_GAIN[mode].unsqueeze(-1)

        if t < 3 + T_wander:
            w_cmd = torch.randn(B, 3) * 0.25
            v_cmd = torch.randn(B, 3) * 0.25
        else:
            w_cmd = torch.randn(B, 3) * 0.10
            v_cmd = v_prev.clamp(-0.65, 0.65)  # MODEL'S OWN CLOSED-LOOP ACTION!

        v_eff = v_cmd * gain
        R = torch.bmm(R, axis_angle_to_rotmat(w_cmd))
        p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)

        imu_t = sensor.observe(w_cmd, v_eff)
        m_t = ((t > 0) and (t % 8 == 0)) * (torch.rand(B) > 0.20).float()
        R_fix = torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 0.05))
        p_fix = p + torch.randn_like(p) * 0.05
        out = (torch.rand(B, 1) < 0.30).float() * m_t.unsqueeze(-1)
        R_mix = torch.where(out.unsqueeze(-1) > 0.5, torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 1.8)), R_fix).reshape(B, 9)
        p_mix = torch.where(out > 0.5, p + torch.randn_like(p) * 2.0, p_fix)
        anc_t = torch.cat([R_mix, p_mix], dim=-1) * m_t.unsqueeze(-1)

        ext = torch.zeros(B, 11)
        if t < 3:
            p_loc = torch.bmm(R.transpose(-1, -2), (targets_w[:, t] - p).unsqueeze(-1)).squeeze(-1)
            ext[:, 0] = 1.0; ext[:, 1 + t] = 1.0; ext[:, 4:7] = p_loc
        if t >= 3 + T_wander:
            ext[:, 7] = 1.0; ext[torch.arange(B), 1 + goal_k] = 1.0
        ext[:, 8:11] = F.one_hot(ev, 3).float()

        if kind == "saryu":
            v_prev, _, _, st = model.step(imu_t, anc_t, m_t, ext, st)
        elif kind == "gru":
            xt = model.inp(torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), ext], dim=-1)).unsqueeze(1)
            yt, gru_h = model.core(xt, gru_h)
            v_prev = model.dec_v(yt[:, 0])
        else:
            hist_x.append(torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), ext], dim=-1))
            x_seq = model.inp(torch.stack(hist_x, dim=1))
            v_prev = model.dec_v(model.core(x_seq)[:, -1])

    ms_per_step = (time.perf_counter() - t_inf0) * 1000.0 / T
    dist = (p - goal_w).norm(dim=-1)  # final 3D Euclidean distance to occluded target!
    succ = (dist < 0.35).float().mean().item() * 100.0
    return succ, dist.mean().item(), ms_per_step


def run_arm(kind: str, cay: torch.Tensor, sensor: CrookedSensor, seed: int, steps: int = 750):
    torch.manual_seed(seed)
    model = UnifiedSaryuBrain(d_k=6, d_hh=16) if kind == "saryu" else BaselineBrain(kind, d=48)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3 if kind == "saryu" else 4e-3)
    for _ in range(steps):
        imu_s, anc_s, mask_s, ext_s, act_s, Rs, ps = make_expert_episodes(48, 9, 12, cay, sensor)
        vp, Rp, pp = model(imu_s, anc_s, mask_s, ext_s)
        dock_m = ext_s[..., 7:8]  # supervise motor actions during docking phase
        loss_act = ((vp - act_s).pow(2) * dock_m).sum() / dock_m.sum().clamp_min(1.0)
        loss_pose = 0.5 * F.mse_loss(Rp, Rs) + 0.5 * F.mse_loss(pp, ps)
        loss = loss_act + loss_pose
        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    r1 = eval_closed_loop(model, kind, 128, 9, 12, cay, sensor, seed=9000 + seed)    # 1x (T=24)
    r3 = eval_closed_loop(model, kind, 128, 35, 26, cay, sensor, seed=9500 + seed)   # 3x Long-Horizon (T=64)
    return sum(p.numel() for p in model.parameters()), r1, r3


def main():
    t0 = time.time()
    cay = build_s3()
    sensor = CrookedSensor(seed=42)
    seeds = (0, 1, 2)
    print("=== #64 UNIFIED MINIMAL-PARAMETER EMBODIED BRAIN (100% Closed-Loop 3D Occluded Docking, 3 seeds) ===", flush=True)
    print(f"{'Model (trained T=24)':<26s} | {'Params':>6s} | {'1x (T=24) Succ / Dist':>22s} | {'3x (T=64) Succ / Dist':>22s} | {'ms@T64':>7s}", flush=True)
    print("-" * 96, flush=True)
    for k, lbl in (
        ("gru", "GRU (d=48)"),
        ("tf2", "2L Causal Transformer"),
        ("saryu", "Unified Saryu Brain"),
    ):
        rs = [run_arm(k, cay, sensor, s) for s in seeds]
        np_ = rs[0][0]
        s1 = sum(r[1][0] for r in rs) / 3; d1 = sum(r[1][1] for r in rs) / 3
        s3 = sum(r[2][0] for r in rs) / 3; d3 = sum(r[2][1] for r in rs) / 3
        ms = sum(r[2][2] for r in rs) / 3
        print(f"{lbl:<26s} | {np_/1e3:4.1f}k | {s1:6.1f}% / {d1:5.2f}m      | {s3:6.1f}% / {d3:5.2f}m      | {ms:6.2f}", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

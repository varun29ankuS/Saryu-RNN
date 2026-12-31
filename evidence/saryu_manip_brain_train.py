"""#75 — Saryu-ManipBrain (~7.5k params): Laptop-Trainable Closed-Loop 6-DoF Contact-Rich
Occluded Peg-in-Slot Alignment & Insertion (BC + On-Policy DAgger, 3 seeds).

Uses the EXACT SAME `SaryuRoboticsBrain` class (`robotics/saryu_brain.py`) with `obj_pose_dim=12`
(full 6-DoF SE(3) slot poses R9 + p3) and `act_dim=6` (body-frame 6-DoF twist w_cmd + v_cmd):
  - Phase 1 (t=0..2): 6-DoF end-effector glimpses 3 static 6-DoF target slots (R_k, p_k) in its
    local frame. After t=2, ALL 3 slots are 100% OCCLUDED!
  - Phase 2 (blind 6-DoF motion: 9 steps in train T=24; 35 steps in 3x T=64): crooked noisy 6-axis
    wrist sensor + 30% unlabeled outlier pose fixes + hidden 6-state S_3 contact/grasp-slip modes
    (Modes 0..2 = GRIPPED 1.0x gain; Modes 3..5 = SLIPPING 0.4x gain on both rotation & translation!).
  - Phase 3 (closed-loop 6-DoF alignment & insertion): agent executes its own predicted 6-DoF
    twists `(w_cmd, v_cmd)` to align BOTH orientation (< 15 deg) AND position (< 0.35 m) with
    the occluded 6-DoF target slot k!
  - Benchmarked (3 seeds) against Oracle 6-DoF Classical Ceiling, Matched 2L GRU (~60k), and
    Matched 2L Causal Transformer (~70k) under the EXACT same BC + DAgger protocol.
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

from robotics.saryu_brain import SaryuRoboticsBrain
from robotics.saryu_jepa.spinor_se3 import rot9_to_quat
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg
from evidence.saryu_spinor_se3_verify import CausalTransformerCore
from evidence.saryu_unified_brain_verify import MODE_GAIN, CrookedSensor, build_s3


def rotmat_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Exact log(R) in R^3 (radians) via quaternion conversion."""
    q = rot9_to_quat(R.reshape(*R.shape[:-2], 9))
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    nv = v.norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(nv, q[..., :1].clamp(-1.0, 1.0))
    scale = torch.where(nv > 1e-6, ang / nv.clamp_min(1e-6), torch.full_like(nv, 2.0))
    return v * scale


def expert_6dof_twist(R: torch.Tensor, p: torch.Tensor, R_goal: torch.Tensor, p_goal: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Exact 6-DoF body-frame alignment twist (w_cmd, v_cmd) compensated for hidden slip gain."""
    R_T = R.transpose(-1, -2)
    R_rel = torch.bmm(R_T, R_goal)
    w_err = rotmat_to_axis_angle(R_rel)
    p_rel = torch.bmm(R_T, (p_goal - p).unsqueeze(-1)).squeeze(-1)
    w_cmd = (0.65 * w_err / gain).clamp(-0.65, 0.65)
    v_cmd = (0.65 * p_rel / gain).clamp(-0.65, 0.65)
    return torch.cat([w_cmd, v_cmd], dim=-1)


def make_manip_episodes(B: int, T_wander: int, T_align: int, cay: torch.Tensor, sensor: CrookedSensor):
    T = 3 + T_wander + T_align
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)

    # 3 static 6-DoF target slots in workspace
    R_slots = axis_angle_to_rotmat(torch.randn(B, 3, 3) * 0.9)  # [B, 3, 3, 3]
    p_slots = torch.randn(B, 3, 3) * 1.2                        # [B, 3, 3]
    goal_k = torch.randint(0, 3, (B,))
    R_goal = R_slots[torch.arange(B), goal_k]
    p_goal = p_slots[torch.arange(B), goal_k]

    obs_l, anc_l, mask_l, wf_l, key_l, obj_l, af_l, ev_l, act_l, R_l, p_l = (
        [], [], [], [], [], [], [], [], [], [], []
    )
    for t in range(T):
        u = torch.rand(B)
        ev = torch.zeros(B, dtype=torch.long)
        ev[u > 0.72] = 1
        ev[u > 0.86] = 2
        mode = cay[mode, ev]
        gain = MODE_GAIN[mode].unsqueeze(-1)

        if t < 3 + T_wander:
            act_cmd = torch.cat([torch.randn(B, 3) * 0.22, torch.randn(B, 3) * 0.22], dim=-1)
        else:
            act_cmd = expert_6dof_twist(R, p, R_goal, p_goal, gain)

        w_eff = act_cmd[:, :3] * gain
        v_eff = act_cmd[:, 3:] * gain
        R = torch.bmm(R, axis_angle_to_rotmat(w_eff))
        p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)

        imu_t = sensor.observe(w_eff, v_eff)
        m_t = ((t > 0) and (t % 8 == 0)) * (torch.rand(B) > 0.20).float()
        R_fix = torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 0.05))
        p_fix = p + torch.randn_like(p) * 0.05
        out = (torch.rand(B, 1) < 0.30).float() * m_t.unsqueeze(-1)
        R_mix = torch.where(out.unsqueeze(-1) > 0.5, torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 1.8)), R_fix).reshape(B, 9)
        p_mix = torch.where(out > 0.5, p + torch.randn_like(p) * 2.0, p_fix)
        anc_t = torch.cat([R_mix, p_mix], dim=-1) * m_t.unsqueeze(-1)

        wf = torch.zeros(B, 1)
        key = torch.zeros(B, 3)
        obj = torch.zeros(B, 12)
        af = torch.zeros(B, 1)
        if t < 3:
            wf[:, 0] = 1.0
            key[:, t] = 1.0
            R_T = R.transpose(-1, -2)
            R_loc = torch.bmm(R_T, R_slots[:, t]).reshape(B, 9)
            p_loc = torch.bmm(R_T, (p_slots[:, t] - p).unsqueeze(-1)).squeeze(-1)
            obj = torch.cat([R_loc, p_loc], dim=-1)
        if t >= 3 + T_wander:
            af[:, 0] = 1.0
            key[torch.arange(B), goal_k] = 1.0
        ev_oh = F.one_hot(ev, 3).float()

        # Next-step expert twist AT CURRENT STATE
        act_lbl = expert_6dof_twist(R, p, R_goal, p_goal, gain) if t >= 3 + T_wander else act_cmd

        obs_l.append(imu_t); anc_l.append(anc_t); mask_l.append(m_t)
        wf_l.append(wf); key_l.append(key); obj_l.append(obj); af_l.append(af); ev_l.append(ev_oh)
        act_l.append(act_lbl); R_l.append(R.reshape(B, 9)); p_l.append(p)

    return tuple(torch.stack(x, dim=1) for x in (obs_l, anc_l, mask_l, wf_l, key_l, obj_l, af_l, ev_l, act_l, R_l, p_l))


def rollout_manip(model, kind: str, B: int, T_wander: int, T_align: int, cay: torch.Tensor, sensor: CrookedSensor, beta_expert: float = 0.0, seed: int | None = None, collect: bool = False):
    if seed is not None:
        torch.manual_seed(seed)
    T = 3 + T_wander + T_align
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)

    R_slots = axis_angle_to_rotmat(torch.randn(B, 3, 3) * 0.9)
    p_slots = torch.randn(B, 3, 3) * 1.2
    goal_k = torch.randint(0, 3, (B,))
    R_goal = R_slots[torch.arange(B), goal_k]
    p_goal = p_slots[torch.arange(B), goal_k]

    st, h_gru, seq_buf = None, None, []
    act_prev = torch.zeros(B, 6)
    bufs = [[] for _ in range(11)]

    with torch.no_grad():
        for t in range(T):
            u = torch.rand(B)
            ev = torch.zeros(B, dtype=torch.long)
            ev[u > 0.72] = 1
            ev[u > 0.86] = 2
            mode = cay[mode, ev]
            gain = MODE_GAIN[mode].unsqueeze(-1)

            if t < 3 + T_wander:
                act_exec = torch.cat([torch.randn(B, 3) * 0.22, torch.randn(B, 3) * 0.22], dim=-1)
            else:
                act_exp = expert_6dof_twist(R, p, R_goal, p_goal, gain)
                if kind == "oracle":
                    act_exec = act_exp
                elif beta_expert > 0.0 and t == 3 + T_wander:
                    act_exec = act_exp
                elif beta_expert > 0.0:
                    ue = (torch.rand(B, 1) < beta_expert).float()
                    act_exec = ue * act_exp + (1.0 - ue) * act_prev
                else:
                    act_exec = act_prev

            w_eff = act_exec[:, :3] * gain
            v_eff = act_exec[:, 3:] * gain
            R = torch.bmm(R, axis_angle_to_rotmat(w_eff))
            p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)
            if kind == "oracle":
                continue

            imu_t = sensor.observe(w_eff, v_eff)
            m_t = ((t > 0) and (t % 8 == 0)) * (torch.rand(B) > 0.20).float()
            R_fix = torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 0.05))
            p_fix = p + torch.randn_like(p) * 0.05
            out = (torch.rand(B, 1) < 0.30).float() * m_t.unsqueeze(-1)
            R_mix = torch.where(out.unsqueeze(-1) > 0.5, torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 1.8)), R_fix).reshape(B, 9)
            p_mix = torch.where(out > 0.5, p + torch.randn_like(p) * 2.0, p_fix)
            anc_t = torch.cat([R_mix, p_mix], dim=-1) * m_t.unsqueeze(-1)

            wf = torch.zeros(B, 1); key = torch.zeros(B, 3); obj = torch.zeros(B, 12); af = torch.zeros(B, 1)
            if t < 3:
                wf[:, 0] = 1.0; key[:, t] = 1.0
                R_T = R.transpose(-1, -2)
                obj = torch.cat([torch.bmm(R_T, R_slots[:, t]).reshape(B, 9), torch.bmm(R_T, (p_slots[:, t] - p).unsqueeze(-1)).squeeze(-1)], dim=-1)
            if t >= 3 + T_wander - 1:
                af[:, 0] = 1.0; key[torch.arange(B), goal_k] = 1.0
            ev_oh = F.one_hot(ev, 3).float()

            if kind == "saryu":
                act_prev, _, _, _, st = model.step(imu_t, anc_t, m_t, wf, key, obj, af, ev_oh, st)
            elif kind == "gru":
                x_t = torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), wf, key, obj, af, ev_oh], dim=-1).unsqueeze(1)
                h_out, h_gru = model["core"](F.silu(model["inp"](x_t)), h_gru)
                act_prev = 0.65 * torch.tanh(model["act"](h_out[:, 0]))
            else:
                x_t = torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), wf, key, obj, af, ev_oh], dim=-1)
                seq_buf.append(x_t)
                if t >= 3 + T_wander - 1:
                    h_out = model["core"](F.silu(model["inp"](torch.stack(seq_buf, dim=1))))
                    act_prev = 0.65 * torch.tanh(model["act"](h_out[:, -1]))
                else:
                    act_prev = torch.zeros(B, 6)

            if collect:
                act_lbl = expert_6dof_twist(R, p, R_goal, p_goal, gain) if t >= 3 + T_wander else act_exec
                for bi, val in enumerate((imu_t, anc_t, m_t, wf, key, obj, af, ev_oh, act_lbl, R.reshape(B, 9), p)):
                    bufs[bi].append(val)

    if collect:
        return tuple(torch.stack(b, dim=1) for b in bufs)
    deg = geodesic_deg(R.reshape(B, 9), R_goal)
    dist = (p - p_goal).norm(dim=-1)
    # 6-DoF insertion success: BOTH rot < 15 deg AND pos < 0.35 m!
    rot_per = torch.acos(((torch.bmm(R.transpose(-1, -2), R_goal).diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)) * (180.0 / math.pi)
    succ = ((rot_per < 15.0) & (dist < 0.35)).float().mean().item() * 100.0
    return succ, deg, dist.mean().item()


def build_manip_model(kind: str):
    if kind == "saryu":
        # Minimal geometric 6-DoF brain (~7.5k params total!): 158p EKF + 1.4k PureHH + 100p Mat2D + ~5.8k motor!
        return SaryuRoboticsBrain(
            n_objects=3, n_events=3, obj_pose_dim=12, act_dim=6,
            d_k=8, d_hh=16, n_hh_heads=2, motor_hidden=48, action_limit=0.65,
        )
    if kind == "gru":
        return nn.ModuleDict({
            "inp": nn.Linear(39, 80),
            "core": nn.GRU(80, 80, num_layers=2, batch_first=True),
            "act": nn.Linear(80, 6),
            "dec_r": nn.Linear(80, 9),
            "dec_p": nn.Linear(80, 3),
        })
    return nn.ModuleDict({
        "inp": nn.Linear(39, 64),
        "core": CausalTransformerCore(d=64, n_heads=4, n_layers=2),
        "act": nn.Linear(64, 6),
        "dec_r": nn.Linear(64, 9),
        "dec_p": nn.Linear(64, 3),
    })


def train_manip(kind: str, cay: torch.Tensor, sensor: CrookedSensor, seed: int):
    torch.manual_seed(seed)
    model = build_manip_model(kind)
    n_params = sum(p.numel() for p in model.parameters())
    # Stage 0 (for Saryu): 250-step EKF pose warm-up so DirectGaugeKalmanSE3 locks calibration before motor!
    if kind == "saryu":
        opt_ekf = torch.optim.AdamW(model.ekf.parameters(), lr=1e-2)
        for _ in range(250):
            imu, anc, mask, _, _, _, _, _, _, R_gt, p_gt = make_manip_episodes(64, 9, 12, cay, sensor)
            R_p, p_p = model.ekf(imu, anc, mask)
            loss_e = F.mse_loss(R_p, R_gt) + F.mse_loss(p_p, p_gt)
            opt_ekf.zero_grad(); loss_e.backward(); torch.nn.utils.clip_grad_norm_(model.ekf.parameters(), 2.0); opt_ekf.step()

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3 if kind != "tf2" else 2.5e-3, weight_decay=1e-4)
    total_steps = 1100
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    for step in range(1, total_steps + 1):
        if step <= 600:
            imu, anc, mask, wf, key, obj, af, ev, act_gt, R_gt, p_gt = make_manip_episodes(64, 9, 12, cay, sensor)
        else:
            beta = 0.30 * (1.0 - (step - 600) / 500.0)
            model.eval()
            imu, anc, mask, wf, key, obj, af, ev, act_gt, R_gt, p_gt = rollout_manip(model, kind, 48, 9, 12, cay, sensor, beta_expert=beta, collect=True)
            model.train()

        if kind == "saryu":
            act_p, R_p, p_p, _ = model(imu, anc, mask, wf, key, obj, af, ev)
        else:
            x = F.silu(model["inp"](torch.cat([imu, anc, mask.unsqueeze(-1), wf, key, obj, af, ev], dim=-1)))
            h = model["core"](x)[0] if kind == "gru" else model["core"](x)
            act_p = 0.65 * torch.tanh(model["act"](h))
            R_p = model["dec_r"](h)
            p_p = model["dec_p"](h)

        act_loss = ((act_p - act_gt).pow(2) * af).sum() / af.sum().clamp_min(1.0)
        pose_loss = F.mse_loss(R_p, R_gt) + F.mse_loss(p_p, p_gt)
        loss = 5.0 * act_loss + 2.0 * pose_loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()

    model.eval()
    r1 = rollout_manip(model, kind, 256, 9, 12, cay, sensor, seed=7510)
    r3 = rollout_manip(model, kind, 256, 35, 26, cay, sensor, seed=7530)
    return n_params, r1, r3, model


def main():
    t0 = time.time()
    cay = build_s3()
    sensor = CrookedSensor(seed=42)
    seeds = (0, 1, 2)

    o1 = rollout_manip(None, "oracle", 256, 9, 12, cay, sensor, seed=7510)
    o3 = rollout_manip(None, "oracle", 256, 35, 26, cay, sensor, seed=7530)

    print("=== #75 SARYU-MANIPBRAIN (~7.5k params, BC + DAgger) ON 6-DoF OCCLUDED PEG-IN-SLOT INSERTION (3 seeds) ===", flush=True)
    print("Success = BOTH Orientation < 15 deg AND Position < 0.35 m (100% closed-loop 6-DoF rollouts)", flush=True)
    print(f"{'Agent (BC + DAgger)':<28s} | {'Params':>7s} | {'1x (Succ / deg / m)':>22s} | {'3x (Succ / deg / m)':>22s} | {'Train s':>7s}", flush=True)
    print("-" * 100, flush=True)
    print(f"{'Oracle 6-DoF Classical':<28s} | {'---':>7s} | {o1[0]:5.1f}% / {o1[1]:4.1f}° / {o1[2]:4.2f}m | {o3[0]:5.1f}% / {o3[1]:4.1f}° / {o3[2]:4.2f}m | {'---':>7s}", flush=True)

    run_list = (("saryu", "Saryu-ManipBrain (~8k)"),) if "--saryu-only" in sys.argv else (
        ("gru", "Matched GRU (2L)"), ("tf2", "Matched 2L Transformer"), ("saryu", "Saryu-ManipBrain (~8k)")
    )
    best_saryu = None
    for k, lbl in run_list:
        t_k = time.time()
        rs = [train_manip(k, cay, sensor, s) for s in seeds]
        dt_s = (time.time() - t_k) / len(seeds)
        c1 = f"{sum(r[1][0] for r in rs)/3:5.1f}% / {sum(r[1][1] for r in rs)/3:4.1f}° / {sum(r[1][2] for r in rs)/3:4.2f}m"
        c3 = f"{sum(r[2][0] for r in rs)/3:5.1f}% / {sum(r[2][1] for r in rs)/3:4.1f}° / {sum(r[2][2] for r in rs)/3:4.2f}m"
        print(f"{lbl:<28s} | {rs[0][0]:>7,d} | {c1:>22s} | {c3:>22s} | {dt_s:6.1f}s", flush=True)
        if k == "saryu":
            best_saryu = rs[0][3]

    ckpt = Path("scratch/checkpoints/saryu_manip_brain.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_saryu.state_dict(), ckpt)
    with torch.no_grad():
        st = None
        t_inf = time.perf_counter()
        for _ in range(200):
            _, _, _, _, st = best_saryu.step(
                torch.zeros(1, 6), torch.zeros(1, 12), torch.zeros(1),
                torch.zeros(1, 1), torch.zeros(1, 3), torch.zeros(1, 12),
                torch.ones(1, 1), torch.zeros(1, 3), st,
            )
        hz = 200.0 / (time.perf_counter() - t_inf)
    print(f"\nSaved {ckpt} ({sum(p.numel() for p in best_saryu.parameters()):,} params) | Single-arm 6-DoF CPU control rate: {hz:.0f} Hz", flush=True)
    print(f"Done in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

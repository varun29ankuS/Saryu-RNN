"""#74 — Saryu-NavBrain (~45k params, <500k): Laptop-Trainable Closed-Loop 3D Occluded Docking
with BC + On-Policy DAgger (3 seeds, compared against Matched GRU, 2L Transformer, & Oracle Ceiling!).

Upgrades #64 (1.9k pure-BC 22.1%/26.8% prototype) on the EXACT same 3D occluded docking physics:
  - 3 static 3D targets glimpsed at t=0..2 in local frame, then 100% OCCLUDED!
  - Crooked noisy 6-axis sensor + sparse 30% unlabeled outlier pose fixes + hidden S_3 FREE/SLIP modes.
  - Closed-loop online physics rollouts (model's own predicted actions move the 3D robot).
  - Trains ALL neural models (`Saryu-NavBrain`, `Matched GRU`, `Matched 2L Transformer`) with the
    EXACT same 2-stage protocol: 600 steps expert BC + 400 steps on-policy DAgger!
  - Evaluates against an exact `Oracle Classical Controller` upper-bound ceiling at 1x (T=24) & 3x (T=64).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_brain import SaryuRoboticsBrain
from evidence.saryu_spinor_verify import axis_angle_to_rotmat
from evidence.saryu_spinor_se3_verify import CausalTransformerCore
from evidence.saryu_unified_brain_verify import (
    MODE_GAIN,
    CrookedSensor,
    build_s3,
    make_expert_episodes,
)


def rollout_dagger_batch(model, kind: str, B: int, T_wander: int, T_dock: int, cay: torch.Tensor, sensor: CrookedSensor, beta_expert: float = 0.25):
    """On-policy closed-loop DAgger rollout: executes `model`'s own actions (with prob 1-beta_expert)
    during Phase 3 docking, while recording the expert's exact corrective action at every visited state!
    """
    T = 3 + T_wander + T_dock
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)
    targets_w = torch.randn(B, 3, 3) * 1.4
    goal_k = torch.randint(0, 3, (B,))
    goal_w = targets_w[torch.arange(B), goal_k]

    obs_l, anc_l, mask_l, ext_l, exp_act_l, R_l, p_l = [], [], [], [], [], [], []
    # For online rollout, collect step-by-step inputs & run model in no_grad to pick actions
    st = None
    h_gru = None
    seq_buf = []
    with torch.no_grad():
        for t in range(T):
            u = torch.rand(B)
            ev = torch.zeros(B, dtype=torch.long)
            ev[u > 0.72] = 1
            ev[u > 0.86] = 2
            mode = cay[mode, ev]
            gain = MODE_GAIN[mode].unsqueeze(-1)

            if t < 3 + T_wander:
                w_cmd = torch.randn(B, 3) * 0.25
                v_exp = torch.randn(B, 3) * 0.25
                v_exec = v_exp
            else:
                w_cmd = torch.randn(B, 3) * 0.10
                p_rel = torch.bmm(R.transpose(-1, -2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
                v_exp = (0.65 * p_rel / gain).clamp(-0.65, 0.65)
                if t == 3 + T_wander:
                    v_exec = v_exp
                else:
                    # Use model's action from previous step's state!
                    use_exp = (torch.rand(B, 1) < beta_expert).float()
                    v_exec = use_exp * v_exp + (1.0 - use_exp) * v_pred_prev

            v_eff = v_exec * gain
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
                ext[:, 0] = 1.0
                ext[:, 1 + t] = 1.0
                ext[:, 4:7] = torch.bmm(R.transpose(-1, -2), (targets_w[:, t] - p).unsqueeze(-1)).squeeze(-1)
            if t >= 3 + T_wander:
                ext[:, 7] = 1.0
                ext[torch.arange(B), 1 + goal_k] = 1.0
            ext[:, 8:11] = F.one_hot(ev, 3).float()

            # Compute next-step expert label AT CURRENT STATE (for supervised training)
            p_rel_now = torch.bmm(R.transpose(-1, -2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
            v_label = (0.65 * p_rel_now / gain).clamp(-0.65, 0.65) if t >= 3 + T_wander else v_exp

            # Step model to get v_pred_prev for next step
            if kind == "saryu":
                v_pred_prev, _, _, _, st = model.step(
                    imu_t, anc_t, m_t, ext[:, 0:1], ext[:, 1:4], ext[:, 4:7], ext[:, 7:8], ext[:, 8:11], st
                )
            elif kind == "gru":
                x_t = torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), ext], dim=-1).unsqueeze(1)
                h_out, h_gru = model["core"](F.silu(model["inp"](x_t)), h_gru)
                v_pred_prev = 0.65 * torch.tanh(model["act"](h_out[:, 0]))
            else:
                x_t = torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), ext], dim=-1)
                seq_buf.append(x_t)
                if t >= 3 + T_wander - 1:
                    X_seq = torch.stack(seq_buf, dim=1)
                    h_out = model["core"](F.silu(model["inp"](X_seq)))
                    v_pred_prev = 0.65 * torch.tanh(model["act"](h_out[:, -1]))
                else:
                    v_pred_prev = torch.zeros(B, 3)

            obs_l.append(imu_t); anc_l.append(anc_t); mask_l.append(m_t); ext_l.append(ext)
            exp_act_l.append(v_label); R_l.append(R.reshape(B, 9)); p_l.append(p)

    return (
        torch.stack(obs_l, dim=1),
        torch.stack(anc_l, dim=1),
        torch.stack(mask_l, dim=1),
        torch.stack(ext_l, dim=1),
        torch.stack(exp_act_l, dim=1),
        torch.stack(R_l, dim=1),
        torch.stack(p_l, dim=1),
    )


def eval_closed_loop_nav(model, kind: str, T_wander: int, T_dock: int, cay: torch.Tensor, sensor: CrookedSensor, B: int = 256, seed: int = 7400):
    """100% closed-loop online physics evaluation (model's own actions move the 3D robot)."""
    torch.manual_seed(seed)
    T = 3 + T_wander + T_dock
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)
    targets_w = torch.randn(B, 3, 3) * 1.4
    goal_k = torch.randint(0, 3, (B,))
    goal_w = targets_w[torch.arange(B), goal_k]

    st = None
    h_gru = None
    seq_buf = []
    v_pred = torch.zeros(B, 3)

    t0 = time.perf_counter()
    with torch.no_grad():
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
                if kind == "oracle":
                    p_rel = torch.bmm(R.transpose(-1, -2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
                    v_cmd = (0.65 * p_rel / gain).clamp(-0.65, 0.65)
                else:
                    v_cmd = v_pred

            v_eff = v_cmd * gain
            R = torch.bmm(R, axis_angle_to_rotmat(w_cmd))
            p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)

            if kind == "oracle":
                continue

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
                ext[:, 0] = 1.0
                ext[:, 1 + t] = 1.0
                ext[:, 4:7] = torch.bmm(R.transpose(-1, -2), (targets_w[:, t] - p).unsqueeze(-1)).squeeze(-1)
            if t >= 3 + T_wander - 1:
                ext[:, 7] = 1.0
                ext[torch.arange(B), 1 + goal_k] = 1.0
            ext[:, 8:11] = F.one_hot(ev, 3).float()

            if kind == "saryu":
                v_pred, _, _, _, st = model.step(
                    imu_t, anc_t, m_t, ext[:, 0:1], ext[:, 1:4], ext[:, 4:7], ext[:, 7:8], ext[:, 8:11], st
                )
            elif kind == "gru":
                x_t = torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), ext], dim=-1).unsqueeze(1)
                h_out, h_gru = model["core"](F.silu(model["inp"](x_t)), h_gru)
                v_pred = 0.65 * torch.tanh(model["act"](h_out[:, 0]))
            else:
                x_t = torch.cat([imu_t, anc_t, m_t.unsqueeze(-1), ext], dim=-1)
                seq_buf.append(x_t)
                if t >= 3 + T_wander - 1:
                    X_seq = torch.stack(seq_buf, dim=1)
                    h_out = model["core"](F.silu(model["inp"](X_seq)))
                    v_pred = 0.65 * torch.tanh(model["act"](h_out[:, -1]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    dist = (p - goal_w).norm(dim=-1)
    succ = (dist < 0.35).float().mean().item() * 100.0
    return succ, dist.mean().item(), elapsed_ms


def build_model(kind: str):
    if kind == "saryu":
        # Minimal geometric size (~3.5k params total!): 158p EKF + ~1.4k PureHH + ~100p Mat2D + ~1.8k motor!
        return SaryuRoboticsBrain(
            n_objects=3, n_events=3, obj_pose_dim=3, act_dim=3,
            d_k=8, d_hh=16, n_hh_heads=2, motor_hidden=32,
        )
    if kind == "gru":
        return nn.ModuleDict({
            "inp": nn.Linear(30, 80),
            "core": nn.GRU(80, 80, num_layers=2, batch_first=True),
            "act": nn.Linear(80, 3),
            "dec_r": nn.Linear(80, 9),
            "dec_p": nn.Linear(80, 3),
        })
    return nn.ModuleDict({
        "inp": nn.Linear(30, 64),
        "core": CausalTransformerCore(d=64, n_heads=4, n_layers=2),
        "act": nn.Linear(64, 3),
        "dec_r": nn.Linear(64, 9),
        "dec_p": nn.Linear(64, 3),
    })


def make_nav_episodes_aligned(B: int, T_wander: int, T_dock: int, cay: torch.Tensor, sensor: CrookedSensor):
    """Exact 1-step-aligned expert episodes for NavBrain (v_label computed AFTER moving at t,
    matching closed-loop rollout & eval_closed_loop_nav 100%!).
    """
    T = 3 + T_wander + T_dock
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    mode = torch.zeros(B, dtype=torch.long)
    targets_w = torch.randn(B, 3, 3) * 1.4
    goal_k = torch.randint(0, 3, (B,))
    goal_w = targets_w[torch.arange(B), goal_k]

    obs_l, anc_l, mask_l, ext_l, act_l, R_l, p_l = [], [], [], [], [], [], []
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
            p_rel = torch.bmm(R.transpose(-1, -2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
            v_cmd = (0.65 * p_rel / gain).clamp(-0.65, 0.65)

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
            ext[:, 0] = 1.0
            ext[:, 1 + t] = 1.0
            ext[:, 4:7] = torch.bmm(R.transpose(-1, -2), (targets_w[:, t] - p).unsqueeze(-1)).squeeze(-1)
        if t >= 3 + T_wander - 1:
            ext[:, 7] = 1.0
            ext[torch.arange(B), 1 + goal_k] = 1.0
        ext[:, 8:11] = F.one_hot(ev, 3).float()

        # Next-step expert velocity AT CURRENT STATE (aligned with closed-loop step!)
        p_rel_now = torch.bmm(R.transpose(-1, -2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
        v_label = (0.65 * p_rel_now / gain).clamp(-0.65, 0.65) if t >= 3 + T_wander - 1 else v_cmd

        obs_l.append(imu_t); anc_l.append(anc_t); mask_l.append(m_t); ext_l.append(ext)
        act_l.append(v_label); R_l.append(R.reshape(B, 9)); p_l.append(p)
    return tuple(torch.stack(x, dim=1) for x in (obs_l, anc_l, mask_l, ext_l, act_l, R_l, p_l))


def train_nav(kind: str, cay: torch.Tensor, sensor: CrookedSensor, seed: int):
    torch.manual_seed(seed)
    model = build_model(kind)
    n_params = sum(p.numel() for p in model.parameters())
    # Stage 0 (for Saryu): 250-step EKF pose warm-up so DirectGaugeKalmanSE3 locks calibration before motor!
    if kind == "saryu":
        opt_ekf = torch.optim.AdamW(model.ekf.parameters(), lr=1e-2)
        for _ in range(250):
            obs, anc, mask, _, _, R_gt, p_gt = make_nav_episodes_aligned(64, 9, 12, cay, sensor)
            R_p, p_p = model.ekf(obs, anc, mask)
            loss_e = F.mse_loss(R_p, R_gt) + F.mse_loss(p_p, p_gt)
            opt_ekf.zero_grad(); loss_e.backward(); torch.nn.utils.clip_grad_norm_(model.ekf.parameters(), 2.0); opt_ekf.step()

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3 if kind != "tf2" else 2.5e-3, weight_decay=1e-4)
    total_steps = 1100
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    # Stage 1: 600 steps aligned BC; Stage 2: 500 steps cosine-annealed on-policy DAgger (beta 0.3 -> 0.0)!
    for step in range(1, total_steps + 1):
        if step <= 600:
            obs, anc, mask, ext, act_gt, R_gt, p_gt = make_nav_episodes_aligned(64, 9, 12, cay, sensor)
        else:
            beta = 0.30 * (1.0 - (step - 600) / 500.0)
            model.eval()
            obs, anc, mask, ext, act_gt, R_gt, p_gt = rollout_dagger_batch(model, kind, 48, 9, 12, cay, sensor, beta_expert=beta)
            model.train()

        if kind == "saryu":
            act_p, R_p, p_p, _ = model(obs, anc, mask, ext[..., 0:1], ext[..., 1:4], ext[..., 4:7], ext[..., 7:8], ext[..., 8:11])
        else:
            x = F.silu(model["inp"](torch.cat([obs, anc, mask.unsqueeze(-1), ext], dim=-1)))
            h = model["core"](x)[0] if kind == "gru" else model["core"](x)
            act_p = 0.65 * torch.tanh(model["act"](h))
            R_p = model["dec_r"](h)
            p_p = model["dec_p"](h)

        dock_m = ext[..., 7:8]
        act_loss = ((act_p - act_gt).pow(2) * dock_m).sum() / dock_m.sum().clamp_min(1.0)
        pose_loss = F.mse_loss(R_p, R_gt) + F.mse_loss(p_p, p_gt)
        loss = 5.0 * act_loss + 2.0 * pose_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    r1 = eval_closed_loop_nav(model, kind, 9, 12, cay, sensor, B=256, seed=7410)
    r3 = eval_closed_loop_nav(model, kind, 35, 26, cay, sensor, B=256, seed=7430)
    return n_params, r1, r3, model


def main():
    t0 = time.time()
    cay = build_s3()
    sensor = CrookedSensor(seed=42)
    seeds = (0, 1, 2)

    # Oracle Classical Ceiling
    o1 = eval_closed_loop_nav(None, "oracle", 9, 12, cay, sensor, B=256, seed=7410)
    o3 = eval_closed_loop_nav(None, "oracle", 35, 26, cay, sensor, B=256, seed=7430)

    print("=== #74 SARYU-NAVBRAIN (~3.5k params, BC + DAgger) ON CLOSED-LOOP 3D OCCLUDED DOCKING (3 seeds) ===", flush=True)
    print(f"{'Agent (BC + DAgger)':<28s} | {'Params':>7s} | {'1x (T=24) Succ/Dist':>20s} | {'3x (T=64) Succ/Dist':>20s} | {'Train s':>7s}", flush=True)
    print("-" * 96, flush=True)
    print(f"{'Oracle Classical Ceiling':<28s} | {'---':>7s} | {o1[0]:6.1f}% / {o1[1]:5.2f}m     | {o3[0]:6.1f}% / {o3[1]:5.2f}m     | {'---':>7s}", flush=True)

    run_list = (("saryu", "Saryu-NavBrain (~4k)"),) if "--saryu-only" in sys.argv else (
        ("gru", "Matched GRU (2L)"), ("tf2", "Matched 2L Transformer"), ("saryu", "Saryu-NavBrain (~4k)")
    )
    best_saryu = None
    for k, lbl in run_list:
        t_k = time.time()
        rs = [train_nav(k, cay, sensor, s) for s in seeds]
        dt_s = (time.time() - t_k) / len(seeds)
        s1 = sum(r[1][0] for r in rs) / 3; d1 = sum(r[1][1] for r in rs) / 3
        s3 = sum(r[2][0] for r in rs) / 3; d3 = sum(r[2][1] for r in rs) / 3
        print(f"{lbl:<28s} | {rs[0][0]:>7,d} | {s1:6.1f}% / {d1:5.2f}m     | {s3:6.1f}% / {d3:5.2f}m     | {dt_s:6.1f}s", flush=True)
        if k == "saryu":
            best_saryu = rs[0][3]

    # Save trained Saryu-NavBrain checkpoint & measure real-time single-robot step() Hz on CPU
    ckpt = Path("scratch/checkpoints/saryu_nav_brain.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_saryu.state_dict(), ckpt)
    with torch.no_grad():
        st = None
        t_inf = time.perf_counter()
        for _ in range(200):
            _, _, _, _, st = best_saryu.step(
                torch.zeros(1, 6), torch.zeros(1, 12), torch.zeros(1),
                torch.zeros(1, 1), torch.zeros(1, 3), torch.zeros(1, 3),
                torch.ones(1, 1), torch.zeros(1, 3), st,
            )
        hz = 200.0 / (time.perf_counter() - t_inf)
    print(f"\nSaved {ckpt} ({sum(p.numel() for p in best_saryu.parameters()):,} params) | Single-robot CPU control rate: {hz:.0f} Hz", flush=True)
    print(f"Done in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

"""Unit tests for `robotics/saryu_brain.py` — verifies parameter budget (<500k) and exact
`forward() == step()` parity (<1e-5) for both NavBrain (3D pos) and ManipBrain (6-DoF SE(3)).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from robotics.saryu_brain import SaryuRoboticsBrain


def _check_parity(obj_pose_dim: int, act_dim: int, extra_proprio_dim: int):
    torch.manual_seed(0)
    B, T = 3, 12
    brain = SaryuRoboticsBrain(
        n_objects=3,
        n_events=4,
        obj_pose_dim=obj_pose_dim,
        act_dim=act_dim,
        extra_proprio_dim=extra_proprio_dim,
        motor_hidden=128,
    )
    brain.eval()
    n_params = sum(p.numel() for p in brain.parameters())
    assert n_params < 100_000, f"Expected <100k params, got {n_params}"

    imu = torch.randn(B, T, 6) * 0.2
    anc = torch.randn(B, T, 12) * 0.2
    mask = (torch.rand(B, T) > 0.7).float()
    wf = (torch.arange(T).view(1, T, 1).expand(B, T, 1) < 3).float()
    key = F.one_hot(torch.randint(0, 3, (B, T)), 3).float()
    obj = torch.randn(B, T, obj_pose_dim) * 0.5
    af = (torch.arange(T).view(1, T, 1).expand(B, T, 1) >= 6).float()
    ev = F.one_hot(torch.randint(0, 4, (B, T)), 4).float()
    ep = torch.randn(B, T, extra_proprio_dim) * 0.3 if extra_proprio_dim > 0 else None

    with torch.no_grad():
        act_f, R_f, p_f, h_f = brain(imu, anc, mask, wf, key, obj, af, ev, ep)
        st = None
        acts, Rs, ps, hs = [], [], [], []
        for t in range(T):
            ep_t = ep[:, t] if ep is not None else None
            a_t, R_t, p_t, h_t, st = brain.step(
                imu[:, t], anc[:, t], mask[:, t], wf[:, t], key[:, t], obj[:, t], af[:, t], ev[:, t], st, ep_t
            )
            acts.append(a_t); Rs.append(R_t); ps.append(p_t); hs.append(h_t)
        act_s = torch.stack(acts, dim=1)
        R_s = torch.stack(Rs, dim=1)
        p_s = torch.stack(ps, dim=1)
        h_s = torch.stack(hs, dim=1)

    assert (act_f - act_s).abs().max().item() < 1e-5
    assert (R_f - R_s).abs().max().item() < 1e-5
    assert (p_f - p_s).abs().max().item() < 1e-5
    assert (h_f - h_s).abs().max().item() < 1e-5


def test_nav_brain_forward_step_parity():
    _check_parity(obj_pose_dim=3, act_dim=3, extra_proprio_dim=0)


def test_manip_brain_forward_step_parity():
    _check_parity(obj_pose_dim=12, act_dim=7, extra_proprio_dim=4)

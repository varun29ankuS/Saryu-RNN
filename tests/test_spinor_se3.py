"""Unit tests for robotics.saryu_jepa.spinor_se3:
  - Exact O(log T) parallel scan == sequential recurrence (<1e-5)
  - Exact forward() == step() parity for LieSpin3Layer, DualQuatSE3Layer, ClosedLoopDualQuatSE3Layer
  - Exact unit-norm preservation ||q_r|| == 1 over T=256 steps
  - Exact double-cover gauge invariance: readout(q) == readout(-q) to <1e-6
  - Clean gradient flow through O(log T) parallel scans
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from robotics.saryu_jepa.spinor_se3 import (
    ClosedLoopDualQuatSE3Layer,
    ContactGatedSE3Layer,
    DirectGaugeDualQuatSE3,
    DirectGaugeKalmanSE3,
    DualQuatSE3Layer,
    KalmanDualQuatSE3Layer,
    LieSpin3Layer,
    ObjectCentricSE3Matrix2D,
    SaryuHybridO3SE3Layer,
    dual_quat_to_pose,
    quat_to_even_rot9,
)


def test_lie_spin3_forward_step_parity_and_double_cover():
    torch.manual_seed(0)
    layer = LieSpin3Layer(in_dim=16, n_heads=4, even_readout=True).eval()
    x = torch.randn(3, 64, 16)
    with torch.no_grad():
        y_par = layer(x)
        q = layer.init_state(3)
        ys = []
        for t in range(64):
            yt, q = layer.step(x[:, t], q)
            ys.append(yt)
        y_step = torch.stack(ys, dim=1)
        assert (y_par - y_step).abs().max().item() < 1e-5
        # Unit-norm preservation
        assert (q.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
        # Exact double-cover gauge invariance: R(q) == R(-q)
        assert (quat_to_even_rot9(q) - quat_to_even_rot9(-q)).abs().max().item() < 1e-6


def test_dual_quat_se3_forward_step_parity_and_double_cover():
    torch.manual_seed(1)
    layer = DualQuatSE3Layer(in_dim=16, n_heads=4).eval()
    x = torch.randn(2, 128, 16)
    with torch.no_grad():
        y_par = layer(x)
        st = layer.init_state(2)
        ys = []
        for t in range(128):
            yt, st = layer.step(x[:, t], st)
            ys.append(yt)
        y_step = torch.stack(ys, dim=1)
        assert (y_par - y_step).abs().max().item() < 1e-5
        qr, qd = st
        assert (qr.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
        # Exact double-cover invariance on BOTH rotation and translation!
        R1, p1 = dual_quat_to_pose(qr, qd)
        R2, p2 = dual_quat_to_pose(-qr, -qd)
        assert (R1 - R2).abs().max().item() < 1e-6
        assert (p1 - p2).abs().max().item() < 1e-6


def test_closed_loop_se3_forward_step_parity_and_grads():
    torch.manual_seed(2)
    layer = ClosedLoopDualQuatSE3Layer(in_dim=16, n_heads=2)
    x = torch.randn(2, 32, 16)
    anchor = torch.randn(2, 32, 16)
    mask = torch.zeros(2, 32)
    mask[:, ::8] = 1.0

    y_fwd = layer(x, anchor, mask)
    st = layer.init_state(2)
    ys = []
    for t in range(32):
        yt, st = layer.step(x[:, t], st, anchor[:, t], mask[:, t])
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)
    assert (y_fwd - y_step).abs().max().item() < 1e-5

    loss = y_fwd.pow(2).mean()
    loss.backward()
    assert layer.gain_r.grad is not None and layer.gain_r.grad.abs().sum().item() > 0
    assert layer.se3.w_proj.weight.grad is not None and layer.se3.w_proj.weight.grad.abs().sum().item() > 0


def test_hybrid_o3_se3_grad_flow():
    torch.manual_seed(3)
    layer = SaryuHybridO3SE3Layer(in_dim=16, d_hh=8, n_se3_heads=2)
    x = torch.randn(2, 16, 16)
    y = layer(x)
    assert y.shape == (2, 16, 16)
    y.pow(2).mean().backward()
    assert layer.se3.v_proj.weight.grad.abs().sum().item() > 0
    assert layer.hh.out_proj.weight.grad.abs().sum().item() > 0


def test_kalman_se3_forward_step_parity_and_grads():
    torch.manual_seed(4)
    layer = KalmanDualQuatSE3Layer(in_dim=16, n_heads=2)
    x = torch.randn(2, 24, 16)
    anchor = torch.randn(2, 24, 16)
    mask = torch.zeros(2, 24)
    mask[:, 7::8] = 1.0

    y_fwd = layer(x, anchor, mask)
    st = layer.init_state(2)
    ys = []
    for t in range(24):
        yt, st = layer.step(x[:, t], st, anchor[:, t], mask[:, t])
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)
    assert (y_fwd - y_step).abs().max().item() < 1e-5

    y_fwd.pow(2).mean().backward()
    assert layer.log_q_r.grad is not None and layer.log_q_r.grad.abs().sum().item() > 0
    assert layer.r_net[0].weight.grad is not None and layer.r_net[0].weight.grad.abs().sum().item() > 0


def test_object_centric_se3_matrix2d_forward_step_parity_and_grads():
    torch.manual_seed(5)
    layer = ObjectCentricSE3Matrix2D(in_dim=16, d_k=8)
    x = torch.randn(2, 32, 16)

    y_fwd = layer(x)
    st = layer.init_state(2)
    ys = []
    for t in range(32):
        yt, st = layer.step(x[:, t], st)
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)
    assert (y_fwd - y_step).abs().max().item() < 1e-5

    y_fwd.pow(2).mean().backward()
    assert layer.se3.w_proj.weight.grad.abs().sum().item() > 0
    assert layer.k_proj.weight.grad.abs().sum().item() > 0


def test_contact_gated_se3_forward_step_parity_and_grads():
    torch.manual_seed(6)
    layer = ContactGatedSE3Layer(in_dim=16, d_hh=8, n_se3_heads=2)
    x = torch.randn(2, 32, 16)

    y_fwd = layer(x)
    st = layer.init_state(2)
    ys = []
    for t in range(32):
        yt, st = layer.step(x[:, t], st)
        ys.append(yt)
    y_step = torch.stack(ys, dim=1)
    assert (y_fwd - y_step).abs().max().item() < 1e-5

    y_fwd.pow(2).mean().backward()
    assert layer.hh.out_proj.weight.grad.abs().sum().item() > 0
    assert layer.gate_net[0].weight.grad.abs().sum().item() > 0
    assert layer.se3.w_proj.weight.grad.abs().sum().item() > 0


def test_direct_gauge_se3_and_kalman_parity():
    torch.manual_seed(7)
    m = DirectGaugeDualQuatSE3(in_dim=6).eval()
    x = torch.randn(2, 64, 6) * 0.1
    with torch.no_grad():
        R_par, p_par = m(x)
        st = m.init_state(2)
        Rs, ps = [], []
        for t in range(64):
            (rt, pt), st = m.step(x[:, t], st)
            Rs.append(rt); ps.append(pt)
        assert (R_par - torch.stack(Rs, dim=1)).abs().max().item() < 1e-5
        assert (p_par - torch.stack(ps, dim=1)).abs().max().item() < 1e-5

    mk = DirectGaugeKalmanSE3(in_dim=6)
    anc = torch.zeros(2, 16, 12)
    anc[..., 0] = 1.0; anc[..., 4] = 1.0; anc[..., 8] = 1.0
    mask = torch.zeros(2, 16); mask[:, 7::8] = 1.0
    R_k, p_k = mk(x[:, :16], anc, mask)
    (R_k.pow(2).mean() + p_k.pow(2).mean()).backward()
    assert mk.w_cal.weight.grad.abs().sum().item() > 0
    assert mk.r_net[0].weight.grad.abs().sum().item() > 0


def test_lie_exp_rotor_half_angle_matches_rodrigues():
    """Verify exact half-angle convention: lie_exp_rotor(0.5 * w) == axis_angle_to_rotmat(w) to <1e-6."""
    from evidence.saryu_spinor_verify import axis_angle_to_rotmat
    from robotics.saryu_jepa.spinor_se3 import lie_exp_rotor

    torch.manual_seed(8)
    w = torch.randn(32, 3) * 0.8
    R_rodrigues = axis_angle_to_rotmat(w)
    R_quat = quat_to_even_rot9(lie_exp_rotor(0.5 * w)).view(-1, 3, 3)
    assert (R_rodrigues - R_quat).abs().max().item() < 1e-6

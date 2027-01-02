import torch
import pytest

from robotics.saryu_jepa.metric_memory import (
    PriorDampedMetricMatrix2D,
    RightFrameGaugeConnection,
)


def test_metric_matrix2d_forward_equals_step():
    torch.manual_seed(0)
    layer = PriorDampedMetricMatrix2D(d_k=8, d_v=6, init_lam=0.90, init_eps=0.2)
    B, T = 4, 32
    k = torch.randn(B, T, 8) * 0.5
    v = torch.randn(B, T, 6)
    q = torch.randn(B, T, 8) * 0.5

    r_fwd, u_fwd, (S_f, P_f) = layer(k, v, q)

    state = layer.init_state(B)
    rs, us = [], []
    for t in range(T):
        rt, ut, state = layer.step(k[:, t], v[:, t], q[:, t], state)
        rs.append(rt)
        us.append(ut)
    r_seq = torch.stack(rs, dim=1)
    u_seq = torch.stack(us, dim=1)

    assert (r_fwd - r_seq).abs().max().item() < 1e-6
    assert (u_fwd - u_seq).abs().max().item() < 1e-6
    assert (S_f - state[0]).abs().max().item() < 1e-6
    assert (P_f - state[1]).abs().max().item() < 1e-6


def test_metric_matrix2d_spd_and_bounded_on_rank_deficient_long_horizon():
    torch.manual_seed(1)
    layer = PriorDampedMetricMatrix2D(d_k=8, d_v=4, init_lam=0.90, init_eps=0.2)
    B, T = 2, 2048
    k = torch.randn(B, T, 8) * 0.5
    k[:, :, -2:] = 0.0  # adversarial 2-dim null space
    v = torch.randn(B, T, 4)

    state = layer.init_state(B)
    p_bound = float((1.0 / layer.eps).item()) + 1e-4
    for t in range(T):
        _, unc, state = layer.step(k[:, t], v[:, t], k[:, t], state)
        assert torch.isfinite(state[1]).all()
        assert (unc >= 0).all()

    evs = torch.linalg.eigvalsh(state[1])
    assert float(evs.min().item()) > 0.0
    assert float(evs.max().item()) <= p_bound

    # Active probe direction must be unit-norm
    u_dir = layer.active_probe_direction(state[1])
    assert torch.allclose(u_dir.norm(dim=-1), torch.ones(B), atol=1e-5)


def test_right_frame_gauge_parallel_scan_equals_step():
    torch.manual_seed(2)
    layer = RightFrameGaugeConnection(d_in=2, d_fiber=3, d_out=3)
    B, T = 4, 64
    x = torch.randn(B, T, 2) * 0.4

    y_par, G_par = layer(x)

    G = layer.init_state(B)
    ys = []
    for t in range(T):
        yt, G = layer.step(x[:, t], G)
        ys.append(yt)
    y_seq = torch.stack(ys, dim=1)

    assert (y_par - y_seq).abs().max().item() < 1e-5
    assert (G_par - G).abs().max().item() < 1e-5
    # Verify orthogonality G^T G = I
    I = torch.eye(3).expand(B, 3, 3)
    assert torch.allclose(torch.bmm(G_par.transpose(-1, -2), G_par), I, atol=1e-5)


def test_redheffer_parallel_scan_equals_sequential_and_gradients():
    torch.manual_seed(3)
    layer = PriorDampedMetricMatrix2D(d_k=8, d_v=6, init_lam=0.92, init_eps=0.2)
    B, T = 4, 128
    k0 = torch.randn(B, T, 8) * 0.6
    v0 = torch.randn(B, T, 6)
    q0 = torch.randn(B, T, 8) * 0.6

    k1, v1, q1 = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
    r_seq, u_seq, (S_seq, P_seq) = layer(k1, v1, q1)
    (r_seq ** 2).mean().backward()
    g_seq = (k1.grad.clone(), v1.grad.clone(), q1.grad.clone(), layer.lam_logit.grad.clone(), layer.eps_raw.grad.clone())
    layer.zero_grad()

    k2, v2, q2 = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
    r_par, u_par, (S_par, P_par) = layer.forward_parallel_redheffer(k2, v2, q2)
    (r_par ** 2).mean().backward()
    g_par = (k2.grad.clone(), v2.grad.clone(), q2.grad.clone(), layer.lam_logit.grad.clone(), layer.eps_raw.grad.clone())

    assert (r_par - r_seq).abs().max().item() < 1e-5
    assert torch.allclose(u_par, u_seq, rtol=1e-5, atol=1e-5)
    assert (S_par - S_seq).abs().max().item() < 1e-5
    assert (P_par - P_seq).abs().max().item() < 1e-5
    for gs, gp in zip(g_seq, g_par):
        assert (gs - gp).abs().max().item() < 1e-5


def test_redheffer_parallel_scan_rank1_long_horizon_fp32():
    torch.manual_seed(4)
    layer = PriorDampedMetricMatrix2D(d_k=8, d_v=4, init_lam=0.92, init_eps=0.2)
    B, T = 2, 512
    u0 = torch.zeros(1, 1, 8); u0[0, 0, 0] = 1.0
    k = torch.randn(B, T, 1) * u0
    v = torch.randn(B, T, 4)
    q = torch.randn(B, T, 8)
    r_seq, _, (S_seq, P_seq) = layer(k, v, q)
    r_par, _, (S_par, P_par) = layer.forward_parallel_redheffer(k, v, q)
    assert (r_par - r_seq).abs().max().item() < 1e-5
    assert (S_par - S_seq).abs().max().item() < 1e-5
    assert (P_par - P_seq).abs().max().item() < 1e-5


def test_redheffer_near_zero_keys_parity():
    torch.manual_seed(5)
    layer = PriorDampedMetricMatrix2D(d_k=8, d_v=4, init_lam=0.92, init_eps=0.2)
    B, T = 3, 64
    k = torch.randn(B, T, 8) * 1e-4  # tiny nonzero keys (k^T P k ~ 1e-7)
    v = torch.randn(B, T, 4)
    q = torch.randn(B, T, 8)
    r_seq, _, (S_seq, P_seq) = layer(k, v, q)
    r_par, _, (S_par, P_par) = layer.forward_parallel_redheffer(k, v, q)
    assert (r_par - r_seq).abs().max().item() < 1e-5
    assert (S_par - S_seq).abs().max().item() < 1e-5
    assert (P_par - P_seq).abs().max().item() < 1e-5


@pytest.mark.parametrize("T", [17, 63, 257])
def test_redheffer_anisotropic_and_irregular_lengths(T):
    torch.manual_seed(10 + T)
    layer = PriorDampedMetricMatrix2D(d_k=8, d_v=4, init_lam=0.92, init_eps=0.2)
    B = 2
    scales = torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05]).view(1, 1, 8)
    k = torch.randn(B, T, 8) * scales  # 200x anisotropic key spectrum
    v = torch.randn(B, T, 4)
    q = torch.randn(B, T, 8)
    r_seq, _, (S_seq, P_seq) = layer(k, v, q)
    r_par, _, (S_par, P_par) = layer.forward_parallel_redheffer(k, v, q)
    assert (r_par - r_seq).abs().max().item() < 2e-5
    assert (S_par - S_seq).abs().max().item() < 2e-5
    assert (P_par - P_seq).abs().max().item() < 2e-5

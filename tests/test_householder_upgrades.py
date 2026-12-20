"""Unit tests for ComplexPhaseHouseholderMemory & HouseholderMatrixMemory."""

from __future__ import annotations

import torch

from robotics.saryu_jepa.householder_plus import (
    ComplexHouseholderMatrixMemory,
    ComplexPhaseHouseholderLayer,
    ComplexPhaseHouseholderMemory,
    HouseholderMatrixMemory,
    HouseholderTensor3DMemory,
    SaryuFullTriStreamMemory,
    SaryuNestedTriStreamMemory,
    SaryuTriStreamMemory,
)


def test_complex_phase_householder_exact_unitary_norm():
    torch.manual_seed(0)
    layer = ComplexPhaseHouseholderLayer(mem_dim=64, n_heads=4, rank_k=2)
    B, H, dh_c = 3, 4, 8
    s_re = torch.randn(B, H, dh_c)
    s_im = torch.randn(B, H, dh_c)
    v_re = torch.randn(B, 2, H, dh_c)
    v_im = torch.randn(B, 2, H, dh_c)
    theta = torch.rand(B, 2, H) * 6.283185

    norm_before = (s_re.square() + s_im.square()).sum(dim=-1).sqrt()
    o_re, o_im = layer._apply_mirrors(s_re, s_im, v_re, v_im, theta)
    norm_after = (o_re.square() + o_im.square()).sum(dim=-1).sqrt()

    assert torch.allclose(norm_before, norm_after, atol=1e-5), (
        f"Unitary norm violated: max diff={(norm_before - norm_after).abs().max().item()}"
    )


def test_complex_phase_memory_train_equals_step():
    torch.manual_seed(1)
    mem = ComplexPhaseHouseholderMemory(latent_dim=32, action_dim=7, mem_dim=64, n_layers=2, n_heads=4, rank_k=2)
    mem.eval()
    B, T = 2, 17
    z = torch.randn(B, T, 32)
    a = torch.randn(B, T, 7)

    with torch.no_grad():
        y_par = mem(z, a)
        st = mem.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = mem.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)

    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"ComplexPhase train!=step max_err={max_err}"


def test_householder_matrix_memory_train_equals_step():
    torch.manual_seed(2)
    mem = HouseholderMatrixMemory(latent_dim=32, action_dim=7, mem_dim=64, n_layers=2, n_heads=4)
    mem.eval()
    B, T = 2, 17
    z = torch.randn(B, T, 32)
    a = torch.randn(B, T, 7)

    with torch.no_grad():
        y_par = mem(z, a)
        st = mem.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = mem.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)

    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"HouseholderMatrix train!=step max_err={max_err}"


def test_complex_householder_matrix_memory_train_equals_step():
    torch.manual_seed(3)
    mem = ComplexHouseholderMatrixMemory(latent_dim=32, action_dim=7, mem_dim=64, n_layers=2, n_heads=4)
    mem.eval()
    B, T = 2, 17
    z = torch.randn(B, T, 32)
    a = torch.randn(B, T, 7)

    with torch.no_grad():
        y_par = mem(z, a)
        st = mem.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = mem.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)

    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"ComplexHouseholderMatrix train!=step max_err={max_err}"


def test_householder_tensor3d_memory_train_equals_step():
    torch.manual_seed(4)
    mem = HouseholderTensor3DMemory(latent_dim=32, action_dim=7, mem_dim=64, n_layers=2, n_heads=4, d_c=4, d_k=8)
    mem.eval()
    B, T = 2, 17
    z = torch.randn(B, T, 32)
    a = torch.randn(B, T, 7)

    with torch.no_grad():
        y_par = mem(z, a)
        st = mem.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = mem.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)

    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"HouseholderTensor3D train!=step max_err={max_err}"


def test_saryu_tristream_memory_train_equals_step_and_param_budget():
    torch.manual_seed(5)
    mem = SaryuTriStreamMemory(latent_dim=256, action_dim=7, mem_dim=256, n_layers=2, n_heads=8)
    mat = HouseholderMatrixMemory(latent_dim=256, action_dim=7, mem_dim=256, n_layers=2, n_heads=8)
    n_tri = sum(p.numel() for p in mem.parameters())
    n_mat = sum(p.numel() for p in mat.parameters())
    assert n_tri <= n_mat, f"Expected TriStream ({n_tri}) <= Matrix2D ({n_mat}) params"

    mem.eval()
    B, T = 2, 19
    z = torch.randn(B, T, 256)
    a = torch.randn(B, T, 7)
    with torch.no_grad():
        y_par = mem(z, a)
        st = mem.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = mem.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)

    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"SaryuTriStream train!=step max_err={max_err}"


def test_saryu_nested_tristream_memory_train_equals_step_and_param_budget():
    torch.manual_seed(6)
    mem = SaryuNestedTriStreamMemory(latent_dim=256, action_dim=7, mem_dim=256, n_layers=2, n_heads=8, slow_stride=4)
    mat = HouseholderMatrixMemory(latent_dim=256, action_dim=7, mem_dim=256, n_layers=2, n_heads=8)
    n_nest = sum(p.numel() for p in mem.parameters())
    n_mat = sum(p.numel() for p in mat.parameters())
    assert n_nest <= n_mat, f"Expected NestedTriStream ({n_nest}) <= Matrix2D ({n_mat}) params"

    mem.eval()
    B, T = 2, 19
    z = torch.randn(B, T, 256)
    a = torch.randn(B, T, 7)
    with torch.no_grad():
        y_par = mem(z, a)
        st = mem.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = mem.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)

    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"SaryuNestedTriStream train!=step max_err={max_err}"


def test_saryu_full_tristream_step0_identity_parity_and_grads():
    torch.manual_seed(7)
    full = SaryuFullTriStreamMemory(latent_dim=256, action_dim=7, mem_dim=256, n_layers=2, n_heads=8)
    mat = HouseholderMatrixMemory(latent_dim=256, action_dim=7, mem_dim=256, n_layers=2, n_heads=8)

    # Tiny overhead over full-width Matrix2D (<100k params)
    extra = sum(p.numel() for p in full.parameters()) - sum(p.numel() for p in mat.parameters())
    assert 0 < extra < 100_000, f"Expected tiny auxiliary overhead, got {extra} params"

    # Share Matrix2D weights -> step-0 output must be bit-for-bit identical to Matrix2D
    full.in_proj.load_state_dict(mat.in_proj.state_dict())
    full.mat_layers.load_state_dict(mat.layers.state_dict())
    full.eval()
    mat.eval()
    B, T = 2, 13
    z = torch.randn(B, T, 256)
    a = torch.randn(B, T, 7)
    with torch.no_grad():
        y_full = full(z, a)
        y_mat = mat(z, a)
    assert (y_full - y_mat).abs().max().item() < 1e-6, "Step-0 identity with Matrix2D failed"

    # Perturb aux_out so auxiliary streams are active, then verify train == step parity (<1e-4)
    with torch.no_grad():
        full.aux_out.weight.normal_(std=0.05)
        y_par = full(z, a)
        st = full.init_state(B, z.device)
        ys = []
        for t in range(T):
            yt, st = full.step(z[:, t], a[:, t], st)
            ys.append(yt)
        y_seq = torch.stack(ys, dim=1)
    max_err = (y_par - y_seq).abs().max().item()
    assert max_err < 1e-4, f"SaryuFullTriStream train!=step max_err={max_err}"

    # Verify gradients flow through all 3 streams once aux_out is non-zero
    full.train()
    loss = full(z, a).pow(2).mean()
    loss.backward()
    assert full.aux_out.weight.grad.abs().sum().item() > 0.0
    assert full.transport.v_proj.weight.grad.abs().sum().item() > 0.0
    assert full.integrator.proj_x.weight.grad.abs().sum().item() > 0.0
    assert full.mat_layers[0].proj_q.weight.grad.abs().sum().item() > 0.0





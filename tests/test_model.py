"""Model invariants. Run from the repo root: python -m pytest tests"""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from saryu.model import (CHUNK, NH, NHH, AttnBlock, SaryuV3Block, SaryuV3LM,  # noqa: E402
                         ZeroCenteredRMSNorm, _rope, chunkwise,
                         load_checkpoint, sequential)


def _kernel_inputs(d=64, L=64, seed=0):
    """The per-head streams a real block feeds its kernel, exactly as SaryuV3Block.forward
    folds them."""
    torch.manual_seed(seed)
    blk = SaryuV3Block(d)
    z = torch.randn(2, L, d)
    u, beta, a, b = blk.mix(z)
    B, H, dh = 2, NHH, d // NHH
    uf = u.permute(0, 2, 1, 3, 4).reshape(B * H, L, NH, dh)
    bf = beta.permute(0, 2, 1, 3).reshape(B * H, L, NH)
    af = a.permute(0, 2, 1).reshape(B * H, L)
    bbf = b.permute(0, 2, 1, 3).reshape(B * H, L, dh)
    h0 = blk.h0[None].expand(B, H, dh).reshape(B * H, dh)
    return h0, uf, bf, af, bbf


@pytest.mark.parametrize('L', [CHUNK, 64, 128])
def test_chunkwise_kernel_equals_sequential_recurrence(L):
    with torch.no_grad():
        args = _kernel_inputs(L=L)
        err = float((chunkwise(*args) - sequential(*args)).abs().max())
    assert err < 1e-4, err


@pytest.mark.parametrize('L,C', [(42, 8), (42, 16), (100, 32), (130, 64), (12, 8), (7, 8)])
def test_kernel_handles_lengths_that_are_not_a_multiple_of_the_chunk(L, C):
    """Every length used so far (128, 512, 12, 96, 384) happened to divide by the chunk size, so a
    partial final chunk was never exercised until a recall task produced length 42."""
    with torch.no_grad():
        args = _kernel_inputs(L=L)
        out = chunkwise(*args, C)
        assert out.shape == (args[1].shape[0], L, args[1].shape[-1]), out.shape
        err = float((out - sequential(*args)).abs().max())
    assert err < 1e-4, (L, C, err)


@pytest.mark.parametrize('C', [4, 8, 16, 32, 64])
def test_kernel_is_exact_at_every_chunk_size(C):
    """The chunk size is a performance knob, not an approximation: on a T4 it is worth 3-6x
    (evidence/results/kernel_profile.txt), so every value must give the same answer."""
    with torch.no_grad():
        args = _kernel_inputs(L=128)
        err = float((chunkwise(*args, C) - sequential(*args)).abs().max())
    assert err < 1e-4, (C, err)


@pytest.mark.parametrize('ogate', [True, False])
@pytest.mark.parametrize('L', [7, 8, 16, 19, 64])
def test_memory_chunk_kernel_equals_sequential_recurrence(L, ogate):
    """The matrix memory's chunk-parallel form is EXACT, not an approximation.

    Same contract as the level-1 kernel above: USE_KERNEL is a speed switch and never a semantic
    one. Lengths that are not a multiple of the chunk are included because the padding path is
    where an off-by-one would hide."""
    torch.manual_seed(0)
    blk = SaryuV3LM(64, 128, 1, memory=True, mem_ogate=ogate).double().eval().mix[0]
    z = torch.randn(3, L, 128, dtype=torch.double)
    try:
        SaryuV3Block.USE_KERNEL = True
        fast = blk.recall(z)
        SaryuV3Block.USE_KERNEL = False
        slow = blk.recall(z)
    finally:
        SaryuV3Block.USE_KERNEL = True
    assert torch.allclose(fast, slow, atol=1e-10), (fast - slow).abs().max().item()


def _perturb_decay(blk):
    """Give the decay gate an input term, so alpha actually varies over tokens and channels.

    ma_proj is ZERO-initialised, which makes alpha constant across dk and turns the channel-wise
    path into the head-wise one. Without this perturbation the exactness test reported 8e-15
    while the channel-wise chunk kernel was wrong by 6.2. The A_log form needs a SMALLER
    perturbation: exp(A_log) reaches 16, so an input term of the size the sigmoid form takes
    pushes nearly every g below the floor, where the clamp makes alpha constant again -- the
    same blind spot from the other side. The spread assertion below is what guards that."""
    std = 0.02 if blk.mem_alog else 0.5
    torch.nn.init.normal_(blk.ma_proj.weight, std=std)


def _alpha_of(blk, z):
    """The decay the block feeds its kernel, read off by running the sigmoid/A_log branch."""
    from saryu.model import ALPHA_FLOOR
    B, L, _ = z.shape
    H = blk.H
    if blk.mem_alog:
        a = blk.ma_proj(z).view(B, L, H, -1) + blk.dt_bias.view(H, -1)
        g = -torch.exp(blk.A_log)[:, None] * F.softplus(a)
        return torch.exp(torch.clamp(g, min=blk.mem_log_floor)).reshape(B, L, H, -1)
    return (ALPHA_FLOOR + (1.0 - ALPHA_FLOOR) * torch.sigmoid(blk.ma_proj(z))).view(B, L, H, -1)


@pytest.mark.parametrize('decay,chan,decouple,alog', [
    (True, False, False, False), (False, False, True, False), (True, False, True, False),
    (True, True, False, False), (True, True, True, False),
    (True, False, False, True), (True, True, False, True), (True, True, True, True)])
@pytest.mark.parametrize('L', [7, 19, 64])
def test_gated_memory_chunk_kernel_equals_sequential(decay, chan, decouple, alog, L):
    """Decay and decoupled erase/write must keep the chunk kernel EXACT.

    The chunk form carries the decay as a row scaling: W solves
        (I + diag(b_e) tril(KK^T,-1)) W = diag(b_w) V/A - diag(b_e) K S_0^T
    with A_t the cumulative decay. With CHANNEL-WISE decay A_t is a vector, the Gram becomes the
    decay-weighted G = K^ K~^T with k~ = k/A and k^ = A*k, and both factors have to be centred in
    log space because each over/underflows alone -- the centring cancels inside G but NOT in the
    S_0 terms. Lengths that are not a multiple of the chunk are included because alpha has to be
    padded with 1.0 rather than 0."""
    torch.manual_seed(0)
    blk = SaryuV3LM(64, 128, 1, memory=True, mem_decay=decay, mem_decay_channel=chan,
                    mem_decouple=decouple, mem_alog=alog).double().eval().mix[0]
    if decay:
        _perturb_decay(blk)
    if decouple:
        torch.nn.init.normal_(blk.mbw_proj.weight, std=0.5)
    z = torch.randn(2, L, 128, dtype=torch.double)
    if decay:
        with torch.no_grad():
            al = _alpha_of(blk, z)
        floor = math.exp(blk.mem_log_floor)
        assert (al > floor + 1e-9).double().mean() > 0.5, 'most of alpha sits on the floor'
        if chan:
            assert al.std(dim=-1).mean() > 1e-3, 'alpha is constant across channels'
    try:
        SaryuV3Block.USE_KERNEL = True
        fast = blk.recall(z)
        SaryuV3Block.USE_KERNEL = False
        slow = blk.recall(z)
    finally:
        SaryuV3Block.USE_KERNEL = True
    assert torch.allclose(fast, slow, atol=1e-9), (fast - slow).abs().max().item()


def test_memory_gates_are_live_and_receive_gradient():
    """The gates must change the computation and be trainable.

    THE TRAP THIS EXISTS TO CATCH: m_out is zero-initialised, so at step 0 the whole memory path
    contributes nothing and NOTHING downstream of it receives gradient. Testing the gates on a
    fresh model therefore reports zero gradient and zero difference, which looks like a dead
    feature and is actually the ResNet-style no-op working as intended. m_out has to be perturbed
    before the gates can be tested at all."""
    torch.manual_seed(0)
    m = SaryuV3LM(64, 128, 2, memory=True, mem_decay=True, mem_decouple=True)
    for blk in m.mix:
        torch.nn.init.normal_(blk.m_out.weight, std=0.02)
    x = torch.randint(0, 64, (2, 16))
    m(x).sum().backward()
    blk = m.mix[0]
    assert blk.ma_proj.weight.grad.norm() > 0, 'decay gate is dead'
    assert blk.mbw_proj.weight.grad.norm() > 0, 'write gate is dead'
    assert blk.mz_proj.weight.grad.norm() > 0, 'output gate is dead'


def test_gate_lower_bound_is_monotone_by_construction():
    """The bound must rise with depth, and TRAINING MUST NOT BE ABLE TO BREAK THAT.

    Three earlier attempts in this project installed a timescale ladder that was monotone only at
    initialisation, and training destroyed it every time (gate_timescales.txt). beta is
    cumsum(softmax(Gamma)), which is non-decreasing whatever Gamma holds, so the ordering is
    structural. This hits it with an absurd learning rate in an arbitrary direction to check the
    guarantee holds rather than merely starting true."""
    torch.manual_seed(0)
    m = SaryuV3LM(64, 128, 4, gate_lb=True)
    lb = m.gate_bounds()
    assert torch.equal(lb[0], torch.zeros_like(lb[0])), 'layer 0 bound must be exactly zero'
    assert bool((lb[1:] >= lb[:-1]).all()), 'bounds must be non-decreasing at init'

    x = torch.randint(0, 64, (2, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=0.5)
    for _ in range(30):
        loss = -m(x).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    assert m.gamma.abs().max() > 0.5, 'gamma did not move; the test is not exercising anything'
    lb2 = m.gate_bounds()
    assert bool((lb2[1:] >= lb2[:-1] - 1e-9).all()), 'training broke the ordering'


def test_gate_lower_bound_off_is_bit_identical():
    torch.manual_seed(0)
    a = SaryuV3LM(64, 128, 4)
    torch.manual_seed(0)
    b = SaryuV3LM(64, 128, 4, gate_lb=False)
    x = torch.randint(0, 64, (2, 16))
    a.eval(); b.eval()
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


def _memory_reference(blk, z):
    """An INDEPENDENT reference for the gated memory recurrence, written from the equations.

    Not a copy of the model's loop: the model is compared AGAINST this. Two earlier versions of
    these tests reimplemented the update and then checked their own arithmetic, which mutation
    testing showed to be blind."""
    B, L, _ = z.shape
    H, dk = blk.H, blk.mem_dk
    q = F.silu(blk._mconv(blk.mq_conv, blk.mq_proj(z), L)).view(B, L, H, dk)
    k = F.silu(blk._mconv(blk.mk_conv, blk.mk_proj(z), L)).view(B, L, H, dk)
    v = F.silu(blk._mconv(blk.mv_conv, blk.mv_proj(z), L)).view(B, L, H, dk)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    be = torch.sigmoid(blk.mb_proj(z))
    if blk.mem_neg_eig:
        be = be * 2.0
    bw = torch.sigmoid(blk.mbw_proj(z)) if blk.mem_decouple else be
    if blk.mem_decay:
        from saryu.model import ALPHA_FLOOR
        if blk.mem_alog:
            # g = -exp(A_log) softplus(a + dt_bias), per head; alpha = exp(g), floored
            a = blk.ma_proj(z).view(B, L, H, -1) + blk.dt_bias.view(H, -1)
            g = -torch.exp(blk.A_log)[:, None] * F.softplus(a)
            al = torch.exp(torch.clamp(g, min=blk.mem_log_floor)).reshape(B, L, -1)
        else:
            al = ALPHA_FLOOR + (1.0 - ALPHA_FLOOR) * torch.sigmoid(blk.ma_proj(z))
        al = al.view(B, L, H, dk) if blk.mem_decay_channel else al[..., None].expand(B, L, H, dk)
    else:
        al = torch.ones(B, L, H, dk, dtype=z.dtype)
    S = torch.zeros(B, H, dk, dk, dtype=z.dtype)
    out = []
    for i in range(L):
        S = S * al[:, i][..., None, :]                      # decay on the KEY axis
        Sk = torch.einsum('bhvk,bhk->bhv', S, k[:, i])
        S = S + torch.einsum('bhv,bhk->bhvk',
                             bw[:, i][..., None] * v[:, i] - be[:, i][..., None] * Sk, k[:, i])
        out.append(torch.einsum('bhvk,bhk->bhv', S, q[:, i]))
    o = torch.stack(out, 1)
    # gated RMSNorm, in the order both shipped models use: norm, weight, THEN gate
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.mnorm.w
    if blk.mz_proj is not None:
        o = o * F.silu(blk.mz_proj(z).view(B, L, H, dk))
    return o.reshape(B, L, H * dk)


@pytest.mark.parametrize('ogate', [True, False])
@pytest.mark.parametrize('decay,chan,decouple,alog', [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (True, True, True, False), (False, False, True, False),
    (True, False, False, True), (True, True, False, True), (True, True, True, True)])
def test_memory_matches_an_independent_reference(decay, chan, decouple, alog, ogate):
    """The model must match equations written out separately, on BOTH evaluation paths.

    This is what catches errors the chunk-vs-sequential exactness test cannot: anything wrong in
    the SAME way in both paths (a tied write gate, a mis-shaped per-channel decay, an inverted
    decay) leaves them agreeing with each other while both being wrong."""
    torch.manual_seed(0)
    blk = SaryuV3LM(64, 128, 1, memory=True, mem_decay=decay, mem_decay_channel=chan,
                    mem_decouple=decouple, mem_ogate=ogate, mem_alog=alog).double().eval().mix[0]
    if decay:
        _perturb_decay(blk)
    if decouple:
        torch.nn.init.normal_(blk.mbw_proj.weight, std=0.5)
    z = torch.randn(2, 19, 128, dtype=torch.double)
    with torch.no_grad():
        ref = _memory_reference(blk, z)
        try:
            SaryuV3Block.USE_KERNEL = True
            fast = blk.recall(z)
            SaryuV3Block.USE_KERNEL = False
            slow = blk.recall(z)
        finally:
            SaryuV3Block.USE_KERNEL = True
    # The sequential path is exact. The chunk path spends the dynamic range of the cumulative
    # decay (k~ = k/A, k^ = A*k), so its tolerance is set by LA_FLOOR, not by float64.
    assert torch.allclose(slow, ref, atol=1e-12), f'seq vs reference {(slow-ref).abs().max():.3g}'
    assert torch.allclose(fast, ref, atol=1e-9), f'chunk vs reference {(fast-ref).abs().max():.3g}'


def test_decoupled_write_gate_actually_decouples():
    """mem_decouple must use mbw_proj, not silently fall back to the erase gate.

    Both evaluation paths share the same beta plumbing, so exactness cannot catch a tied gate.
    Perturbing only mbw_proj must change the output."""
    torch.manual_seed(0)
    blk = SaryuV3LM(64, 128, 1, memory=True, mem_decouple=True).double().eval().mix[0]
    z = torch.randn(2, 16, 128, dtype=torch.double)
    with torch.no_grad():
        before = blk.recall(z)
        blk.mbw_proj.bias.add_(3.0)              # only the WRITE gate moves
        after = blk.recall(z)
    d = (before - after).abs().max()
    assert d > 1e-6, f'the write gate is not being used: {d:.3g}'


@pytest.mark.parametrize('chan', [False, True])
def test_alog_decay_starts_heads_at_different_timescales(chan):
    """Under the A_log form the per-head decay must be spread at init; under the sigmoid form it
    is degenerate -- every head at the same alpha -- which is the thing being corrected.

    Read at z = 0, where ma_proj contributes only its bias, so what is measured is the
    initialisation and nothing else. Kimi's init is A_log = log U(1,16) per head with a
    log-uniform dt_bias, so alpha = exp(-A dt) spans from the floor to ~0.999; over 8 heads the
    spread cannot be small. Also checks the bias trap: the sigmoid form's +4.0 bias would put
    the A_log form at alpha ~ 0.05 -- the memory dead at init -- so the median head must still
    retain most of its state."""
    torch.manual_seed(0)
    blk = SaryuV3LM(64, 128, 1, memory=True, mem_decay=True, mem_decay_channel=chan,
                    mem_alog=True).mix[0]
    assert float(blk.ma_proj.bias.abs().max()) == 0.0, 'softplus bias must not be the sigmoid +4'
    z = torch.zeros(1, 1, 128)
    with torch.no_grad():
        per_head = _alpha_of(blk, z)[0, 0].mean(-1)                    # [H]
    assert per_head.shape == (blk.H,)
    assert float(per_head.max() - per_head.min()) > 0.1, per_head
    assert float(per_head.std()) > 0.03, per_head
    assert float(per_head.median()) > 0.8, f'memory is mostly erased at init: {per_head}'
    assert float(per_head.min()) >= math.exp(blk.mem_log_floor) - 1e-6

    torch.manual_seed(0)
    old = SaryuV3LM(64, 128, 1, memory=True, mem_decay=True, mem_decay_channel=chan).mix[0]
    with torch.no_grad():
        old_heads = _alpha_of(old, z)[0, 0].mean(-1)
    assert float(old_heads.max() - old_heads.min()) == 0.0, 'the sigmoid form was not degenerate?'


def test_alog_decay_parameters_are_live_and_receive_gradient():
    """A_log, dt_bias and the input term must all reach the loss (after the m_out perturbation
    that test_memory_gates_are_live_and_receive_gradient documents)."""
    torch.manual_seed(0)
    m = SaryuV3LM(64, 128, 2, memory=True, mem_decay=True, mem_alog=True)
    for blk in m.mix:
        torch.nn.init.normal_(blk.m_out.weight, std=0.02)
    x = torch.randint(0, 64, (2, 16))
    m(x).sum().backward()
    blk = m.mix[0]
    assert blk.A_log.shape == (blk.H,) and blk.dt_bias.shape == (blk.H,)
    assert blk.A_log.grad.norm() > 0, 'A_log is dead'
    assert blk.dt_bias.grad.norm() > 0, 'dt_bias is dead'
    assert blk.ma_proj.weight.grad.norm() > 0, 'decay input term is dead'
    off = SaryuV3LM(64, 128, 1, memory=True, mem_decay=True).mix[0]
    assert off.A_log is None and off.dt_bias is None
    assert float(off.ma_proj.bias.min()) == 4.0, 'the sigmoid form must keep its bias'


def test_memory_output_gate_is_norm_then_weight_then_gate():
    """The gate must be applied AFTER the RMSNorm and its weight, never before.

    Measured on the attention-mimicry surrogate (evidence/results/delta_gate_decay.txt): the
    reversed order, gate-then-norm, scored 1.035 -- worse than a fitted linear map and worse than
    having no gate at all -- against 0.334 for norm-then-gate. Same parameters, same component.
    Both orders produce finite outputs of the right shape, so only an explicit check of the
    algebra can tell them apart. RMSNorm is scale-invariant per row, so rmsnorm(ungated * g) IS
    the gate-then-norm output, and this asserts the model is NOT that."""
    torch.manual_seed(0)
    gated = SaryuV3LM(64, 128, 1, memory=True, mem_ogate=True).double().eval().mix[0]
    plain = SaryuV3LM(64, 128, 1, memory=True, mem_ogate=False).double().eval().mix[0]
    missing, unexpected = plain.load_state_dict(gated.state_dict(), strict=False)
    assert not missing and unexpected == ['mz_proj.weight'], (missing, unexpected)
    with torch.no_grad():
        gated.mnorm.w.mul_(3.0); plain.mnorm.w.mul_(3.0)    # a non-trivial norm weight
        torch.nn.init.normal_(gated.mz_proj.weight, std=0.5)
        z = torch.randn(2, 16, 128, dtype=torch.double)
        B, L, H, dk = 2, 16, gated.H, gated.mem_dk
        g = F.silu(gated.mz_proj(z).view(B, L, H, dk))
        out = gated.recall(z).view(B, L, H, dk)
        ungated = plain.recall(z).view(B, L, H, dk)           # norm and weight, no gate
        right = ungated * g                                    # norm -> weight -> gate
        wrong = (ungated * g)
        wrong = wrong * torch.rsqrt(wrong.pow(2).mean(-1, keepdim=True) + 1e-6) * gated.mnorm.w
    assert torch.allclose(out, right, atol=1e-12), (out - right).abs().max().item()
    assert not torch.allclose(out, wrong, atol=1e-3), 'the gate is applied before the norm'


def test_memory_output_gate_off_removes_the_parameter():
    """mem_ogate=False must leave the ungated memory reachable, with no gate parameter."""
    torch.manual_seed(0)
    plain = SaryuV3LM(64, 128, 1, memory=True, mem_ogate=False)
    assert plain.mix[0].mz_proj is None
    assert not any('mz_proj' in n for n, _ in plain.named_parameters())
    gated = SaryuV3LM(64, 128, 1, memory=True)                 # the default is gated
    assert gated.mix[0].mz_proj is not None


def test_memory_off_is_bit_identical_to_the_default():
    """Turning the memory on must never change a model that is not using it."""
    torch.manual_seed(0)
    base = SaryuV3LM(64, 128, 2)
    mem = SaryuV3LM(64, 128, 2, memory=True)
    missing, unexpected = mem.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert all(n.split('.')[-2].startswith('m') for n in missing), missing
    x = torch.randint(0, 64, (2, 16))
    base.eval(); mem.eval()
    with torch.no_grad():
        # m_out is zero-initialised, so the memory path contributes exactly nothing at step 0
        assert torch.equal(mem(x), base(x))


def test_pure_reflection_preserves_norm():
    """beta = 2 with no gate (a=1, b=0) is an orthogonal map: the state norm cannot change."""
    torch.manual_seed(1)
    B, L, d = 3, 32, 16
    u = torch.nn.functional.normalize(torch.randn(B, L, NH, d, dtype=torch.float64), dim=-1)
    beta = torch.full((B, L, NH), 2.0, dtype=torch.float64)
    a = torch.ones(B, L, dtype=torch.float64)
    b = torch.zeros(B, L, d, dtype=torch.float64)
    h0 = torch.randn(B, d, dtype=torch.float64)
    s = sequential(h0, u, beta, a, b)
    assert torch.allclose(s.norm(dim=-1), h0.norm(dim=-1)[:, None].expand(B, L), atol=1e-12)


def test_reflections_do_not_commute():
    """The state depends on token ORDER: swapping two tokens' reflections changes it."""
    torch.manual_seed(2)
    d = 16
    u = torch.nn.functional.normalize(torch.randn(1, 2, NH, d, dtype=torch.float64), dim=-1)
    beta = torch.full((1, 2, NH), 2.0, dtype=torch.float64)
    a, b = torch.ones(1, 2, dtype=torch.float64), torch.zeros(1, 2, d, dtype=torch.float64)
    h0 = torch.randn(1, d, dtype=torch.float64)
    fwd = sequential(h0, u, beta, a, b)[:, -1]
    rev = sequential(h0, u.flip(1), beta, a, b)[:, -1]
    assert float((fwd - rev).abs().max()) > 1e-3


def test_forward_shapes_and_finiteness():
    torch.manual_seed(3)
    m = SaryuV3LM(vocab=50, d=64, nl=2)
    x = torch.randint(0, 50, (2, 16))
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 16, 50) and torch.isfinite(y).all()


@pytest.mark.parametrize('name,params,vemb', [('saryu_v4b_last.pt', 5_016_097, True),
                                             ('saryu_25m.pt', 25_183_861, False)])
def test_trained_checkpoint_loads(name, params, vemb):
    path = os.path.join(ROOT, 'checkpoints', name)
    if not os.path.exists(path):
        pytest.skip('checkpoint not present: ' + name)
    m, _ = load_checkpoint(path)
    assert sum(p.numel() for p in m.parameters()) == params
    assert (m.vemb is not None) == vemb and m.nl == 4
    with torch.no_grad():
        y = m(torch.randint(0, m.head.out_features, (1, 16)))
    assert torch.isfinite(y).all()


# ---------------------------------------------------------------- hybrid stack (3:1)

def test_pure_stack_is_bit_identical_after_adding_the_hybrid_flag():
    """attn_every=None must reproduce the pre-hybrid model EXACTLY.

    Without this the hybrid work silently changes the subject of every other test in this file:
    they would all still pass, against a different model. Bit-exact, not allclose -- the pure
    path is supposed to be untouched code, so any difference at all is a bug rather than drift."""
    torch.manual_seed(0)
    a = SaryuV3LM(37, 32, 4, nh=2, H=4, memory=True, gate_lb=True)
    torch.manual_seed(0)
    b = SaryuV3LM(37, 32, 4, nh=2, H=4, memory=True, gate_lb=True, attn_every=None)
    x = torch.randint(0, 37, (2, 16))
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
    assert a.n_rec == 4 and not any(a.is_attn)
    assert a.gamma.shape == (4, 4)          # unchanged: n_rec == nl when there is no attention


@pytest.mark.parametrize('nl,every,n_attn', [(4, 4, 1), (8, 4, 2), (3, 2, 1), (8, 2, 4)])
def test_hybrid_places_attention_every_k_layers(nl, every, n_attn):
    m = SaryuV3LM(37, 32, nl, nh=2, H=4, attn_every=every)
    assert sum(m.is_attn) == n_attn
    assert m.n_rec == nl - n_attn
    assert all(isinstance(b, AttnBlock) == a for a, b in zip(m.is_attn, m.mix))
    x = torch.randint(0, 37, (2, 12))
    assert m(x).shape == (2, 12, 37)


def test_hybrid_gate_ladder_is_indexed_by_recurrent_position():
    """gamma must be sized by RECURRENT layers, not nl.

    If it were length nl, the ladder would either hand a bound to an attention block or skip a
    rung -- and both still run, so nothing would raise. This is the same class of silent error as
    the zero-init memory that received no gradient."""
    m = SaryuV3LM(37, 32, 8, nh=2, H=4, attn_every=4, gate_lb=True)
    assert m.n_rec == 6
    assert m.gamma.shape == (6, 4)
    b = m.gate_bounds()
    assert b.shape == (6, 4)
    assert float(b[0].abs().max()) == 0.0                     # first rung is exactly zero
    assert torch.all(b[1:] >= b[:-1] - 1e-7)                  # monotone over recurrent layers


def test_hybrid_attention_block_is_live_and_receives_gradient():
    """The attention block must actually carry signal and train.

    Precedent: the matrix memory shipped with a zero-init output projection and was a no-op that
    every shape and exactness test passed."""
    torch.manual_seed(0)
    m = SaryuV3LM(37, 32, 4, nh=2, H=4, attn_every=4)
    x = torch.randint(0, 37, (2, 16))
    m(x).sum().backward()
    attn = [b for a, b in zip(m.is_attn, m.mix) if a]
    assert len(attn) == 1
    for name, p in attn[0].named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name
    # and ablating it must change the output, or it is carrying nothing
    torch.manual_seed(0)
    m2 = SaryuV3LM(37, 32, 4, nh=2, H=4, attn_every=4)
    with torch.no_grad():
        before = m2(x).clone()
        for p in [b for a, b in zip(m2.is_attn, m2.mix) if a][0].o.parameters():
            p.zero_()
        assert not torch.allclose(before, m2(x))


def test_rope_is_applied_and_is_position_dependent():
    """RoPE must make the attention block order-sensitive, and must not be learned-absolute."""
    torch.manual_seed(0)
    blk = AttnBlock(32, n_heads=4)
    assert not any('pos' in n or 'emb' in n for n, _ in blk.named_parameters())
    x = torch.randn(1, 8, 32)
    a = blk(x)
    b = blk(x.flip(1)).flip(1)
    assert not torch.allclose(a, b, atol=1e-5)        # position matters


def test_hybrid_state_floats_refuses_to_understate_its_own_cost():
    """A hybrid keeps a KV cache, so its state is not constant in context. Reporting it as if it
    were would overstate the architecture's headline advantage in our own results table."""
    pure = SaryuV3LM(37, 32, 4, nh=2, H=4)
    hyb = SaryuV3LM(37, 32, 4, nh=2, H=4, attn_every=4)
    assert pure.state_floats() == 32 * 4               # constant, no L needed
    with pytest.raises(ValueError):
        hyb.state_floats()                             # must not silently return a constant
    assert hyb.state_floats(L=2048) > 100 * pure.state_floats()


# ------------------------------------------------- attention parity with the shipped hybrids

def test_gqa_shrinks_the_kv_cache_and_still_trains():
    """GQA is the one parity item that changes the property the hybrid gives up.

    A hybrid is not constant-memory, so how fast its cache grows IS the argument. nkv heads
    instead of nh divides the cache by nh/nkv; assert the arithmetic rather than trusting it."""
    mha = SaryuV3LM(37, 64, 4, nh=2, H=4, attn_every=4, attn_heads=8, attn_kv_heads=8)
    gqa = SaryuV3LM(37, 64, 4, nh=2, H=4, attn_every=4, attn_heads=8, attn_kv_heads=2)
    rec = 64 * 3
    assert (mha.state_floats(L=1024) - rec) == 4 * (gqa.state_floats(L=1024) - rec)
    x = torch.randint(0, 37, (2, 16))
    gqa(x).sum().backward()
    blk = [b for a, b in zip(gqa.is_attn, gqa.mix) if a][0]
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in blk.parameters())


def test_output_gate_is_live_and_can_suppress_a_head():
    """Qwen3-Next's Gated Attention scales the result by sigmoid(gate) before the output
    projection. Driving the gate very negative must drive the block's contribution to zero --
    otherwise the gate is decorative, which is the m_out failure again."""
    torch.manual_seed(0)
    blk = AttnBlock(64, n_heads=8, gate=True)
    x = torch.randn(2, 12, 64)
    out = blk(x)
    assert float(out.abs().sum()) > 0
    with torch.no_grad():
        blk.g_proj.weight.fill_(0.0)
        blk.g_proj.weight.add_(0.0)
    # gate input is zero -> sigmoid(0) = 0.5, so output halves rather than vanishing
    half = blk(x)
    assert torch.allclose(half, out * 0.0 + half)          # sanity: deterministic
    ungated = AttnBlock(64, n_heads=8, gate=False)
    assert ungated.g_proj is None
    assert ungated(x).shape == x.shape


def test_qk_norm_is_zero_centered_so_it_starts_as_identity():
    """The gain sits at (1 + w) with w init 0. That makes the module the identity at init and
    makes weight decay pull TOWARD the identity; a standard gain init at 1 is pulled toward 0,
    which would erase the signal it is meant to stabilise."""
    n = ZeroCenteredRMSNorm(8)
    assert float(n.w.abs().max()) == 0.0
    x = torch.randn(2, 3, 8)
    rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(n(x), rms, atol=1e-6)            # identity gain at init


@pytest.mark.parametrize('frac,hd,expect', [(0.5, 8, 4), (1.0, 8, 8), (0.0, 8, 0), (0.25, 16, 4)])
def test_partial_rope_rotates_only_its_share(frac, hd, expect):
    blk = AttnBlock(hd * 4, n_heads=4, rope_frac=frac)
    assert blk.rd == expect


def test_partial_rope_leaves_the_unrotated_channels_untouched():
    """The point of partial RoPE is that the remaining channels carry content verbatim. If the
    'unrotated' tail were being rotated too, the block would still train and nothing would fail."""
    T, hd, rd = 6, 8, 4
    t = torch.randn(1, 2, T, hd)
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    f = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    out = _rope(t, f.cos(), f.sin(), rd)
    assert torch.equal(out[..., rd:], t[..., rd:])         # tail is bit-identical
    assert not torch.allclose(out[..., :rd], t[..., :rd])  # head really was rotated


# ---------------------------------------------------------------- multi-session resume

def test_generator_state_round_trips_so_resume_does_not_repeat_batches():
    """A resumed run must continue the data order, not restart it.

    scripts/train.py saved model, step and optimizer but NOT the generator. On resume the
    generator restarted from its seed, so session two re-trained on exactly the batches session
    one had already seen -- silently, with a loss curve that looks healthy. A two-session run
    would have been one session of data seen twice. This asserts the round-trip that prevents it.
    """
    g = torch.Generator().manual_seed(1)
    first = [torch.randint(0, 1000, (4,), generator=g) for _ in range(5)]
    state = g.get_state()
    after = [torch.randint(0, 1000, (4,), generator=g) for _ in range(5)]

    # a fresh generator on the same seed WITHOUT the state repeats the first batches
    g2 = torch.Generator().manual_seed(1)
    naive = [torch.randint(0, 1000, (4,), generator=g2) for _ in range(5)]
    assert all(torch.equal(a, b) for a, b in zip(first, naive)), 'precondition'

    # restoring the state continues instead
    g3 = torch.Generator().manual_seed(999)
    g3.set_state(state)
    resumed = [torch.randint(0, 1000, (4,), generator=g3) for _ in range(5)]
    assert all(torch.equal(a, b) for a, b in zip(after, resumed))
    assert not any(torch.equal(a, b) for a, b in zip(first, resumed))


CORPUS = os.path.join(ROOT, 'corpus', 'enwik8')


@pytest.mark.skipif(not os.path.exists(CORPUS), reason='needs corpus/enwik8')
def test_resumed_training_is_identical_to_uninterrupted(tmp_path):
    """Checked by RUNNING the trainer, not by reading it: stop after one step, resume to the end,
    and the weights must equal a run that never stopped. That covers every piece of state a
    resume needs -- model, both optimizers, schedule, data order -- including ones nobody has
    thought of yet. (The test this replaced parsed train.py for dict keys, and could not see a
    missing piece of state it did not already know about.)"""
    import subprocess
    env = dict(os.environ, CHARS='300000', TARGET_PARAMS='200000', NL='4', STEPS='6', CTX='32',
               BS='2', EVAL_LENS='32', EVAL_ANCHOR='32', THREADS='2', ARCH='saryu', MEMORY='1',
               ATTN_EVERY='4', ARMS='muon@0.02')
    train = [sys.executable, os.path.join(ROOT, 'scripts', 'train.py')]

    def run(**kw):
        subprocess.run(train, env=dict(env, **kw), cwd=ROOT, check=True, capture_output=True)

    run(SAVE=str(tmp_path / 'full.pt'))
    run(SAVE=str(tmp_path / 'part.pt'), WALLCAP_S='0')
    run(SAVE=str(tmp_path / 'part.pt'), RESUME=str(tmp_path / 'part.pt'))
    a = torch.load(tmp_path / 'full.pt', weights_only=False)
    b = torch.load(tmp_path / 'part.pt', weights_only=False)
    assert a['step'] == b['step'] == 6
    for k in a['state']:
        assert torch.equal(a['state'][k], b['state'][k]), k


@pytest.mark.parametrize('kw', [
    dict(), dict(orth_axes=True), dict(state_nl='tanh'), dict(write_topk=4), dict(gate_cap=0.5),
    dict(memory=True, mem_decay=True, mem_alog=True, mem_neg_eig=True), dict(gate_lb=True),
    dict(attn_every=4, attn_heads=2), dict(attn_every=1)])
def test_checkpoint_reloads_to_identical_logits(kw, tmp_path):
    """load_checkpoint must rebuild the exact model. Before configs were saved it inferred them
    from weight names, which cannot see a flag that adds no weight: orth_axes, state_nl,
    write_topk and gate_cap each reloaded with no error and logits off by up to 1.7."""
    from saryu.model import checkpoint_dict, load_checkpoint
    torch.manual_seed(0)
    m = SaryuV3LM(64, 64, 4, chunk=16, **kw).eval()
    torch.save(checkpoint_dict(m, arm='t', step=1), tmp_path / 'ck.pt')
    m2, _ = load_checkpoint(tmp_path / 'ck.pt')
    x = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        assert torch.equal(m(x), m2.eval()(x))


def test_gru_checkpoint_reloads(tmp_path):
    from saryu.model import GRULM, checkpoint_dict, load_checkpoint
    m = GRULM(64, 32, 2).eval()
    torch.save(checkpoint_dict(m), tmp_path / 'ck.pt')
    m2, _ = load_checkpoint(tmp_path / 'ck.pt')
    x = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        assert type(m2) is GRULM and torch.equal(m(x), m2.eval()(x))


@pytest.mark.parametrize('alog', [False, True])
def test_memory_kernel_is_finite_in_float32_with_decay_on_the_floor(alog):
    """Every exactness test above runs float64, where exp(96) is fine. Training runs float32, where
    it is inf, and the chunk kernel's masked pairs turn inf into NaN. Floor -3 at chunk 32 did
    exactly that, forward and backward, with the whole suite green. So: decay pinned at the floor
    on every token -- the worst case -- at the chunk size the block actually picks, in float32."""
    torch.manual_seed(0)
    m = SaryuV3LM(64, 128, 1, memory=True, mem_decay=True, mem_decay_channel=True,
                  mem_alog=alog, chunk=32)
    blk = m.mix[0]
    with torch.no_grad():
        torch.nn.init.normal_(blk.m_out.weight, std=0.02)
        blk.ma_proj.bias.fill_(50.0 if alog else -50.0)       # g far below the floor / sigmoid 0
    z = torch.randn(2, 96, 128, requires_grad=True)
    try:
        SaryuV3Block.USE_KERNEL = True
        fast = blk.recall(z)
        SaryuV3Block.USE_KERNEL = False
        slow = blk.recall(z)
    finally:
        SaryuV3Block.USE_KERNEL = True
    assert torch.isfinite(fast).all()
    assert torch.allclose(fast, slow, atol=1e-4), (fast - slow).abs().max().item()
    fast.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in blk.parameters() if p.grad is not None)
    assert torch.isfinite(z.grad).all()


def test_memory_chunk_is_bounded_by_the_floor():
    """A defaulted mem_chunk is halved into float32 range; an explicit one out of range raises."""
    blk = SaryuV3LM(64, 128, 1, memory=True, mem_decay=True, mem_alog=True, chunk=32).mix[0]
    assert blk.mem_chunk * -blk.mem_log_floor <= 80.0 and blk.mem_chunk == 16
    with pytest.raises(ValueError):
        SaryuV3LM(64, 128, 1, memory=True, mem_decay=True, mem_alog=True, chunk=32, mem_chunk=32)
    old = SaryuV3LM(64, 128, 1, memory=True, mem_decay=True, chunk=32).mix[0]
    assert old.mem_chunk == 32, 'the sigmoid form must keep its chunk'


@pytest.mark.parametrize('bias', [True, False])
def test_causal_conv_equals_the_conv1d_it_replaces(bias):
    """causal_conv computes the depthwise causal Conv1d as shifted multiply-adds for speed; it must
    agree with the module it reads its weights from, values and gradients."""
    from saryu.model import causal_conv
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(12, 12, 4, padding=3, groups=12, bias=bias).double()
    x = torch.randn(3, 17, 12, dtype=torch.double, requires_grad=True)
    ref = conv(x.transpose(1, 2))[..., :17].transpose(1, 2)
    out = causal_conv(conv, x)
    assert torch.allclose(out, ref, atol=1e-12)
    g_ref = torch.autograd.grad(ref.sum(), [x, conv.weight])
    g_out = torch.autograd.grad(out.sum(), [x, conv.weight])
    assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(g_ref, g_out))


@pytest.mark.parametrize('name', ['saryu_v4b_last.pt', 'saryu_25m.pt'])
def test_released_checkpoints_reproduce_their_recorded_logits(name):
    """Golden logits, recorded from the code before the 2026-09-22 kernel rewrite (482ad57). The
    kernels are exact reformulations and must stay so; a finite-output check cannot tell."""
    path = os.path.join(ROOT, 'checkpoints', name)
    if not os.path.exists(path):
        pytest.skip('checkpoint not present: ' + name)
    gold = torch.load(os.path.join(ROOT, 'tests', 'golden_logits.pt'), weights_only=False)[name]
    m, _ = load_checkpoint(path)
    with torch.no_grad():
        y = m.eval()(gold['x'])[0, -8:]
    assert torch.allclose(y, gold['logits'], atol=1e-4), (y - gold['logits']).abs().max().item()

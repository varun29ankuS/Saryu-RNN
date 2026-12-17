"""Saryu v3: a recurrent language model whose state is carried by Householder reflections.

Each layer keeps one small VECTOR state per head. Every token, per head:

    T_t = H_2 H_1,   H_i = I - beta_i u_i u_i^T      u_i unit, beta_i = 1 - cos(theta_i) in [0, 2]
    h_t = a_t * T_t h_{t-1} + b_t                     a_t = 1 - g_t,  b_t = g_t * c_t,
                                                      g_t = (1 - cos(phi_t)) / 2, per head

beta = 2 is a pure reflection (norm-preserving, eigenvalue -1); reflections do not commute, so the
state depends on the ORDER of the tokens. The gate g decides how much of the state is replaced by
new content c. The recurrence is trained with an exact chunk-parallel kernel (`chunkwise`), which
matches the step-by-step recurrence (`sequential`) to float precision.

Block anatomy: LayerNorm -> depthwise causal conv(4) -> transport -> per-head RMSNorm ->
SiLU output gate, interleaved with a SwiGLU feed-forward.

This module is the model code of the trained checkpoints, extracted verbatim from the training
scripts (5M v4b and 25M runs, enwik8):

    checkpoints/saryu_v4b_last.pt   5,016,097 params  d=320  use_vemb=True
    checkpoints/saryu_25m.pt       25,183,861 params  d=744  use_vemb=False

Loading either into this module reproduces the original code's logits exactly.

REFERENCES
  [Grazzi et al. 2024] Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues, arXiv 2411.12537
  [Siems et al. 2025] DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products, arXiv 2502.10297
  [Yang et al. 2024a] Parallelizing Linear Transformers with the Delta Rule over Sequence Length, arXiv 2406.06484
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NH, NHH = 2, 8      # n_h reflections per head, number of heads
ALPHA_FLOOR = math.exp(-1.0)   # ~0.368; floor on the memory decay, see _recall_chunk
ALOG_FLOOR = -3.0   # log-alpha floor of the A_log form; the value delta_gate_decay.txt measured
# _recall_chunk forms exp(la_c - la_d) for EVERY pair in a chunk before masking, so the worst
# entry is exp(mem_chunk * |log floor|) and float32 overflows at exp(88.7) -- to inf, then inf * 0
# = NaN. Floor -3 at chunk 32 is 96: NaN forward and backward. Every exactness test runs float64
# and passes there, so this bound is enforced at construction and not left to a test.
MAX_LOG_SPREAD = 80.0
CHUNK = 8           # chunk length of the parallel kernel


# ------------------------------------------------------------ chunkwise kernel (proven)
_TRI_CACHE = {}


def _tri(kind, n, device, dtype):
    """Cached constant triangular masks.

    These depend only on the chunk size, and rebuilding them per chunk per layer per step showed
    up as 144 aten::tril calls at 334us each in a CPU profile of one 5M model. They are constants:
    never mutated, never require grad, so one tensor per (kind, n, device, dtype) is safe. Returned
    tensors must be treated as read-only -- everything here consumes them in a multiply."""
    key = (kind, n, str(device), dtype)
    t = _TRI_CACHE.get(key)
    if t is None:
        if kind == 'eye':
            t = torch.eye(n, device=device, dtype=dtype)
        else:
            t = torch.tril(torch.ones(n, n, device=device, dtype=dtype),
                           -1 if kind == 'strict' else 0)
        _TRI_CACHE[key] = t
    return t


def chunkwise(h0, u, beta, a, b, C=CHUNK):
    """h_t = a_t T_t h_{t-1} + b_t, chunk-parallel. Inverse-free influence form; exact for
    all beta (chunkwise.py: max err ~4e-7 over 15 configs).

    The chunk's start state h enters LINEARLY -- as h*sc0 on every row of the cumulative write,
    and through the solve as (P h)*sc0 with P = Lmat^-1 U -- so every chunk's solve runs in one
    batched call before the loop, and the loop only carries h across chunk boundaries with two
    matvecs. It used to solve, exp and mask per chunk, 16 times per layer at the launch shape."""
    B, L, n_h, d = u.shape
    # A length that is not a multiple of C is padded with IDENTITY steps -- beta = 0 (no
    # reflection), a = 1 (no decay), b = 0 (no write) -- so the state passes through unchanged
    # and the padded outputs are dropped. (Until 2026-09-16 a partial final chunk raised; every
    # length used before then happened to divide by 8.)
    pad = (-L) % C
    if pad:
        u = F.pad(u, (0, 0, 0, 0, 0, pad))
        beta, b = F.pad(beta, (0, 0, 0, pad)), F.pad(b, (0, 0, 0, pad))
        a = F.pad(a, (0, pad), value=1.0)
    N, R = (L + pad) // C, C * n_h
    uc, bc_ = u.reshape(B, N, R, d), beta.reshape(B, N, R)
    bb = b.reshape(B, N, C, d)
    rr = torch.arange(R, device=u.device)[:, None]
    jpos = (torch.arange(C, device=u.device) + 1) * n_h - 1
    amask = (jpos[None, :] < rr).to(u.dtype)                  # [R,C]: writes a row has seen
    rmask = (rr <= jpos[None, :]).to(u.dtype)                 # [R,C]: rows inside step j
    # v3.1 NUMERICAL FIX: the naive alpha = cumprod(a) then b/alpha overflows when a chunk stacks
    # strong writes (a small -> alpha ~ 1e-50). All PHYSICAL quantities are ratios
    # alpha_t/alpha_j <= 1, so work in log space centred on the chunk mean: every exponential is
    # then bounded by exp(C |log a_min| / 2) -- exp(37) at C=32 and the gate cap 0.9.
    la = torch.cumsum(torch.log(a.reshape(B, N, C).clamp_min(1e-6)), dim=-1)
    ref = la.mean(dim=-1, keepdim=True)
    # Two exps, not exp-then-reciprocal. The reciprocal form was tried and measured: it saves an
    # exp in forward and costs more in backward, where d(1/x) = -grad/x^2 is two muls against
    # exp's one. Net +64 mul per two steps. Kept as written.
    sc_in, sc_out = torch.exp(-(la - ref)), torch.exp(la - ref)       # 1/alpha_j, alpha_t
    sc0 = torch.exp(ref)[..., None]                                   # [B,N,1,1]
    Eb = bb * sc_in[..., None]
    rhs = (torch.einsum('bnrd,bnjd->bnrj', uc, Eb) * amask).sum(-1)
    G = torch.einsum('bnrd,bnsd->bnrs', uc, uc)
    # torch.tril, NOT a cached mask-multiply: swapping it for one was measured at +0.3%, in the
    # noise and with more ops. Caching a CONSTRUCTED constant is a win; replacing a fused op is not.
    Lmat = _tri('eye', R, u.device, u.dtype) + torch.tril(G * bc_[..., None, :], diagonal=-1)
    YP = torch.linalg.solve_triangular(Lmat, torch.cat([rhs[..., None], uc], -1), upper=False)
    y, P = YP[..., 0], YP[..., 1:]
    base = (torch.cumsum(Eb, dim=2)
            - torch.einsum('bnrd,bnrj->bnjd', uc, (bc_ * y)[..., None] * rmask)) * sc_out[..., None]
    ub = uc * bc_[..., None]
    s_last = sc_out[..., -1:] * sc0[..., 0]                            # [B,N,1]
    h, starts = h0, []
    for bl, sl, ubn, Pn in zip(base[:, :, -1].unbind(1), s_last.unbind(1), ub.unbind(1),
                               P.unbind(1)):                   # unbind: see _recall_chunk
        starts.append(h)
        # the last row of the chunk, as a function of its start state
        h = bl + sl * (h - torch.einsum('brd,br->bd', ubn, torch.einsum('brd,bd->br', Pn, h)))
    H0 = torch.stack(starts, 1)                                        # [B,N,d]
    yh = torch.einsum('bnrd,bnd->bnr', P, H0)[..., None] * rmask       # [B,N,R,C]
    hc = base + sc_out[..., None] * sc0 * (H0[:, :, None] - torch.einsum('bnrd,bnrj->bnjd',
                                                                          ub, yh))
    return hc.reshape(B, N * C, d)[:, :L]


def sequential_nl(h0, u, beta, a, b, kind='tanh', k=None):
    """h_t = phi(a_t T_t h_{t-1} + b_t) -- NONLINEAR in the state, so no DIRECT parallel scan exists.

    CORRECTED 2026-09-20. This docstring used to say flatly that no parallel scan exists, and that
    was the stated reason this path was treated as a dead end. It is false as an impossibility
    claim. Apple's ParaRNN (ICLR 2026 Oral, code at github.com/apple/ml-pararnn) trains nonlinear
    RNNs in parallel over sequence length by writing the whole sequence as one nonlinear system and
    applying NEWTON'S METHOD: each iteration linearises the recurrence through its Jacobians, and
    the linearised system has exactly the form of a linear SSM, so an ordinary parallel scan
    applies. It converges in about three iterations, for a reported 665x over sequential, and at 7B
    their ParaLSTM and ParaGRU reach perplexity 9.16 and 9.19 against a transformer's 9.55
    (Mamba2 8.62). So the 3.0x / 5.4x training cost quoted below is the cost of OUR
    implementation, not a property of nonlinear recurrence.

    Why this is the one structural change worth a separate path. Unrolling the linear recurrence
    gives h_T = sum_t (prod_{s>t} A_s) B_t x_t, so the state is always a LINEAR FUNCTIONAL of the
    past: a sketch, not a store. Sketching theory says such an object answers aggregate queries
    cheaply and point queries ('retrieve item i') only under sparsity or with O(n) decoding. Every
    escape this project has found is one of those two, which is not a coincidence.

    Making phi nonlinear breaks the unrolling and the state stops being a sketch. The cost is the
    parallel scan, measured on this code at 3.0x (ctx 128) and 5.4x (ctx 512) of training time --
    and NOTHING at inference, which is already sequential token by token.

    kind='tanh'  generic squashing.
    kind='topk'  keeps the k largest coordinates of the state, which is the sparsity that sketching
                 theory actually asks for rather than a generic nonlinearity.
    """
    B, L, n_h, d = u.shape
    s = h0
    outs = []
    for t in range(L):
        for i in range(n_h):
            ui = u[:, t, i, :]
            s = s - beta[:, t, i:i + 1] * (s * ui).sum(-1, keepdim=True) * ui
        s = a[:, t:t + 1] * s + b[:, t]
        if kind == 'tanh':
            s = torch.tanh(s)
        elif kind == 'topk':
            kk = min(k or d, d)
            thr = s.abs().topk(kk, dim=-1).values[..., -1:]
            s = s * (s.abs() >= thr).to(s.dtype)
        outs.append(s)
    return torch.stack(outs, 1)


def sequential(h0, u, beta, a, b):
    B, L, n_h, d = u.shape
    s = h0
    outs = []
    for t in range(L):
        for i in range(n_h):
            ui = u[:, t, i, :]
            s = s - beta[:, t, i:i + 1] * (s * ui).sum(-1, keepdim=True) * ui
        s = a[:, t:t + 1] * s + b[:, t]
        outs.append(s)
    return torch.stack(outs, 1)


# ------------------------------------------------------------ v3 block
def causal_conv(conv, x):
    """conv(x.transpose(1, 2))[..., :L].transpose(1, 2) for a depthwise causal Conv1d, as K shifted
    multiply-adds on [B, L, C] -- same parameters, same result. PyTorch's depthwise convolution
    backward was 15% of a CPU training step at the launch shape; this has no transposes and its
    backward is elementwise."""
    K, L = conv.kernel_size[0], x.shape[1]
    xp = F.pad(x, (0, 0, K - 1, 0))
    w = conv.weight[:, 0]                                     # [C, K]
    y = xp[:, K - 1:K - 1 + L] * w[:, K - 1]
    for i in range(K - 1):
        y = y + xp[:, i:i + L] * w[:, i]
    return y if conv.bias is None else y + conv.bias


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class SaryuV3Block(nn.Module):
    USE_KERNEL = True    # NaN-guard can flip this to the sequential path

    def __init__(self, d, nh=NH, H=NHH, timescales=False, write_scale=False, gate_w_scale=0.01,
                 freeze_gate_bias=False, gate_ceiling=False, chunk=CHUNK,
                 carve=None, bind_write=False, sig2=False, sig2_anti=False,
                 gate_cap=0.90, write_topk=None, state_nl=None, state_topk=None,
                 orth_axes=False, beta_init=math.pi, bind_n=1, bind_sign=False,
                 memory=False, mem_dk=None, mem_neg_eig=False, mem_chunk=None,
                 mem_decay=False, mem_decouple=False, mem_decay_channel=False,
                 mem_ogate=True, mem_alog=False, conv_init='default', mem_presence=False):
        """timescales / write_scale are OFF by default: the defaults are the trained configuration,
        so the released checkpoints load and reproduce exactly. They address the measured limit that
        the trained models stop using context at about 512 characters
        (evidence/results/effective_context.txt):

        timescales   every head starts at the same gate (g ~ 0.04, retention ~25 tokens). With this
                     on, the per-head gate biases are log-spaced so retention 1/g spans ~2 to
                     ~10,000 tokens -- heads with different clocks.
        write_scale  the write is g*c, so a head that wants to remember (g -> 0) also stops writing.
                     A learned per-head scale w makes the write (g*w)*c, so a long-memory head can
                     still write when it does write. The state stays bounded: the update is a convex
                     mix of h and w*c, so ||h_t|| <= max(||h_0||, max_s w||c_s||)."""
        super().__init__()
        assert d % H == 0
        self.d, self.nh, self.H, self.dh = d, nh, H, d // H
        # The kernel is exact for ANY chunk size, so this is purely a performance knob. The default
        # 8 is what the released checkpoints were trained with, which keeps their logits identical.
        # On a T4, fwd+bwd of one 25M layer at context 512 is 131 ms at 8 and 21 ms at 64
        # (evidence/results/kernel_profile.txt), so training should pass 32 or 64.
        self.chunk = chunk
        self.carve, self.bind_write = carve, bind_write
        self.gate_cap = gate_cap
        self.write_topk = write_topk
        self.state_nl, self.state_topk = state_nl, state_topk
        self.orth_axes = orth_axes
        self.beta_init = beta_init
        self.bind_n = bind_n
        if carve is not None:
            assert nh >= 1 + bind_n and 0 < carve < self.dh, (
                'carve needs nh >= 1 + bind_n and 0 < carve < d_h')
            t = torch.zeros(self.dh); t[:carve] = 1.0
            self.register_buffer('track_mask', t)
            self.register_buffer('mem_mask', 1.0 - t)
        self.ln = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, 4, padding=3, groups=d)      # depthwise causal
        self.v_proj = nn.Linear(d, nh * d, bias=False)           # reflections, per head
        self.b_proj = nn.Linear(d, nh * H, bias=True)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=2 ** -2.5)
        nn.init.zeros_(self.b_proj.weight)
        # beta = 1 - cos(bias). The default bias = pi gives beta = 2: a PURE REFLECTION, which is
        # orthogonal and norm-preserving, so the transport never removes anything from the state.
        # beta = 1 gives I - u u^T, a PROJECTION that deletes the u component -- and that is exactly
        # the delta rule's erase term S(I - beta k k^T). The delta rule is already inside this
        # operator family; the model simply never goes there. Measured on the 25M checkpoint
        # (trained_geometry.txt): beta median 2.000, min 1.947, and the fraction within 0.2 of the
        # singular point beta = 1 is 0.000 in every layer. Training starts at 2 and stays, plausibly
        # because beta = 1 is where the map is rank-deficient and destroys information, so the
        # gradient treats it as a repeller. beta_init exposes the other regime.
        nn.init.constant_(self.b_proj.bias, beta_init)
        self.g_proj = nn.Linear(d, H)                            # PER-HEAD scalar cos gate
        nn.init.constant_(self.g_proj.bias, 0.4)
        gh = torch.logspace(math.log10(0.5), math.log10(1e-4), H)   # the per-head timescale ladder
        if timescales:                       # g = (1-cos phi)/2, so phi = arccos(1-2g)
            with torch.no_grad():
                self.g_proj.bias.copy_(torch.arccos(1.0 - 2.0 * gh))
                # The ladder lives in the bias, and the default input term erases it: at width 144
                # the rows of g_proj.weight have norm ~0.8, swinging the gate by ~+-0.6 radians
                # against a 0.03-radian bias for the long-memory head, so every head ended up
                # retaining 2-4 tokens (evidence/results/gate_timescales.txt). Shrinking the input
                # term lets each head start at its own timescale and learn to modulate around it.
                self.g_proj.weight.mul_(gate_w_scale)
        # A HARD per-head ceiling on the gate. Initialising the ladder (attempt 2) and freezing it
        # (attempt 3) both failed: training moved the bias, then grew the input weights instead, so
        # every head ended at 2-3 tokens of retention either way. With this on, head h can never
        # exceed g_h, so its retention can only be LONGER than the ladder -- the model cannot route
        # around it. If the effective context still stops at ~256, long memory is useless to the
        # model on this task and the gate is not the thing to fix.
        self.register_buffer('g_max', gh.clone() if gate_ceiling else None)
        if freeze_gate_bias:
            # attempt 2 gave heads retentions of 2 to 11,011 tokens and training collapsed every one
            # of them to 2-3 within 1000 steps (evidence/results/gate_timescales.txt). Freezing the
            # bias leaves only the input term learnable, so the ladder cannot be destroyed: if the
            # effective context STILL stops at ~256, the write rule is the constraint, not the gate.
            self.g_proj.bias.requires_grad_(False)
        # softplus(0.5413) = 1.0, so the write starts exactly as it does without this option
        self.w_raw = nn.Parameter(torch.full((H,), 0.5413)) if write_scale else None
        self.c_proj = nn.Linear(d, d)
        # LEVEL-2 TERM. The state above is level 1 of a path signature -- a gated, transported sum
        # of writes -- and the tensor order of a state bounds the order of interaction it can hold,
        # so a level-1 state cannot represent an ordered PAIR (docs/memory_geometry.md, addendum).
        # This adds the second iterated integral per head, A_t = alpha_t A_{t-1} + p_t k_t^T, read
        # by contraction r_t = A_t q_t. Chen's identity makes signature accumulation associative,
        # so this keeps an exact chunk-parallel form; the quadratic form used in forward() is
        # mathematically identical and is simply faster at the lengths we test.
        # MATRIX MEMORY. A parallel path alongside the transport, wired exactly like the level-2
        # term below: its own projections, its own output matrix, zero-initialised so that turning
        # it on is a no-op at step 0 and the existing level-1 path is untouched.
        #
        # WHY BESIDE THE TRANSPORT AND NOT INSTEAD OF IT. Unrolling the recurrence gives
        #     h_T = a_T T_T [ sum_t M_{t->T-1} b_t ] + b_T
        # so the query's transport is a COMMON FACTOR over everything stored: it reorients all the
        # items together and cannot select one out of a sum. That is a statement about the READ.
        # The transport itself is what this project's group-theoretic results are about and state
        # tracking never had a problem with it, so it stays and the memory is added beside it.
        #
        # THE MEMORY IS THE VERIFIED DESIGN, NOT A NEW ONE. Component for component this is
        # evidence/delta_reference.py, matched against fla/layers/delta_net.py, which solves
        # 4-pair MQAR at 1.000 on three seeds (runs/dref-*). An earlier cell in this repo omitted
        # five of those components and scored 0.164, and the results file built on it is retracted
        # -- evidence/CLAIMS.md #25 and #26. Nothing is taken from experimental/memory/, whose
        # design choices rest on constructions; this project's own standing conclusion is that
        # constructions here verify mathematics and do not predict trainability.
        self.memory = memory
        if memory:
            self.mem_dk = mem_dk or self.dh
            inner = self.H * self.mem_dk
            self.mk_proj = nn.Linear(d, inner, bias=False)
            self.mv_proj = nn.Linear(d, inner, bias=False)
            self.mq_proj = nn.Linear(d, inner, bias=False)
            self.mk_conv = nn.Conv1d(inner, inner, 4, groups=inner, padding=3)
            self.mv_conv = nn.Conv1d(inner, inner, 4, groups=inner, padding=3)
            self.mq_conv = nn.Conv1d(inner, inner, 4, groups=inner, padding=3)
            self.mb_proj = nn.Linear(d, self.H)
            # DECAY. Our memory was plain DeltaNet -- S <- S + b(v - Sk)k^T, with no forget term at
            # all. GATED DeltaNet is S <- a*S(I - b k k^T) + b v k^T, and that gating is what the
            # whole family is named for. Initialised at sigmoid(4.0) ~ 0.982, a retention of about
            # 55 steps, so switching it on does not begin by erasing the memory.
            # CHANNEL-WISE DECAY gives every key dimension its own forgetting rate, which is
            # what KDA (Kimi Linear, arXiv 2510.26692) adds over Gated DeltaNet's head-wise
            # scalar, and what GLA adds over Mamba2's. The field went scalar -> vector ->
            # diagonal; a head-wise gate is the coarsest rung.
            mout = self.H * (self.mem_dk if mem_decay_channel else 1)
            self.ma_proj = nn.Linear(d, mout) if mem_decay else None
            # A_log PARAMETERISATION of the same gate, after Qwen3-Next and Kimi Linear:
            #     alpha = exp(g),  g = -exp(A_log) * softplus(ma_proj(z) + dt_bias)
            # with A_log randomised PER HEAD, so the heads start at DIFFERENT timescales. The
            # sigmoid form above starts every head at the same alpha ~ 0.982; this project tried
            # three times to install a timescale ladder by hand and training collapsed it every
            # time (results/gate_timescales.txt). Qwen and Kimi do not install one; they
            # initialise one, and pair it with the output gate below. Measured on the surrogate
            # (results/delta_gate_decay.txt): this alone 0.3822 vs base 0.3816 -- nothing; with
            # the output gate 0.2280 -- the two are halves of one control system.
            # Kimi's init: A_log = log(U(1,16)) per head, dt_bias = inverse-softplus of a
            # log-uniform U(1e-3, 1e-1). (Qwen's differs: log(U(0.01,16)) and dt_bias = 1.)
            # dt_bias takes ma_proj's output shape so the channel-wise decay keeps its own bias
            # per key channel; the surrogate measured only the head-wise form.
            self.mem_alog = mem_alog
            if mem_decay and mem_alog:
                self.A_log = nn.Parameter(torch.log(torch.empty(self.H).uniform_(1.0, 16.0)))
                dt = torch.empty(mout).uniform_(math.log(1e-3), math.log(1e-1)).exp()
                self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
            else:
                self.A_log = self.dt_bias = None
            if mem_decay:
                nn.init.zeros_(self.ma_proj.weight)
                # THE SAME CONSTANT MEANS OPPOSITE THINGS in the two parameterisations. Under the
                # sigmoid, +4.0 is alpha ~ 0.982, barely forgetting. Under softplus it would be
                # softplus(4 + dt_bias) ~ 0.2-1.7 in place of 1e-3-1e-1, g down to -27, alpha
                # ~ 0.05: the memory would be dead at init. So the bias is chosen HERE, at the
                # one place it is set; anything written to it above this line is overwritten.
                nn.init.constant_(self.ma_proj.bias, 0.0 if mem_alog else 4.0)
            # DECOUPLED ERASE AND WRITE, after Gated DeltaNet-2 (arXiv 2605.22791 -- already in
            # refs.bib and never used). A single beta controls both how much of the old value is
            # erased and how much of the new one is written; there is no reason those are tied.
            self.mbw_proj = nn.Linear(d, self.H) if mem_decouple else None
            self.mnorm = RMSNorm(self.mem_dk)
            # OUTPUT GATE, after Qwen3NextRMSNormGated and KimiLinearRMSNormGated. Both shipped
            # implementations of this family gate the delta-rule output before the output
            # projection; ours did not, which is the same class of omission as the cell_shootout
            # retraction (it lacked the per-head RMSNorm before the output projection -- we added
            # that half and not this one).
            #
            # ORDER IS NORM -> WEIGHT -> GATE, and it is not a detail. Qwen's source carries the
            # comment "Norm before gate". Measured on the attention-mimicry surrogate
            # (results/delta_gate_decay.txt): gate-then-norm scores 1.035, WORSE than a fitted
            # linear map's 0.83 and therefore worse than not having the layer; norm-then-gate
            # scores 0.334 against a baseline of 0.382. Same parameters, same component.
            self.mz_proj = nn.Linear(d, inner, bias=False) if mem_ogate else None
            self.mem_ogate = mem_ogate
            self.m_out = nn.Linear(inner, d, bias=False)
            nn.init.zeros_(self.m_out.weight)     # no-op at init, as r_out is below
            # PRESENCE (after Navya-Nyaya's abhava: an absence is a fact with a subject, not a
            # zero). The read is RMS-normalised per head before it is used, and that normalisation
            # erases the one thing that says whether anything was stored under the query: a key
            # never written reads ~0, which the norm scales up to a unit-size vector of noise,
            # indistinguishable from a real recall. With this on, the log of each head's read
            # magnitude BEFORE the norm reaches the output through its own zero-initialised
            # projection, so turning it on is a no-op at step 0.
            self.mem_presence = mem_presence
            self.m_pres = nn.Linear(self.H, d, bias=False) if mem_presence else None
            if mem_presence:
                nn.init.zeros_(self.m_pres.weight)
            self.mem_neg_eig = mem_neg_eig
            self.mem_decay, self.mem_decouple = mem_decay, mem_decouple
            self.mem_decay_channel = mem_decay_channel
            # A SEPARATE CHUNK IS AVAILABLE AND BUYS NOTHING MEASURED. The reasoning for adding
            # it was that this kernel's per-chunk cost is a C x C triangular solve, growing
            # quadratically where the level-1 kernel's does not, so the two should want different
            # sizes. Swept over chunk x mem_chunk in {16,32} x {8,16,32}, the optimum is at the
            # SAME value both times -- 16/16 at L=128 (190 ms) and 32/32 at L=512 (898 ms). The
            # knob is kept because it costs nothing and larger models may separate, but no
            # measurement here supports setting it apart, and the reasoning that motivated it did
            # not survive being tested. Adding the memory does move the shared optimum down from
            # the level-1-only figure of 32-64 (results/kernel_profile.txt) to 16-32.
            self.mem_chunk = mem_chunk or chunk
            self.mem_log_floor = ALOG_FLOOR if mem_alog else math.log(ALPHA_FLOOR)
            if mem_decay:
                # a defaulted chunk is halved into range; an explicit one that overflows is an error
                while mem_chunk is None and self.mem_chunk * -self.mem_log_floor > MAX_LOG_SPREAD:
                    self.mem_chunk //= 2
                if self.mem_chunk * -self.mem_log_floor > MAX_LOG_SPREAD:
                    raise ValueError(f'mem_chunk {self.mem_chunk} x log floor '
                                     f'{self.mem_log_floor} overflows float32; see MAX_LOG_SPREAD')

        self.sig2, self.sig2_anti = sig2, sig2_anti
        if sig2:
            self.k_proj = nn.Linear(d, d, bias=False)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.p_proj = nn.Linear(d, d, bias=False)
            self.r_out = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.r_out.weight)      # starts as a no-op, so the level-1 path is intact
            # Its OWN decay, per head, input-independent. The level-1 gate must move fast to track;
            # memory must not. Sharing one gate is what capped the carve experiment at gap 64
            # (evidence/results/carve_test.txt). sigmoid(5) = 0.993, about 150 tokens of retention.
            self.sig_decay = nn.Parameter(torch.full((H,), 5.0))
        self.hnorm = RMSNorm(self.dh)
        self.og = nn.Linear(d, d)                                # silu output gate
        self.out = nn.Linear(d, d)
        self.h0 = nn.Parameter(torch.randn(H, self.dh) * 0.3)
        # SIGN BINDING. One shared projection produces a +-1 vector used to bind the write and to
        # unbind at the read. The point of +-1 over the existing silu output gate is that it is an
        # INVOLUTION: s * (s * c) = c exactly, so a query that reproduces the key's sign vector
        # inverts the binding with no residue. A continuous gate cannot do that at any setting.
        #
        # Cost is O(d) -- signed diagonal matrices, together with permutations, form the
        # hyperoctahedral group B_d, which is the subgroup of O(d) whose elements apply in O(d)
        # rather than O(d^2). Measured against circular convolution at matched width it has the
        # same capacity (d=512: 1.000/1.000/0.958/0.655 at n=8/16/32/64) for a tenth of the time
        # (10.2 vs 122.6 us per bind).
        self.bind_sign = bind_sign
        self.s_proj = nn.Linear(d, d, bias=False) if bind_sign else None
        if bind_sign:
            nn.init.normal_(self.s_proj.weight, std=d ** -0.5)
        # SHORT-CONV INIT. PyTorch's default for a depthwise kernel of 4 has fan-in 4, so weights
        # have std ~0.29 and the bias is uniform in +-0.5. Qwen3-Next, Kimi Linear and FLA all
        # initialise every Conv1d at N(0, 0.02) with no bias (conv_bias=False; _init_weights).
        # 'normal' does that, keeping the bias parameter at zero so checkpoints keep their keys.
        if conv_init == 'normal':
            convs = [self.conv] + ([self.mk_conv, self.mv_conv, self.mq_conv] if memory else [])
            for c in convs:
                nn.init.normal_(c.weight, std=0.02)
                nn.init.zeros_(c.bias)
        elif conv_init != 'default':
            raise ValueError(f'conv_init must be default or normal, not {conv_init!r}')

    def _sign(self, z):
        """Straight-through sign: +-1 forward, identity gradient."""
        x = self.s_proj(z)
        return x + (torch.sign(x) - x).detach()

    def mix(self, z, ve=None, gate_lb=None, dur=None):
        """returns u [B,L,H,nh,dh], beta [B,L,H,nh], a [B,L,H], b [B,L,H,dh]"""
        B, L, _ = z.shape
        u = F.normalize(self.v_proj(z).view(B, L, self.H, self.nh, self.dh), dim=-1)
        if self.orth_axes and self.nh > 1:
            # A product of nh Householders is its own inverse ONLY if the axes are mutually
            # orthogonal. v_proj normalises each axis and never orthogonalises them against each
            # other, so T is not an involution and no self-inverse exists to apply at read time.
            # Measured ||(prod H)^2 - I||: 0.259 at nh=2, 0.655 at nh=4, 1.065 at nh=8 for random
            # axes, and exactly 0 for orthogonal ones at every nh.
            #
            # This predicts the flat nh sweep (nh_ratio.txt). Raising nh does two opposing things:
            # it pushes T away from the identity, which is the decorrelation the trace law is about,
            # and simultaneously away from being its own inverse. The two cancel, which is why the
            # constructed ceiling moves 0.347 -> 0.973 while trained accuracy sits at 0.32. Note the
            # hand-built solutions in expressivity.txt used QR axes, so they were exact involutions
            # while every trained model's axes were not.
            #
            # Modified Gram-Schmidt over the nh axes within each head; differentiable.
            cols = []
            for i in range(self.nh):
                v = u[..., i, :]
                for w in cols:
                    v = v - (v * w).sum(-1, keepdim=True) * w
                cols.append(F.normalize(v, dim=-1, eps=1e-6))
            u = torch.stack(cols, dim=-2)
        beta = 1.0 - torch.cos(self.b_proj(z).view(B, L, self.H, self.nh))
        bind = None
        if self.carve is not None:
            # Split each head: the first `carve` dimensions TRACK, the rest REMEMBER.
            # Reflection 0 is the transport, confined to the tracking dimensions, so it acts as
            # the identity on the memory dimensions -- the holonomy reduces and the memory
            # subspace is never scrambled (docs/memory_geometry.md 2.1,
            # evidence/results/memory_mechanisms.txt).
            # Reflection 1 is confined to the memory dimensions and is made INERT as a transport
            # (beta = 0), because its job is to bind the write instead. Parameter count is
            # unchanged and the kernel never sees the difference.
            # bind_n BINDING AXES, not one. A single reflection is worth nothing: measured by
            # construction at dh=128, a key-bound write scores 0.328 at four pairs with one axis
            # and 0.980 with dh/4 of them, against 0.250 chance (evidence/results/write_operator.txt).
            # bind_write shipped with u[..., 1, :] hardcoded, so it bound with exactly one axis and
            # could not have worked at any learning rate -- which is what the three carve+bind runs
            # measured. They are not evidence against key-bound writes.
            # The binding axes are masked into the memory subspace and then orthogonalised AGAINST
            # EACH OTHER there, because masking destroys any orthogonality established earlier and a
            # product of Householders inverts itself only if its axes are mutually orthogonal.
            nb = min(self.bind_n, self.nh - 1)
            ut = F.normalize(u[..., 0, :] * self.track_mask + 1e-8, dim=-1)
            cols = []
            for i in range(1, 1 + nb):
                v = u[..., i, :] * self.mem_mask
                for w in cols:
                    v = v - (v * w).sum(-1, keepdim=True) * w
                cols.append(F.normalize(v + 1e-8, dim=-1))
            bind = (torch.stack(cols, dim=-2), beta[..., 1:1 + nb])
            u = torch.stack([ut] + cols + [u[..., i, :] for i in range(1 + nb, self.nh)], dim=-2)
            beta = torch.stack([beta[..., 0]]
                               + [torch.zeros_like(beta[..., i]) for i in range(1, 1 + nb)]
                               + [beta[..., i] for i in range(1 + nb, self.nh)], dim=-1)
        # The cap is an alpha-underflow guard for the kernel's log-space rescaling. It is also,
        # by Krohn-Rhodes (krohn1965), the thing that removes the architecture's only FLIP-FLOP:
        # g = 1 is the constant map h_t = c_t, and every finite transformation monoid divides an
        # iterated wreath product of flip-flops and prime GROUPS. Reflections supply the groups;
        # a gate that can never reach 1 supplies no flip-flop. Exposed so that can be tested.
        g = ((1.0 - torch.cos(self.g_proj(z))) / 2.0).clamp(max=self.gate_cap)
        if self.g_max is not None:
            g = torch.minimum(g, self.g_max)          # per-head ceiling: retention can only grow
        if gate_lb is not None:
            # HGRN-STYLE LOWER BOUND ON THE FORGET GATE, differentiable everywhere.
            # HGRN (Qin et al., NeurIPS 2023) bounds the FORGET gate from below by a learnable,
            # per-layer value that increases monotonically with depth, so lower layers model
            # short-term structure and upper layers long. Our gate is a WRITE gate -- the forget
            # gate is f = 1 - g -- so the equivalent is bounding g from ABOVE:
            #     g <- (1 - lb) * g     =>     f = 1 - g >= lb
            # It is MULTIPLICATIVE, so the gradient reaches g at every value of the bound. That is
            # the whole difference from this project's three previous attempts, all of which
            # enforced the bound by clamping: torch.minimum has ZERO gradient wherever it binds, so
            # the constraint stops teaching the moment it applies, and training routed around it
            # every time (gate_timescales.txt). See results/literature_gate_lower_bound.txt.
            # The bound is PER HEAD, not per channel, because a scalar-per-head gate is what makes
            # the exact chunk kernel possible; a per-dimension gate breaks it.
            g = g * (1.0 - gate_lb)
        cz = self.c_proj(z)
        if ve is not None:                      # value embeds into the write
            cz = cz + ve
        c = cz.view(B, L, self.H, self.dh)
        if bind is not None and self.bind_write:
            # Bind the incoming content inside the memory subspace: the write becomes a reflection
            # of c about the token's memory direction, so the pair is stored bound rather than
            # superposed raw. This is the only multiplicative (key x value) interaction in the
            # layer; without it the write is linear in z and cannot associate anything.
            # Apply ALL bind_n reflections, so the binding operator is a product far from the
            # identity rather than a rank-one nudge.
            ums, bb = bind
            for i in range(ums.shape[-2]):
                ui = ums[..., i, :]
                c = c - bb[..., i:i + 1] * (c * ui).sum(-1, keepdim=True) * ui
        if self.write_topk is not None:
            # The read is DIAGONAL: forward() computes out(s * silu(og(z))), an elementwise
            # product of the state with a query-dependent vector. A per-coordinate reweighting can
            # only separate items whose writes occupy DIFFERENT coordinates. Measured on the 25M
            # checkpoint (evidence/results/trained_geometry.txt): the write c has effective support
            # ~30 of dh=93 while the output gate selects ~11, so every item contributes to every
            # coordinate the gate looks at and capacity is about dh/support ~ 3 -- which is where
            # the binding cliff sits. Masking the write to its top-k coordinates makes the codes
            # closer to disjoint. Straight-through so the gradient still reaches the masked units.
            k = min(self.write_topk, self.dh)
            thr = c.abs().topk(k, dim=-1).values[..., -1:]
            c = c * (c.abs() >= thr).to(c.dtype)
        if self.bind_sign:
            c = self._sign(z).view(B, L, self.H, self.dh) * c      # bind by the token's sign vector
        gw = g if self.w_raw is None else g * F.softplus(self.w_raw).clamp(max=4.0)
        if dur is not None:
            # MATRA CLOCK (after Pingala's prosody, which measures length in matras -- a light
            # syllable 1, a heavy one 2 -- not in syllables). A token that stands for m units of
            # text keeps (1-g)^m of the state instead of (1-g), and writes in proportion to what
            # it forgot, so the update is still a convex mix; the state forgets per unit of
            # CONTENT rather than per token. dur = 1 everywhere is exactly the model above.
            m_ = dur[..., None].to(g.dtype)                              # [B,L,1] -> per head
            keep = (1.0 - g) ** m_
            scale = torch.where(g > 1e-6, (1.0 - keep) / g.clamp_min(1e-6), m_.expand_as(g))
            return u, beta, keep, (gw * scale)[..., None] * c
        return u, beta, 1.0 - g, gw[..., None] * c

    def forward(self, x, ve=None, gate_lb=None, dur=None, keep=None):
        # keep [B, L] (1 = real token, 0 = padding): a padded step HOLDS the state (no reflection,
        # no decay, no write) and contributes nothing to the convolution, so padding in the middle
        # of a sequence is invisible to the recurrence. None = every step is real (the default).
        B, L, _ = x.shape
        z = self.ln(x)
        if keep is not None:
            m = keep.to(z.dtype)
            z = z * m[..., None]
        z = causal_conv(self.conv, z)
        u, beta, a, b = self.mix(z, ve, gate_lb, dur)
        if keep is not None:
            beta = beta * m[..., None, None]
            a = a * m[..., None] + (1 - m[..., None])
            b = b * m[..., None, None]
        # fold heads into batch for the kernel
        uf = u.permute(0, 2, 1, 3, 4).reshape(B * self.H, L, self.nh, self.dh)
        bf_ = beta.permute(0, 2, 1, 3).reshape(B * self.H, L, self.nh)
        af = a.permute(0, 2, 1).reshape(B * self.H, L)
        bbf = b.permute(0, 2, 1, 3).reshape(B * self.H, L, self.dh)
        h0 = self.h0[None].expand(B, self.H, self.dh).reshape(B * self.H, self.dh)
        if self.state_nl is not None:
            # A nonlinear state has no parallel scan -- see sequential_nl's docstring.
            s = sequential_nl(h0, uf, bf_, af, bbf, self.state_nl, self.state_topk)
        else:
            s = (chunkwise(h0, uf, bf_, af, bbf, self.chunk) if SaryuV3Block.USE_KERNEL
                 else sequential(h0, uf, bf_, af, bbf))
        s = s.view(B, self.H, L, self.dh).permute(0, 2, 1, 3)
        s = self.hnorm(s).reshape(B, L, self.d)
        if self.bind_sign:
            s = s * self._sign(z)          # same map, so the binding inverts exactly
        y = self.out(s * F.silu(self.og(z)))
        if self.memory:
            y = y + self.m_out(self.recall(z))
            if self.mem_presence:
                y = y + self.m_pres(self._presence)
        return y + self.r_out(self.level2(z)) if self.sig2 else y

    @staticmethod
    def _recall_chunk(q, k, v, beta, betaw, alpha, chunk):
        """Chunk-parallel delta rule. EXACT -- the same recurrence, not an approximation.

        A staticmethod because it touches no instance state -- verified, not assumed. That makes
        it reusable outside a block, which is what an attention-layer surrogate needs: distilling
        a softmax transformer into this recurrence means running the delta rule on projections
        that belong to somebody else's model. `self._recall_chunk(...)` still resolves, so every
        existing call site and test is unchanged.

        The sequential form is u_i = beta_i (v_i - S_{i-1} k_i), S_C = S_0 + sum_i u_i k_i^T.
        Expanding S_{i-1} k_i = S_0 k_i + sum_{j<i} u_j (k_j . k_i) turns the chunk into ONE unit
        lower-triangular system in the pseudo-values u:

            (I + diag(beta) tril(K K^T, -1)) U = diag(beta) (V - K S_0^T)
            O  = Q S_0^T + tril(Q K^T, 0) U
            S' = S_0 + U^T K

        The matrix is unit lower triangular by construction (the strict tril has zero diagonal),
        so this is a substitution and never an inverse -- the same property the level-1 kernel
        above relies on. Cost per chunk is O(C^2 d) instead of O(C d^2) sequential steps, and the
        whole chunk is one batched solve.

        Reference: Yang et al. 2024, Parallelizing Linear Transformers with the Delta Rule over
        Sequence Length, arXiv 2406.06484."""
        B, L, H, dk = k.shape
        pad = (-L) % chunk
        if pad:
            q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, v))
            beta = F.pad(beta, (0, 0, 0, pad))
            betaw = F.pad(betaw, (0, 0, 0, pad))
            alpha = F.pad(alpha, (0, 0, 0, 0, 0, pad), value=1.0)   # [B,L,H,dk]
        N = (L + pad) // chunk
        # [B, H, N, C, d]
        q, k, v = (x.view(B, N, chunk, H, dk).permute(0, 3, 1, 2, 4) for x in (q, k, v))
        bt = beta.view(B, N, chunk, H).permute(0, 3, 1, 2)                     # [B,H,N,C]
        bw = betaw.view(B, N, chunk, H).permute(0, 3, 1, 2)
        # Cumulative decay WITHIN the chunk, per key channel, in log space.
        #     A_t = prod_{s<=t} alpha_s    (a VECTOR over dk, not a scalar)
        # The derivation needs k~_j = k_j / A_j and k^_t = A_t * k_t, whose Gram is the
        # decay-weighted G = K^ K~^T -- still one matmul, not a [C,C,dk] tensor. Each factor
        # over/underflows on its own, so both are centred on the chunk's mean log-decay. The
        # centring CANCELS inside G and does NOT cancel in the S_0 terms, which is why exp(ref)
        # is reapplied there explicitly.
        la = torch.cumsum(torch.log(alpha.view(B, N, chunk, H, dk).permute(0, 3, 1, 2, 4)
                                    .clamp_min(1e-6)), dim=-2)                 # [B,H,N,C,dk]
        eye = _tri('eye', chunk, k.device, k.dtype)
        strict = _tri('strict', chunk, k.device, k.dtype)
        incl = _tri('incl', chunk, k.device, k.dtype)
        # EVERYTHING THAT DOES NOT TOUCH THE STATE, FOR ALL CHUNKS AT ONCE. [B,H,N,C,...]
        ref = la.mean(dim=-2, keepdim=True)                     # [B,H,N,1,dk], per key channel
        up, dn = torch.exp(la - ref), torch.exp(-(la - ref))
        eref = torch.exp(ref)
        # CENTRED factors, used only where the centring cancels; and FULL factors, used where
        # it does not. G and QK contract over dk, and inside that sum eref[c] * (1/eref[c])
        # cancels CHANNEL BY CHANNEL -- so the centred forms are exact there. Anything that
        # contracts S against k or q does NOT cancel, and needs the full k^ = A*k, q^ = A*q.
        # Applying eref AFTER those contractions was the bug an independent-reference test
        # caught; the zero-init of ma_proj had made alpha constant across dk, so the
        # chunk-vs-sequential check never exercised a genuinely per-channel decay.
        kh, kt_, qh = k * up, k * dn, q * up                    # centred k^, k~, q^
        kh_f, kt_f, qh_f = kh * eref, kt_ / eref, qh * eref     # full k^, k~, q^
        G = torch.einsum('bhnck,bhndk->bhncd', kh, kt_) * strict
        M = eye + bt[..., None] * G                                            # unit lower tri
        QK = torch.einsum('bhnck,bhndk->bhncd', qh, kt_) * incl
        # The solve is LINEAR in the state: M U = bw V - b (K^ S^T) splits into
        #     U = U0 - W S^T,   U0 = M^-1 (bw V),   W = M^-1 (b K^)
        # and neither U0 nor W depends on S, so one batched solve covers every chunk and the
        # sequential loop below is two matmuls per chunk -- no solve, no exp. (The per-chunk
        # solve this replaced was a third of the forward pass at the launch shape.)
        UW = torch.linalg.solve_triangular(
            M, torch.cat([bw[..., None] * v, bt[..., None] * kh_f], -1),
            upper=False, unitriangular=True)
        U0, W = UW[..., :dk], UW[..., dk:]
        decay = torch.exp(la[..., -1, :])[..., None, :]         # [B,H,N,1,dk]
        S = torch.zeros(B, H, dk, dk, device=k.device, dtype=k.dtype)
        Us, Ss = [], []
        # unbind, not x[:, :, n]: each slice's backward allocates a zeroed full-size gradient,
        # which was ~17% of a CPU step as fill_/copy_. unbind's backward is one stack.
        for u0, w, kt, dec in zip(U0.unbind(2), W.unbind(2), kt_f.unbind(2), decay.unbind(2)):
            Ss.append(S)                                        # the state entering the chunk
            U = u0 - torch.einsum('bhvk,bhck->bhcv', S, w)
            Us.append(U)
            S = (S + torch.einsum('bhcv,bhck->bhvk', U, kt)) * dec
        S0, U = torch.stack(Ss, 2), torch.stack(Us, 2)
        o = (torch.einsum('bhnvk,bhnck->bhncv', S0, qh_f)
             + torch.einsum('bhncd,bhndv->bhncv', QK, U))
        o = o.permute(0, 2, 3, 1, 4).reshape(B, N * chunk, H, dk)
        return o[:, :L]

    def _mconv(self, conv, v, L):
        return causal_conv(conv, v)

    def recall(self, z):
        """S_t = S_{t-1}(I - b k k^T) + b v k^T per head; read o_t = S_t q_t.

        The erase is RANK ONE and targeted: it removes only the k direction, so an item whose key
        is orthogonal to k survives untouched. That is what separates this from the transport
        above, which rotates the entire state on every token, and it is why this path can hold
        several facts where the transport cannot reliably hold three.

        Evaluated chunk-parallel by default and sequentially when SaryuV3Block.USE_KERNEL is
        False, exactly as the level-1 path above. The two agree to float precision and tests/
        checks that, so the switch is a speed choice and never a semantic one."""
        B, L, _ = z.shape
        H, dk = self.H, self.mem_dk
        q = F.silu(self._mconv(self.mq_conv, self.mq_proj(z), L)).view(B, L, H, dk)
        k = F.silu(self._mconv(self.mk_conv, self.mk_proj(z), L)).view(B, L, H, dk)
        v = F.silu(self._mconv(self.mv_conv, self.mv_proj(z), L)).view(B, L, H, dk)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.mb_proj(z))                       # [B,L,H]  erase strength
        if self.mem_neg_eig:
            beta = beta * 2.0     # the eigenvalue 1-b along k goes negative; see delta_reference
        # write strength: tied to the erase unless decoupling is on (Gated DeltaNet-2)
        betaw = torch.sigmoid(self.mbw_proj(z)) if self.mem_decouple else beta
        # decay: 1 means no forgetting, which makes mem_decay=False exactly the old recurrence
        if self.mem_decay:
            # FLOORED, and this is a property of the recurrence rather than of one evaluation of
            # it. The chunk algorithm needs k~ = k/A and k^ = A*k, so it spends the full dynamic
            # range of the cumulative decay: an unfloored per-channel alpha reaching ~0 gives a
            # within-chunk log spread near -35, i.e. 1e15, which leaves about one significant
            # digit even in float64. Measured 3e-6 against an independent reference while the
            # sequential path was exact -- a conditioning limit, not a bug.
            # Flooring at exp(-1) bounds the spread at exp(C) and costs nothing anyone wants:
            # alpha = 0.368 already multiplies the state by 1/e every single token.
            # The floor must live HERE, not in the kernel, or the two paths stop agreeing.
            if self.mem_alog:
                # g in at least float32 whatever the compute dtype (both shipped models upcast
                # here; a half-precision softplus of a tiny dt_bias loses the timescale), then
                # a clamp on log-alpha at ALOG_FLOOR = -3, the value the surrogate measured (the
                # field uses -5, which this kernel reaches only at chunk <= 16; see MAX_LOG_SPREAD).
                ft = torch.promote_types(z.dtype, torch.float32)
                a = self.ma_proj(z).to(ft).view(B, L, H, -1) + self.dt_bias.to(ft).view(H, -1)
                g = -self.A_log.to(ft).exp()[:, None] * F.softplus(a)
                alpha = torch.exp(g.clamp(min=self.mem_log_floor)).to(z.dtype)
                alpha = alpha.reshape(B, L, -1)
            else:
                alpha = ALPHA_FLOOR + (1.0 - ALPHA_FLOOR) * torch.sigmoid(self.ma_proj(z))
            alpha = (alpha.view(B, L, H, dk) if self.mem_decay_channel
                     else alpha[..., None].expand(B, L, H, dk))
        else:
            alpha = torch.ones(B, L, H, dk, device=z.device, dtype=z.dtype)
        if SaryuV3Block.USE_KERNEL:
            o = self._recall_chunk(q, k, v, beta, betaw, alpha, self.mem_chunk)
        else:
            S = torch.zeros(B, H, dk, dk, device=z.device, dtype=z.dtype)
            outs = []
            for t in range(L):
                kt, vt, qt = k[:, t], v[:, t], q[:, t]
                be = beta[:, t][..., None]
                bw = betaw[:, t][..., None]
                at = alpha[:, t][..., None, :]             # [B,H,1,dk], per KEY channel
                S = S * at                                  # decay, then the delta update
                Sk = torch.einsum('bhvk,bhk->bhv', S, kt)
                S = S + torch.einsum('bhv,bhk->bhvk', bw * vt - be * Sk, kt)
                outs.append(torch.einsum('bhvk,bhk->bhv', S, qt))
            o = torch.stack(outs, 1)
        if self.mem_presence:                               # how much the query found, pre-norm
            self._presence = torch.log(o.norm(dim=-1) + 1e-6)          # [B,L,H]
        o = self.mnorm(o)                                   # normalise, then the learned weight
        if self.mz_proj is not None:
            o = o * F.silu(self.mz_proj(z).view(B, L, H, dk))    # ... and only then the gate
        return o.reshape(B, L, H * dk)

    def level2(self, z):
        """The second iterated integral, per head: A_t = alpha A_{t-1} + p_t k_t^T, read A_t q_t.

        Written here in the equivalent quadratic form, which is exact and faster at the lengths
        tested; the point of Chen's identity is that the recurrent and chunk-parallel forms exist
        and agree, not that this particular expansion is the only way to evaluate it."""
        B, L, _ = z.shape
        H, dh = self.H, self.dh
        k = F.normalize(self.k_proj(z).view(B, L, H, dh), dim=-1)
        q = F.normalize(self.q_proj(z).view(B, L, H, dh), dim=-1)
        p = self.p_proj(z).view(B, L, H, dh)
        alpha = torch.sigmoid(self.sig_decay)                       # [H]
        t = torch.arange(L, device=z.device)
        dt = (t[:, None] - t[None, :]).clamp(min=0).to(z.dtype)     # t - s
        w = torch.exp(torch.log(alpha + 1e-8)[:, None, None] * dt[None])
        w = w * (t[None, :] <= t[:, None]).to(z.dtype)[None]        # causal
        r = torch.einsum('bhls,bshd->blhd', torch.einsum('blhd,bshd->bhls', q, k) * w[None], p)
        if self.sig2_anti:
            # Bivector store: A accumulates p k^T - k p^T, so the readout keeps only the skew part
            # -- the Levy area, the antisymmetric half of the level-2 term.
            r = r - torch.einsum('bhls,bshd->blhd',
                                 torch.einsum('blhd,bshd->bhls', q, p) * w[None], k)
        # Normalise by the decay mass actually in the window, NOT by (1 - alpha). With alpha =
        # 0.993 and L = 74 the sum holds ~74 terms, not 1/(1-alpha) = 150, so the old scaling made
        # the readout 0.0058x the scale of z. Against a zero-initialised r_out that starved the
        # level-2 path of gradient and it never learned (evidence/results/sig2_test.txt, first run).
        return (r / w.sum(-1).clamp_min(1e-6).permute(1, 0)[None, :, :, None]).reshape(B, L, self.d)


class SwiGLU(nn.Module):
    def __init__(self, d, mult=2):
        super().__init__()
        h = mult * d
        self.ln = nn.LayerNorm(d)
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        z = self.ln(x)
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


_ROPE_CACHE = {}


def _rope(t, cos, sin, rd=None):
    """Rotate the FIRST rd channels by the position angle; leave the rest untouched.

    Partial RoPE, as Qwen3-Next and Kimi Linear both use. rd=None rotates everything. Rotating
    only part of the head is better motivated here than in a pure transformer: the recurrent
    layers below already carry order, so the attention block does not need every channel spent
    on position, and the unrotated channels stay free to carry content verbatim."""
    if rd is None or rd >= t.shape[-1]:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
    if rd == 0:
        return t
    rot, keep = t[..., :rd], t[..., rd:]
    r1, r2 = rot.chunk(2, dim=-1)
    return torch.cat([r1 * cos - r2 * sin, r1 * sin + r2 * cos, keep], dim=-1)


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm whose gain is centred on ZERO, so the module is the identity at init.

    Qwen3-Next uses this variant for QK-Norm. The difference from ordinary RMSNorm is only where
    the parameter sits: scaling by (1 + w) with w init 0 starts as identity, and weight decay then
    pulls w toward 0 -- i.e. toward the identity -- where a standard gain init at 1 is pulled
    toward 0, which would erase the signal."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * (1.0 + self.w)


class AttnBlock(nn.Module):
    """Full causal attention with RoPE, for the hybrid stack.

    WHY THIS EXISTS. Every shipped model in this family is a hybrid, and none is a pure
    recurrence: Qwen3-Next runs 36 Gated DeltaNet layers to 12 attention layers and Kimi Linear
    uses the same 3:1 ratio. The reason is the one our own double dissociation measured -- a
    fixed-size state carries evolving state but cannot do unbounded retrieval of specific facts,
    and 25% attention is what buys that back. The recurrence stays the cheap substrate; this is
    the part that can look anything up.

    ROPE, NOT LEARNED ABSOLUTE POSITIONS. The learned-embedding route put 39.5% of a 5M parameter
    budget into positions the model never saw, which was found as a confound in our own efficiency
    harness on 2026-09-22. RoPE is parameter-free and extrapolates, so it cannot repeat that."""

    def __init__(self, d, n_heads=4, n_kv_heads=None, rope_base=10000.0, rope_frac=0.5,
                 gate=True, qk_norm=True):
        super().__init__()
        if d % n_heads:
            raise ValueError(f'attention width {d} is not divisible by {n_heads} heads')
        self.nh, self.hd = n_heads, d // n_heads
        if self.hd % 2:
            raise ValueError(f'RoPE needs an even head dim, got {self.hd}')
        # GQA: fewer KV heads than query heads, which divides the KV cache by nh/nkv. This is the
        # one parity item with a real effect on the property the hybrid gives up -- a hybrid is
        # not constant-memory, so how fast its cache grows is the whole argument.
        self.nkv = n_kv_heads if n_kv_heads is not None else max(1, n_heads // 2)
        if n_heads % self.nkv:
            raise ValueError(f'{n_heads} query heads is not a multiple of {self.nkv} kv heads')
        self.ln = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, n_heads * self.hd, bias=False)
        self.kv_proj = nn.Linear(d, 2 * self.nkv * self.hd, bias=False)
        # Output gate, as in Qwen3-Next's Gated Attention: the attention result is scaled by
        # sigmoid(gate) before the output projection, so a head can be switched off per token.
        self.g_proj = nn.Linear(d, n_heads * self.hd, bias=False) if gate else None
        self.o = nn.Linear(n_heads * self.hd, d, bias=False)
        self.qn = ZeroCenteredRMSNorm(self.hd) if qk_norm else None
        self.kn = ZeroCenteredRMSNorm(self.hd) if qk_norm else None
        self.rope_base = rope_base
        self.rd = 2 * int(self.hd * rope_frac / 2)          # even, and <= hd

    def _cos_sin(self, T, device, dtype):
        rd = self.rd or self.hd
        key = (T, rd, self.rope_base, str(device), dtype)
        cs = _ROPE_CACHE.get(key)
        if cs is None:
            inv = 1.0 / (self.rope_base ** (torch.arange(0, rd, 2, device=device,
                                                         dtype=torch.float32) / rd))
            f = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv)
            cs = (f.cos().to(dtype), f.sin().to(dtype))
            _ROPE_CACHE[key] = cs
        return cs

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln(x)
        q = self.q_proj(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        k, v = self.kv_proj(h).view(B, T, 2, self.nkv, self.hd).permute(2, 0, 3, 1, 4)
        if self.qn is not None:
            q, k = self.qn(q), self.kn(k)
        cos, sin = self._cos_sin(T, x.device, x.dtype)
        q, k = _rope(q, cos, sin, self.rd), _rope(k, cos, sin, self.rd)
        if self.nkv != self.nh:                      # GQA: share each kv head across a group
            rep = self.nh // self.nkv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(B, T, self.nh * self.hd)
        if self.g_proj is not None:
            o = o * torch.sigmoid(self.g_proj(h))
        return self.o(o)

    def kv_floats(self, L):
        """KV cache for this block at context L. Uses nkv, not nh -- that is what GQA buys."""
        return 2 * L * self.nkv * self.hd


class SaryuV3LM(nn.Module):
    kind = 'saryu-v3'

    def __init__(self, vocab, d, nl, use_vemb=False, timescales=False, write_scale=False,
                 gate_w_scale=0.01, freeze_gate_bias=False, gate_ceiling=False, chunk=CHUNK,
                 nh=NH, H=NHH, carve=None, bind_write=False, sig2=False, sig2_anti=False,
                 gate_cap=0.90, write_topk=None, state_nl=None, state_topk=None,
                 orth_axes=False, beta_init=math.pi, bind_n=1, bind_sign=False,
                 memory=False, mem_dk=None, mem_neg_eig=False, mem_chunk=None,
                 mem_decay=False, mem_decouple=False, mem_decay_channel=False,
                 mem_ogate=True, mem_alog=False, conv_init='default', mem_presence=False,
                 gate_lb=False, attn_every=None, attn_heads=4, attn_kv_heads=None,
                 bo_prelude=0, bo_coda=0, grow_passes=False,
                 attn_rope_frac=0.5, attn_gate=True, attn_qk_norm=True):
        """nh (reflections per head) and H default to the trained configuration, so the released
        checkpoints load unchanged. They are exposed because nh is the knob the trace law is about
        (evidence/results/trace_law.txt): overlap ~ exp(-2 nh / dh), so nh trades state tracking
        against binding capacity. Nothing could vary it here before, which meant the law had never
        been tested in a trained language model -- see evidence/nh_sweep.py."""
        # Every constructor argument, saved into checkpoints so load_checkpoint rebuilds the model
        # exactly. Inferring it from weight names cannot see a flag that adds no weight: orth_axes,
        # state_nl, write_topk and gate_cap all reloaded silently wrong (logits off by up to 1.7).
        config = {k: v for k, v in locals().items() if k not in ('self', '__class__')}
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.vemb = nn.Embedding(vocab, d) if use_vemb else None
        if self.vemb is not None:
            nn.init.normal_(self.vemb.weight, std=0.02)
        # attn_every=k replaces every k-th block with attention: k=4 is the 3:1 ratio that
        # Qwen3-Next and Kimi Linear independently landed on. None leaves the stack pure, and
        # must stay bit-identical to the pre-hybrid model -- a test asserts exactly that.
        # attn_every=1 is a pure transformer with the same embeddings, FFN and head: the matched
        # baseline for the training runs.
        self.attn_every = attn_every
        self.is_attn = [attn_every is not None and (i + 1) % attn_every == 0 for i in range(nl)]
        self.n_rec = sum(not a for a in self.is_attn)
        if gate_lb and self.n_rec == 0:
            raise ValueError('gate_lb needs recurrent layers; attn_every leaves none')
        rec_kw = dict(nh=nh, H=H, carve=carve, bind_write=bind_write,
                      gate_cap=gate_cap, write_topk=write_topk,
                      state_nl=state_nl, state_topk=state_topk,
                      orth_axes=orth_axes, beta_init=beta_init,
                      bind_n=bind_n, bind_sign=bind_sign,
                      sig2=sig2, sig2_anti=sig2_anti,
                      memory=memory, mem_dk=mem_dk, conv_init=conv_init,
                      mem_neg_eig=mem_neg_eig, mem_chunk=mem_chunk,
                      mem_decay=mem_decay, mem_decouple=mem_decouple,
                      mem_decay_channel=mem_decay_channel, mem_ogate=mem_ogate,
                      mem_alog=mem_alog, mem_presence=mem_presence,
                      timescales=timescales, write_scale=write_scale,
                      gate_w_scale=gate_w_scale, chunk=chunk,
                      freeze_gate_bias=freeze_gate_bias,
                      gate_ceiling=gate_ceiling)
        attn_kw = dict(n_heads=attn_heads, n_kv_heads=attn_kv_heads, rope_frac=attn_rope_frac,
                       gate=attn_gate, qk_norm=attn_qk_norm)
        self.mix = nn.ModuleList([AttnBlock(d, **attn_kw) if a
                                  else SaryuV3Block(d, **rec_kw) for a in self.is_attn])
        self.ffn = nn.ModuleList([SwiGLU(d) for _ in range(nl)])
        # Gamma lives on the LM, not on the block, because monotonicity in depth is a property OF
        # THE STACK: cumax has to run across layers, and a block cannot see its neighbours. Zeros
        # at init give softmax = 1/nl per layer, so the bounds come out evenly spaced -- for nl = 4,
        # [0, 0.25, 0.50, 0.75], i.e. layer 3's forget gate can never fall below 0.75 and its
        # retention can never fall below 4 tokens. Training moves the spacing, never the order.
        # Sized by RECURRENT layer count, not nl, and indexed by recurrent position. In a hybrid
        # stack the attention blocks have no gate, so a gamma of length nl would either hand a
        # bound to a block that cannot use it or skip a rung of the ladder -- silently, since
        # both still run. n_rec == nl whenever attn_every is None, so the pure model is unchanged.
        self.gamma = nn.Parameter(torch.zeros(self.n_rec, H)) if gate_lb else None
        # BOUNDARY OPERATOR AND GROWTH (after Chen, Vegesna, Dahal, Wilson 2026, arXiv 2609.19107;
        # A/B on Saryu blocks in evidence/results/growth_result.json). Off unless bo_prelude > 0.
        # The stack is split into a PRELUDE of bo_prelude blocks whose output is e, a CORE, and a
        # CODA of bo_coda blocks; BO(h, e) = RMSNorm(h) + alpha e runs before the core and before
        # the coda. With grow_passes the core is two passes of equal size and the SECOND IS
        # DORMANT until grow() copies the first into it: the model is built at its final shape,
        # so checkpoints never change shape, and whether it has grown is a saved buffer.
        self.bo_prelude, self.bo_coda, self.grow_passes = bo_prelude, bo_coda, grow_passes
        if bo_prelude:
            core = nl - bo_prelude - bo_coda
            if core < 1 or (grow_passes and core % 2):
                raise ValueError(f'nl={nl} leaves a core of {core} blocks; growth needs an even core')
            self.bo_alpha = nn.Parameter(torch.ones(()))
            self.register_buffer('grown', torch.zeros((), dtype=torch.long))
        elif grow_passes:
            raise ValueError('grow_passes needs bo_prelude > 0 (the prelude-core-coda split)')
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.d, self.nl = d, nl

    def gate_bounds(self):
        """Per-layer, per-head lower bounds on the forget gate, monotone in depth BY CONSTRUCTION.

        beta = cumax(Gamma) = cumsum(softmax(Gamma, dim=0), dim=0), then shifted so layer 0's
        bound is exactly zero. A cumulative sum of a softmax is non-decreasing whatever Gamma
        holds, so no gradient step can break the ordering -- the monotonicity is structural, not
        an initialisation that training is free to undo. That is the second difference from the
        earlier attempts here, which were monotone only at step 0.

        Returns [nl, H] in [0, 1). Gamma is learnable, so the model chooses HOW far apart the
        timescales are; it cannot choose to invert them."""
        beta = torch.cumsum(torch.softmax(self.gamma, dim=0), dim=0)
        return beta - beta[:1]

    def _pass2(self):
        """Indices of the second core pass (dormant until grow()), or an empty range."""
        if not self.grow_passes:
            return range(0)
        half = (self.nl - self.bo_prelude - self.bo_coda) // 2
        return range(self.bo_prelude + half, self.bo_prelude + 2 * half)

    @torch.no_grad()
    def grow(self):
        """Activate the second core pass as an untied copy of the first."""
        p2 = self._pass2()
        for j in p2:
            src = j - len(p2)
            self.mix[j].load_state_dict(self.mix[src].state_dict())
            self.ffn[j].load_state_dict(self.ffn[src].state_dict())
        self.grown.fill_(1)

    def blocks_run(self):
        """Blocks executed per forward: the compute that growth changes."""
        return self.nl - (len(self._pass2()) if self.grow_passes and not int(self.grown) else 0)

    def _bo(self, h, e):
        return F.rms_norm(h, (h.shape[-1],)) + self.bo_alpha * e

    def forward(self, idx, dur=None):
        """dur [B,L] (optional): per-token duration for the matra clock; see SaryuV3Block.mix."""
        x = self.emb(idx)
        ve = self.vemb(idx) if self.vemb is not None else None
        lb = self.gate_bounds() if self.gamma is not None else None
        ri = 0
        dormant = set(self._pass2()) if self.grow_passes and not int(self.grown) else set()
        e = None
        for i, (a, m, f) in enumerate(zip(self.is_attn, self.mix, self.ffn)):
            if self.bo_prelude:
                if i == self.bo_prelude:                              # end of the prelude
                    e = x
                if i in dormant:
                    ri += 0 if a else 1
                    continue
                if i == self.bo_prelude or i == self.nl - self.bo_coda or (
                        self.grow_passes and i == self._pass2().start):
                    x = self._bo(x, e)                                # before each pass, the coda
            if a:
                x = x + m(x)                       # attention block: no ve, no gate bound
            else:
                x = x + m(x, ve, None if lb is None else lb[ri], dur)
                ri += 1                            # the ladder advances only over recurrent layers
            x = x + f(x)
        return self.head(self.lnf(x))

    def state_floats(self, L=None):
        """Inference state per sequence. A hybrid is NOT constant-memory and must not be reported
        as though it were: its attention layers keep a KV cache that grows with context, so the
        honest number is n_rec*d + n_attn*2*L*d. The 3:1 ratio buys back retrieval by giving up
        exactly the property the pure recurrence was claimed on, and L is required to say so."""
        n_attn = sum(self.is_attn)
        if n_attn and L is None:
            raise ValueError('a hybrid stack has a context-dependent state; pass L')
        kv = sum(b.kv_floats(L) for a, b in zip(self.is_attn, self.mix) if a)
        return self.d * self.n_rec + kv


class GRULM(nn.Module):
    """GRU baseline with pre-norm and a residual per layer, NOT a bare stacked nn.GRU.

    Saryu and the transformer both get pre-norm and residuals, so the GRU gets them too. The bare
    version is a known-weak baseline: it reached bpc 5.07 at 1M tokens where saryu-plain was at
    2.20 (evidence/efficiency.py), and a win over it measured the harness, not the architecture."""
    kind = 'gru'

    def __init__(self, vocab, d, nl):
        super().__init__()
        self.config = dict(vocab=vocab, d=d, nl=nl)
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(nl)])
        self.rnns = nn.ModuleList([nn.GRU(d, d, batch_first=True) for _ in range(nl)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        self.d, self.nl = d, nl

    def forward(self, idx):
        x = self.emb(idx)
        for ln, rnn in zip(self.lns, self.rnns):
            h, _ = rnn(ln(x))
            x = x + h
        return self.head(self.lnf(x))

    def state_floats(self, L=None):
        return self.d * self.nl


MODELS = {SaryuV3LM.kind: SaryuV3LM, GRULM.kind: GRULM}


def build(kind, config):
    return MODELS[kind](**config)


def checkpoint_dict(model, **extra):
    """What a training checkpoint must hold for load_checkpoint to rebuild the model exactly."""
    return dict(kind=model.kind, config=model.config, state=model.state_dict(), d=model.d, **extra)


def load_checkpoint(path, map_location='cpu'):
    """Build a model from a training checkpoint ({'state', 'd', 'arm', ...}).

    Checkpoints that carry 'kind' and 'config' are rebuilt from them exactly. The two released
    checkpoints predate that, so for them the configuration is read off the saved weights."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    st = ck['state']
    if 'config' in ck:
        model = build(ck.get('kind', SaryuV3LM.kind), ck['config'])
        model.load_state_dict(st)
        return model, ck
    model = SaryuV3LM(st['emb.weight'].shape[0], ck['d'], len({k.split('.')[1] for k in st
                                                               if k.startswith('mix.')}),
                      use_vemb='vemb.weight' in st,
                      write_scale='mix.0.w_raw' in st,   # timescales only affect init, not the keys
                      gate_ceiling='mix.0.g_max' in st,
                      # v_proj maps d -> nh*d, so the saved shape names nh; H comes from the
                      # per-head gate. Read off the weights so a non-default sweep reloads.
                      nh=st['mix.0.v_proj.weight'].shape[0] // ck['d'],
                      H=st['mix.0.g_proj.weight'].shape[0])
    model.load_state_dict(st)
    return model, ck

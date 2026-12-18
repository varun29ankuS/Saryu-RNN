"""Unit tests for Saryu-JEPA core: train==step exactness, odd symmetry, and SIGReg."""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from robotics.saryu_jepa import SIGReg, SaryuEpisodeMemory, SaryuJEPA, TangentBundleMorphism
from robotics.saryu_jepa.losses import SADLSupplyDemandLoss
from robotics.saryu_jepa.memory import GRUEpisodeMemory
from robotics.saryu_jepa.mini_libero import SyntheticSigLIP
from robotics.saryu_jepa.model import VectorObsEncoder


def test_saryu_episode_memory_train_equals_step():
    """Chunk-parallel forward() must match O(1) single-step robot inference bit-for-bit."""
    torch.manual_seed(0)
    B, T, D_z, D_a = 3, 21, 32, 7  # non-multiple of chunk=8 to also test padding
    mem = SaryuEpisodeMemory(latent_dim=D_z, action_dim=D_a, mem_dim=48, n_layers=2, n_heads=4, chunk=8)
    mem.eval()

    z_seq = torch.randn(B, T, D_z)
    a_seq = torch.randn(B, T, D_a)

    with torch.no_grad():
        out_par = mem(z_seq, a_seq)
        state = mem.init_state(B, device=z_seq.device, dtype=z_seq.dtype)
        outs = []
        for t in range(T):
            y_t, state = mem.step(z_seq[:, t], a_seq[:, t], state)
            outs.append(y_t)
        out_seq = torch.stack(outs, dim=1)

    max_err = (out_par - out_seq).abs().max().item()
    assert max_err < 1e-4, f"train vs step mismatch: max_err={max_err}"


def test_gru_episode_memory_train_equals_step():
    """Matched GRU control forward() must also match single-step inference bit-for-bit."""
    torch.manual_seed(0)
    B, T, D_z, D_a = 3, 21, 32, 7
    mem = GRUEpisodeMemory(latent_dim=D_z, action_dim=D_a, mem_dim=48, n_layers=2)
    mem.eval()
    z_seq, a_seq = torch.randn(B, T, D_z), torch.randn(B, T, D_a)
    with torch.no_grad():
        out_par = mem(z_seq, a_seq)
        st = mem.init_state(B, device=z_seq.device, dtype=z_seq.dtype)
        outs = []
        for t in range(T):
            y_t, st = mem.step(z_seq[:, t], a_seq[:, t], st)
            outs.append(y_t)
        out_seq = torch.stack(outs, dim=1)
    assert (out_par - out_seq).abs().max().item() < 1e-4


def test_tangent_bundle_exact_odd_symmetry():
    """Flipping verb polarity (+1 -> -1) must algebraically negate m_hat -> -m_hat."""
    torch.manual_seed(1)
    siglip = SyntheticSigLIP(text_dim=32, seed=7)
    head = TangentBundleMorphism(
        text_dim=32, latent_dim=48, mem_dim=48, fiber_rank=8,
        hidden_dim=64, n_polarity_axes=2, w_lex=siglip.w_lex, u_act=siglip.u_act,
    )
    head.eval()

    z = torch.randn(6, 48)
    s = torch.randn(6, 48)
    e_pos = siglip.encode(("red", "blue"), polarity=1.0, tempo=0.0).unsqueeze(0).expand(6, -1)
    e_neg = siglip.encode(("red", "blue"), polarity=-1.0, tempo=0.0).unsqueeze(0).expand(6, -1)

    with torch.no_grad():
        m_pos, _ = head(z, e_pos, s_t=s)
        m_neg, _ = head(z, e_neg, s_t=s)

    cos = torch.nn.functional.cosine_similarity(m_pos, m_neg, dim=-1).mean().item()
    assert cos < -0.999, f"Expected exact odd negation (cos ~ -1), got {cos}"


def test_sigreg_distinguishes_collapsed_vs_isotropic():
    """SIGReg must assign much higher loss to collapsed embeddings than N(0, I)."""
    torch.manual_seed(2)
    reg = SIGReg(num_proj=128, knots=17, weight=1.0)
    z_iso = torch.randn(256, 32)
    z_col = torch.ones(256, 32) * 0.5 + 1e-3 * torch.randn(256, 32)
    assert reg(z_col).item() > 5.0 * reg(z_iso).item()


def test_saryu_jepa_act_step_shapes_and_arms():
    """Both Arm A (memoryless) and Arm B (Saryu memory) run end-to-end cleanly."""
    siglip = SyntheticSigLIP(text_dim=32, seed=3)
    for use_mem in (False, True):
        model = SaryuJEPA(
            encoder=VectorObsEncoder(8, 32), latent_dim=32, text_dim=32, action_dim=2,
            use_memory=use_mem, mem_dim=32, mem_layers=1, mem_heads=4, mem_chunk=8,
            n_polarity_axes=2, w_lex=siglip.w_lex, u_act=siglip.u_act,
        )
        state = model.init_episode(2, device=torch.device("cpu"))
        act, next_state, z_t, m_t = model.act_step(
            torch.randn(2, 8), torch.zeros(2, 2),
            siglip.encode(("red", "blue")).unsqueeze(0).expand(2, -1),
            mem_state=state,
        )
        assert act.shape == (2, 2)
        assert z_t.shape == (2, 32)
        assert m_t.shape == (2, 32)
        assert (next_state is not None) == use_mem


def test_sadl_catches_constant_offset_collapse():
    """SADL pre-projector guard must penalize near-constant H while staying small for rich H."""
    torch.manual_seed(4)
    sadl = SADLSupplyDemandLoss(weight=1.0)
    B, D = 128, 32

    # Healthy isotropic pre-projector H and projected Z
    h_good = torch.randn(B, D)
    z_good = torch.nn.functional.normalize(h_good, dim=-1) * (D ** 0.5)

    # Constant-offset collapse in H (tiny variance around a constant vector),
    # even if a post-projector norm blows up the tiny noise to unit-RMS Z!
    h_col = torch.ones(B, D) * 5.0 + 1e-3 * torch.randn(B, D)
    z_col = torch.nn.functional.normalize(h_col - h_col.mean(dim=0, keepdim=True), dim=-1) * (D ** 0.5)

    loss_good = sadl(h_good, z_good).item()
    loss_col = sadl(h_col, z_col).item()
    assert loss_col > 10.0 * max(loss_good, 1e-6), f"SADL failed to separate collapse: good={loss_good}, col={loss_col}"


"""Saryu-JEPA: Recurrent Tangent-Bundle JEPA Action World Model.

Same architecture scales seamlessly from Stage 1 (CPU 2D Mini-LIBERO-10) to
Stages 2-3 (LIBERO 3D dual-camera ResNet-18 + SpatialSoftmax on Kaggle T4):
  - RMSNorm projector (avoids SADL BatchNorm1d late-training rank collapse).
  - Optional `SaryuEpisodeMemory` (Arm B) vs memoryless control (Arm A).
  - Orthogonal locus/fiber `TangentBundleMorphism` conditioned on (sg(z_t), s_t, e_locus).
  - Zero-search 4-slot `IntentActionActor` (~2 ms single forward pass).
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from saryu.model import RMSNorm  # noqa: E402
from .memory import GRUEpisodeMemory, SaryuEpisodeMemory, SaryuLayerState


class RMSProjector(nn.Module):
    """2-layer MLP projector with RMSNorm (replaces BatchNorm1d to prevent channel spikes)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VectorObsEncoder(nn.Module):
    """Lightweight MLP encoder for Stage-1 CPU vector observations -> h_t in R^D."""

    def __init__(self, obs_dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


class TangentBundleMorphism(nn.Module):
    """Orthogonal locus/polarity + tempo tangent-bundle head.

    Maps (sg(z_t), [optional s_t], e_text) -> m_hat in T_{z_t} M_z via:
        m_hat = gamma_tempo(u) * J_psi(sg(z_t), s_t, e_locus(u)) @ v_dir(u)
    where v_dir is strictly odd-symmetric (no bias) so flipping verb polarity
    algebraically negates m_hat -> -m_hat.
    """

    def __init__(
        self,
        text_dim: int,
        latent_dim: int,
        mem_dim: int = 0,
        fiber_rank: int = 16,
        hidden_dim: int = 256,
        n_polarity_axes: int = 6,
        w_lex: Optional[torch.Tensor] = None,
        u_act: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.latent_dim = latent_dim
        self.mem_dim = mem_dim
        self.fiber_rank = fiber_rank
        self.n_polarity_axes = n_polarity_axes

        k_axes = n_polarity_axes + 1  # polarity axes + 1 tempo axis
        if w_lex is None:
            w_lex = torch.zeros(text_dim, k_axes)
        if u_act is None:
            u_act = torch.zeros(text_dim, k_axes)
        self.register_buffer("w_lex", w_lex.float())
        self.register_buffer("u_act", u_act.float())

        # Strictly bias-free linear fiber map: odd symmetry f(-c) == -f(c)
        self.fiber_linear = nn.Linear(n_polarity_axes, fiber_rank, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.fiber_linear.weight)

        self.tempo_beta = nn.Parameter(torch.tensor(0.5))

        locus_out = min(256, max(64, latent_dim))
        self.locus_proj = nn.Sequential(
            nn.Linear(text_dim, locus_out),
            nn.LayerNorm(locus_out),
            nn.GELU(),
        )
        in_dim = latent_dim + mem_dim + locus_out
        self.jacobian_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim * fiber_rank),
        )

    def decompose_text(
        self, e_text: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = F.normalize(e_text.float(), dim=-1, eps=1e-6)
        c_lex = e @ self.w_lex                           # [..., k_axes]
        c_dir = c_lex[..., : self.n_polarity_axes]       # [..., n_pol]
        c_tempo = c_lex[..., self.n_polarity_axes]       # [...]

        # Project out action/tempo subspace so e_locus is invariant to verb flip & tempo
        proj_a = e @ self.u_act
        e_locus = F.normalize(e - proj_a @ self.u_act.T, dim=-1, eps=1e-6)

        # Odd cubic sparsification preserves exact odd symmetry f(-c) = -f(c)
        sparse_dir = c_dir * c_dir.abs().square()
        # Handle zero-polarity prompts cleanly without NaN
        norm_s = sparse_dir.norm(dim=-1, keepdim=True)
        sparse_dir = torch.where(norm_s > 1e-6, sparse_dir / norm_s.clamp_min(1e-6), sparse_dir)
        v_dir = self.fiber_linear(sparse_dir)
        norm_v = v_dir.norm(dim=-1, keepdim=True)
        v_dir = torch.where(norm_v > 1e-6, v_dir / norm_v.clamp_min(1e-6), v_dir)

        beta = self.tempo_beta.clamp(0.05, 2.0)
        gamma = torch.exp(beta * torch.tanh(2.5 * c_tempo)).unsqueeze(-1)
        return e_locus, v_dir, gamma

    def forward(
        self,
        z_t: torch.Tensor,
        e_text: torch.Tensor,
        s_t: Optional[torch.Tensor] = None,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts [..., D] and returns (m_hat [..., D], v_scaled [..., fiber_rank])."""
        orig_shape = z_t.shape[:-1]
        z_flat = (z_t.detach() if detach_state else z_t).float().reshape(-1, self.latent_dim)
        e_flat = e_text.float().reshape(-1, self.text_dim)

        e_locus, v_dir, gamma = self.decompose_text(e_flat)
        v_scaled = gamma * v_dir  # [N, fiber_rank]

        parts = [z_flat]
        if self.mem_dim > 0:
            if s_t is None:
                parts.append(torch.zeros(z_flat.shape[0], self.mem_dim, device=z_flat.device))
            else:
                parts.append(s_t.float().reshape(-1, self.mem_dim))
        parts.append(self.locus_proj(e_locus))

        jac = self.jacobian_net(torch.cat(parts, dim=-1)).view(-1, self.latent_dim, self.fiber_rank)
        m_hat = torch.bmm(jac, v_scaled.unsqueeze(-1)).squeeze(-1)  # [N, latent_dim]
        return m_hat.view(*orig_shape, self.latent_dim), v_scaled.view(*orig_shape, self.fiber_rank)


class IntentActionActor(nn.Module):
    """Zero-search 4-slot motor head: [z_t, m_t, z_t * m_t, A(a_{t-1}), (s_t)] -> action chunk."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        mem_dim: int = 0,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.action_emb = nn.Linear(action_dim, latent_dim)
        in_dim = 4 * latent_dim + mem_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_prev: torch.Tensor,
        s_t: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ae = self.action_emb(a_prev.float())
        parts = [z_t.float(), m_t.float(), z_t.float() * m_t.float(), ae]
        if s_t is not None:
            parts.append(s_t.float())
        h = self.net(torch.cat(parts, dim=-1))
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(-1.5, 1.0)
        return mean, log_std


class ForwardPredictor(nn.Module):
    """Lightweight one-step latent dynamics predictor (training-only JEPA physics regularizer)."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            RMSNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        return z_t.float() + self.net(torch.cat([z_t.float(), a_t.float()], dim=-1))


class SaryuJEPA(nn.Module):
    """Unified Saryu-JEPA supporting matched Arm A (memoryless) vs Arm B (Saryu episode memory)."""

    def __init__(
        self,
        encoder: nn.Module,
        latent_dim: int = 64,
        text_dim: int = 32,
        action_dim: int = 2,
        use_memory: bool = True,
        mem_type: str = "saryu",
        mem_dim: int = 64,
        mem_layers: int = 2,
        mem_heads: int = 4,
        mem_chunk: int = 8,
        fiber_rank: int = 8,
        hidden_dim: int = 128,
        n_polarity_axes: int = 2,
        w_lex: Optional[torch.Tensor] = None,
        u_act: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.use_memory = use_memory and (mem_type != "none")
        self.mem_type = mem_type if self.use_memory else "none"
        self.mem_dim = mem_dim if self.use_memory else 0

        self.encoder = encoder
        self.projector = RMSProjector(latent_dim, hidden_dim * 2, latent_dim)
        self.predictor = ForwardPredictor(latent_dim, action_dim, hidden_dim)

        if not self.use_memory:
            self.memory: Optional[nn.Module] = None
        elif self.mem_type == "saryu":
            self.memory = SaryuEpisodeMemory(
                latent_dim=latent_dim,
                action_dim=action_dim,
                mem_dim=mem_dim,
                n_layers=mem_layers,
                n_heads=mem_heads,
                chunk=mem_chunk,
            )
        elif self.mem_type == "gru":
            self.memory = GRUEpisodeMemory(
                latent_dim=latent_dim,
                action_dim=action_dim,
                mem_dim=mem_dim,
                n_layers=mem_layers,
            )
        else:
            raise ValueError(f"Unknown mem_type {mem_type!r}; expected 'saryu', 'gru', or 'none'")
        self.tangent_head = TangentBundleMorphism(
            text_dim=text_dim,
            latent_dim=latent_dim,
            mem_dim=self.mem_dim,
            fiber_rank=fiber_rank,
            hidden_dim=hidden_dim,
            n_polarity_axes=n_polarity_axes,
            w_lex=w_lex,
            u_act=u_act,
        )
        self.actor = IntentActionActor(
            latent_dim=latent_dim,
            action_dim=action_dim,
            mem_dim=self.mem_dim,
            hidden_dim=hidden_dim,
        )

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(obs)
        z = self.projector(h)
        return h, z

    def action_loss(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        a_prev: torch.Tensor,
        a_target: torch.Tensor,
        s_t: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.actor(z_t, m_t, a_prev, s_t=s_t)
        tgt = a_target.float()
        gauss_nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1 = F.smooth_l1_loss(mean, tgt, beta=0.02)
        loss = 0.25 * gauss_nll + 2.5 * l1
        mae = (mean - tgt).abs().mean().detach()
        return loss, mae

    def init_episode(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Optional[list[SaryuLayerState]]:
        if self.memory is None:
            return None
        return self.memory.init_state(batch_size, device=device, dtype=dtype)

    @torch.inference_mode()
    def act_step(
        self,
        obs_t: torch.Tensor,
        a_prev_t: torch.Tensor,
        e_text: torch.Tensor,
        mem_state: Optional[list[SaryuLayerState]] = None,
        zero_memory: bool = False,
    ) -> tuple[torch.Tensor, Optional[list[SaryuLayerState]], torch.Tensor, torch.Tensor]:
        """Single-step O(1) closed-loop control: returns (action, next_mem_state, z_t, m_t)."""
        _, z_t = self.encode(obs_t)
        s_t: Optional[torch.Tensor] = None
        next_state = mem_state
        if self.memory is not None:
            assert mem_state is not None, "SaryuJEPA(use_memory=True) requires mem_state"
            s_t, next_state = self.memory.step(z_t.detach(), a_prev_t, mem_state)
            if zero_memory:
                s_t = torch.zeros_like(s_t)

        m_t, _ = self.tangent_head(z_t, e_text, s_t=s_t, detach_state=True)
        mean, _ = self.actor(z_t, m_t, a_prev_t, s_t=s_t)
        return mean, next_state, z_t, m_t

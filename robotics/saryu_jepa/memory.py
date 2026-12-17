"""Saryu Episode Memory: fixed-size Householder recurrent history for JEPA control.

Wraps `saryu.model.SaryuV3Block` so that:
  - Training runs the exact chunk-parallel kernel over full episode windows [B, T, D].
  - Robot inference runs O(1)-memory single-step `step(z_t, a_prev_t, state)` with no
    growing KV cache, matching `forward()` to float precision.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from saryu.model import SaryuV3Block, SwiGLU  # noqa: E402


@dataclass
class SaryuLayerState:
    """Constant-size per-layer inference state: 3-frame causal conv buffer + Householder state."""
    conv_buf: torch.Tensor  # [B, K-1, d]
    h: torch.Tensor         # [B, H, dh]


def _saryu_block_step(
    block: SaryuV3Block,
    x_t: torch.Tensor,
    state: SaryuLayerState,
) -> tuple[torch.Tensor, SaryuLayerState]:
    """Exact single-step recurrence for a standard SaryuV3Block.

    Matches `block.forward(x)` token-for-token when unrolled over t = 0..T-1.
    """
    # 1. LayerNorm
    z_ln = block.ln(x_t)  # [B, d]

    # 2. Causal depthwise Conv1d(K=4): window = [conv_buf (K-1), z_ln]
    K = block.conv.kernel_size[0]
    win = torch.cat([state.conv_buf, z_ln.unsqueeze(1)], dim=1)  # [B, K, d]
    w = block.conv.weight[:, 0]  # [d, K]
    z = (win * w.T.unsqueeze(0)).sum(dim=1)  # [B, d]
    if block.conv.bias is not None:
        z = z + block.conv.bias
    new_conv_buf = win[:, 1:, :]  # [B, K-1, d]

    # 3. Reflections + scalar convex gate via block.mix on [B, 1, d]
    u, beta, a, b = block.mix(z.unsqueeze(1))
    u = u[:, 0]         # [B, H, nh, dh]
    beta = beta[:, 0]   # [B, H, nh]
    a = a[:, 0]         # [B, H]
    b = b[:, 0]         # [B, H, dh]

    # 4. Apply nh Householder reflections to h [B, H, dh], then convex mix
    h = state.h
    for i in range(block.nh):
        ui = u[:, :, i, :]                                        # [B, H, dh]
        bi = beta[:, :, i : i + 1]                                # [B, H, 1]
        h = h - bi * (h * ui).sum(dim=-1, keepdim=True) * ui
    h = a.unsqueeze(-1) * h + b                                   # [B, H, dh]

    # 5. Per-head RMSNorm + SiLU output gate + out projection
    s = block.hnorm(h).reshape(x_t.shape[0], block.d)
    y = block.out(s * F.silu(block.og(z)))
    return y, SaryuLayerState(conv_buf=new_conv_buf, h=h)


class SaryuEpisodeMemory(nn.Module):
    """Causal recurrent episode tracker: (z_{0:t}, a_prev_{0:t}) -> history state s_t in R^D."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        mem_dim: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        n_householder: int = 2,
        chunk: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.mem_dim = mem_dim
        self.n_layers = n_layers

        self.in_proj = nn.Linear(latent_dim + action_dim, mem_dim)
        self.blocks = nn.ModuleList(
            [
                SaryuV3Block(
                    d=mem_dim,
                    nh=n_householder,
                    H=n_heads,
                    chunk=chunk,
                    timescales=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.ffns = nn.ModuleList([SwiGLU(mem_dim, mult=2) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(mem_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> list[SaryuLayerState]:
        states: list[SaryuLayerState] = []
        for blk in self.blocks:
            K = blk.conv.kernel_size[0]
            conv_buf = torch.zeros(batch_size, K - 1, blk.d, device=device, dtype=dtype)
            h0 = blk.h0.unsqueeze(0).expand(batch_size, blk.H, blk.dh).to(device=device, dtype=dtype).clone()
            states.append(SaryuLayerState(conv_buf=conv_buf, h=h0))
        return states

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chunk-parallel episode scan: [B, T, D_z], [B, T, D_a] -> [B, T, mem_dim]."""
        with torch.amp.autocast(device_type=z_seq.device.type, enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for blk, ffn in zip(self.blocks, self.ffns):
                x = x + blk(x, keep=keep)
                x = x + ffn(x)
            return self.out_norm(x)

    def step(
        self,
        z_t: torch.Tensor,
        a_prev_t: torch.Tensor,
        states: list[SaryuLayerState],
    ) -> tuple[torch.Tensor, list[SaryuLayerState]]:
        """O(1)-memory single-step robot inference: [B, D_z], [B, D_a] -> ([B, mem_dim], new_states)."""
        x = self.in_proj(torch.cat([z_t.float(), a_prev_t.float()], dim=-1))
        new_states: list[SaryuLayerState] = []
        for blk, ffn, st in zip(self.blocks, self.ffns, states):
            y, st_next = _saryu_block_step(blk, x, st)
            x = x + y
            x = x + ffn(x)
            new_states.append(st_next)
        return self.out_norm(x), new_states


class GRUEpisodeMemory(nn.Module):
    """Matched pre-norm + residual GRU episode memory (Arm C control, fair baseline vs Saryu)."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        mem_dim: int = 128,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.mem_dim = mem_dim
        self.n_layers = n_layers

        self.in_proj = nn.Linear(latent_dim + action_dim, mem_dim)
        self.lns = nn.ModuleList([nn.LayerNorm(mem_dim) for _ in range(n_layers)])
        self.rnns = nn.ModuleList([nn.GRU(mem_dim, mem_dim, batch_first=True) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([SwiGLU(mem_dim, mult=2) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(mem_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> list[torch.Tensor]:
        return [torch.zeros(1, batch_size, self.mem_dim, device=device, dtype=dtype) for _ in range(self.n_layers)]

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=z_seq.device.type, enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for ln, rnn, ffn in zip(self.lns, self.rnns, self.ffns):
                y, _ = rnn(ln(x))
                x = x + y
                x = x + ffn(x)
            return self.out_norm(x)

    def step(
        self,
        z_t: torch.Tensor,
        a_prev_t: torch.Tensor,
        states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.in_proj(torch.cat([z_t.float(), a_prev_t.float()], dim=-1)).unsqueeze(1)  # [B, 1, D]
        new_states: list[torch.Tensor] = []
        for ln, rnn, ffn, st in zip(self.lns, self.rnns, self.ffns, states):
            y, st_next = rnn(ln(x), st)
            x = x + y
            x = x + ffn(x)
            new_states.append(st_next)
        return self.out_norm(x[:, 0]), new_states

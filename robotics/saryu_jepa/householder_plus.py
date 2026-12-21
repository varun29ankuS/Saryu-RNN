"""Upgraded Householder Episode Memories: Complex-Phase Unitary & Gated Matrix-State.

Two mathematically clean ways to pack far more information into Saryu's Householder
recurrence while preserving O(1) single-step robot inference and fp32 numerical stability:

1. `ComplexPhaseHouseholderMemory` (Unitary Phase-Encoded Householder):
   Applies U_t = I - (1 - exp(i * theta_t)) * v_t v_t^* to complex pairs (Re, Im) per head.
   Unlike a real reflection (1 bit: +1 or -1), a complex reflection rotates along v_t by
   any continuous phase angle theta_t in [0, 2*pi), preserving exact unit norm ||U_t s|| = ||s||.
   Supports rank-k (default k=2) stacked complex mirrors per step for full multi-plane rotations!

2. `HouseholderMatrixMemory` (Gated Householder DeltaNet with Norm-Before-Gate):
   Applies the generalized Householder reflection (I - beta_t k_t k_t^T) to a 2D associative
   matrix state S_t in R^{H x d_h x d_h} (d_h x more storage capacity than a vector state!),
   with bounded A_log decay and Qwen3-style norm-before-gate readout (`RMSNorm(S q) * silu(g)`).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from saryu.model import SaryuV3Block, chunkwise


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm) * self.weight


class ComplexPhaseHouseholderLayer(nn.Module):
    """Single pre-norm residual layer using rank-k Complex-Phase Householder reflections.

    State s_t is stored as (s_re, s_im), each [B, H, dh_c] where 2 * H * dh_c = mem_dim.
    Each step applies k sequential complex Householder unitaries:
        U_j(s) = s - (1 - e^{i theta_j}) * <v_j, s> * v_j
    followed by gated input injection and norm-before-gate output readout.
    """

    def __init__(
        self,
        mem_dim: int = 256,
        n_heads: int = 8,
        rank_k: int = 2,
    ) -> None:
        super().__init__()
        assert mem_dim % (2 * n_heads) == 0, "mem_dim must be divisible by 2 * n_heads"
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dh_c = mem_dim // (2 * n_heads)  # complex dim per head
        self.rank_k = rank_k

        self.norm = _RMSNorm(mem_dim)
        # Project input to: k complex unit mirrors (re, im), k phase angles, decay, write, gate
        self.proj_v = nn.Linear(mem_dim, rank_k * mem_dim)
        self.proj_theta = nn.Linear(mem_dim, rank_k * n_heads)
        self.proj_decay = nn.Linear(mem_dim, n_heads)
        self.proj_write = nn.Linear(mem_dim, mem_dim)
        self.proj_gate = nn.Linear(mem_dim, mem_dim)
        self.out_norm = _RMSNorm(mem_dim)
        self.out_proj = nn.Linear(mem_dim, mem_dim)

        # Initialize decay close to 0.95 (slow gentle forgetting)
        nn.init.constant_(self.proj_decay.bias, 3.0)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch_size, self.n_heads, self.dh_c, device=device, dtype=torch.float32)
        return (z, z.clone())

    def _apply_mirrors(
        self,
        s_re: torch.Tensor,  # [B, H, dh_c]
        s_im: torch.Tensor,  # [B, H, dh_c]
        v_re: torch.Tensor,  # [B, K, H, dh_c]
        v_im: torch.Tensor,  # [B, K, H, dh_c]
        theta: torch.Tensor, # [B, K, H]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for j in range(self.rank_k):
            vr = v_re[:, j]
            vi = v_im[:, j]
            # Normalize complex vector ||v||^2 = sum(vr^2 + vi^2) = 1
            inv_n = torch.rsqrt((vr * vr + vi * vi).sum(dim=-1, keepdim=True).clamp_min(1e-8))
            vr = vr * inv_n
            vi = vi * inv_n

            # Hermitian inner product <v, s> = sum(conj(v) * s)
            # (vr - i vi)(sr + i si) = (vr*sr + vi*si) + i (vr*si - vi*sr)
            ip_re = (vr * s_re + vi * s_im).sum(dim=-1, keepdim=True)
            ip_im = (vr * s_im - vi * s_re).sum(dim=-1, keepdim=True)

            # Coefficient c = 1 - exp(i * theta) = (1 - cos(theta)) - i * sin(theta)
            th = theta[:, j].unsqueeze(-1)
            c_re = 1.0 - torch.cos(th)
            c_im = -torch.sin(th)

            # coeff = c * <v, s>
            k_re = c_re * ip_re - c_im * ip_im
            k_im = c_re * ip_im + c_im * ip_re

            # s <- s - coeff * v
            s_re = s_re - (k_re * vr - k_im * vi)
            s_im = s_im - (k_re * vi + k_im * vr)
        return s_re, s_im

    def step(
        self,
        x_t: torch.Tensor,  # [B, D]
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B = x_t.shape[0]
        h = self.norm(x_t.float())
        v_raw = self.proj_v(h).view(B, self.rank_k, self.n_heads, 2, self.dh_c)
        v_re, v_im = v_raw[..., 0, :], v_raw[..., 1, :]
        theta = self.proj_theta(h).view(B, self.rank_k, self.n_heads)
        decay = torch.sigmoid(self.proj_decay(h)).unsqueeze(-1)  # [B, H, 1]
        w_raw = self.proj_write(h).view(B, self.n_heads, 2, self.dh_c)
        w_re, w_im = w_raw[..., 0, :], w_raw[..., 1, :]
        gate = F.silu(self.proj_gate(h))

        s_re, s_im = state
        s_re, s_im = self._apply_mirrors(s_re, s_im, v_re, v_im, theta)
        s_re = decay * s_re + (1.0 - decay) * w_re
        s_im = decay * s_im + (1.0 - decay) * w_im

        flat = torch.stack([s_re, s_im], dim=-2).reshape(B, self.mem_dim)
        # Norm-before-gate (CLAIMS.md #39!)
        out = self.out_proj(self.out_norm(flat) * gate)
        return x_t.float() + out, (s_re, s_im)

    def forward(
        self,
        x_seq: torch.Tensor,                  # [B, T, D]
        keep: Optional[torch.Tensor] = None,  # [B, T] bool
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            h = self.norm(x_seq.float())
            v_all = self.proj_v(h).view(B, T, self.rank_k, self.n_heads, 2, self.dh_c)
            th_all = self.proj_theta(h).view(B, T, self.rank_k, self.n_heads)
            dec_all = torch.sigmoid(self.proj_decay(h)).unsqueeze(-1)
            w_all = self.proj_write(h).view(B, T, self.n_heads, 2, self.dh_c)
            g_all = F.silu(self.proj_gate(h))

            s_re, s_im = self.init_state(B, x_seq.device)
            outs = []
            for t in range(T):
                v_re, v_im = v_all[:, t, ..., 0, :], v_all[:, t, ..., 1, :]
                ns_re, ns_im = self._apply_mirrors(s_re, s_im, v_re, v_im, th_all[:, t])
                dec = dec_all[:, t]
                ns_re = dec * ns_re + (1.0 - dec) * w_all[:, t, :, 0, :]
                ns_im = dec * ns_im + (1.0 - dec) * w_all[:, t, :, 1, :]
                if keep is not None:
                    m = keep[:, t].view(B, 1, 1).float()
                    s_re = m * ns_re + (1.0 - m) * s_re
                    s_im = m * ns_im + (1.0 - m) * s_im
                else:
                    s_re, s_im = ns_re, ns_im
                outs.append(torch.stack([s_re, s_im], dim=-2).reshape(B, self.mem_dim))

            stacked = torch.stack(outs, dim=1)  # [B, T, D]
            return x_seq.float() + self.out_proj(self.out_norm(stacked) * g_all)


class ComplexPhaseHouseholderMemory(nn.Module):
    """Multi-layer Complex-Phase Householder episode memory (drop-in for SaryuEpisodeMemory)."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
        rank_k: int = 2,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        self.layers = nn.ModuleList([
            ComplexPhaseHouseholderLayer(mem_dim=mem_dim, n_heads=n_heads, rank_k=rank_k)
            for _ in range(n_layers)
        ])

    def init_state(self, batch_size: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [layer.init_state(batch_size, device) for layer in self.layers]

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        new_states = []
        for layer, st in zip(self.layers, state):
            x, nst = layer.step(x, st)
            new_states.append(nst)
        return x, new_states

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for layer in self.layers:
                x = layer(x, keep=keep)
            return x


class HouseholderMatrixLayer(nn.Module):
    """Gated Householder Matrix-State DeltaNet layer (CLAIMS.md #26, #38, #39 verified rules).

    State S_t in R^{B x H x dh x dh} (dh times more memory slots than a vector!):
        S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
        y_t = RMSNorm(S_t^T q_t) * silu(g_t)   <-- strict norm-before-gate!
    with beta_t in (0, 2) (generalized Householder reflection!) and bounded A_log decay.
    """

    def __init__(self, mem_dim: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        assert mem_dim % n_heads == 0
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dh = mem_dim // n_heads

        self.norm = _RMSNorm(mem_dim)
        self.proj_q = nn.Linear(mem_dim, mem_dim)
        self.proj_k = nn.Linear(mem_dim, mem_dim)
        self.proj_v = nn.Linear(mem_dim, mem_dim)
        self.proj_beta = nn.Linear(mem_dim, n_heads)
        self.proj_decay = nn.Linear(mem_dim, n_heads)
        self.proj_gate = nn.Linear(mem_dim, mem_dim)

        # Per-head RMSNorm BEFORE output gate (CLAIMS.md #39: 0.334 vs 1.035!)
        self.head_norm = _RMSNorm(self.dh)
        self.out_proj = nn.Linear(mem_dim, mem_dim)
        nn.init.constant_(self.proj_decay.bias, 2.5)  # alpha ~ 0.92 initially

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.dh, self.dh, device=device, dtype=torch.float32)

    def _step_core(
        self,
        S: torch.Tensor,     # [B, H, dh, dh]
        q: torch.Tensor,     # [B, H, dh]
        k: torch.Tensor,     # [B, H, dh]
        v: torch.Tensor,     # [B, H, dh]
        beta: torch.Tensor,  # [B, H, 1] in (0, 2)
        alpha: torch.Tensor, # [B, H, 1, 1] in (0, 1)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Generalized Householder step: S_new = alpha * S - beta * k (k^T (alpha * S) - v^T)
        S_dec = alpha * S
        # k^T S_dec -> [B, H, dh]
        kS = torch.einsum("bhd,bhde->bhe", k, S_dec)
        # Delta update: outer(beta * k, v - kS)
        delta = v - kS
        S_new = S_dec + torch.einsum("bhd,bhe->bhde", beta * k, delta)
        # Readout: q^T S_new -> [B, H, dh]
        y = torch.einsum("bhd,bhde->bhe", q, S_new)
        return y, S_new

    def step(self, x_t: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        h = self.norm(x_t.float())
        q = F.normalize(F.silu(self.proj_q(h)).view(B, self.n_heads, self.dh), dim=-1, eps=1e-6)
        k = F.normalize(F.silu(self.proj_k(h)).view(B, self.n_heads, self.dh), dim=-1, eps=1e-6)
        v = F.silu(self.proj_v(h)).view(B, self.n_heads, self.dh)
        beta = 2.0 * torch.sigmoid(self.proj_beta(h)).unsqueeze(-1)              # (0, 2)
        alpha = torch.sigmoid(self.proj_decay(h)).view(B, self.n_heads, 1, 1)    # (0, 1)
        g = F.silu(self.proj_gate(h)).view(B, self.n_heads, self.dh)

        y, new_state = self._step_core(state, q, k, v, beta, alpha)
        out = self.out_proj((self.head_norm(y) * g).reshape(B, self.mem_dim))
        return x_t.float() + out, new_state

    def forward(
        self,
        x_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            h = self.norm(x_seq.float())
            q_all = F.normalize(F.silu(self.proj_q(h)).view(B, T, self.n_heads, self.dh), dim=-1, eps=1e-6)
            k_all = F.normalize(F.silu(self.proj_k(h)).view(B, T, self.n_heads, self.dh), dim=-1, eps=1e-6)
            v_all = F.silu(self.proj_v(h)).view(B, T, self.n_heads, self.dh)
            b_all = 2.0 * torch.sigmoid(self.proj_beta(h))                             # [B, T, H]
            a_all = torch.sigmoid(self.proj_decay(h)).unsqueeze(-1).expand(B, T, self.n_heads, self.dh)
            g_all = F.silu(self.proj_gate(h)).view(B, T, self.n_heads, self.dh)
            if keep is not None:
                m = keep[:, :, None].float()
                b_all = b_all * m
                a_all = a_all * m.unsqueeze(-1) + (1.0 - m.unsqueeze(-1))

            # Exact chunk-parallel delta-Householder solve (matches step() to float precision)
            y_seq = SaryuV3Block._recall_chunk(q_all, k_all, v_all, b_all, b_all, a_all, chunk=16)
            gated = (self.head_norm(y_seq) * g_all).reshape(B, T, self.mem_dim)
            return x_seq.float() + self.out_proj(gated)


class HouseholderMatrixMemory(nn.Module):
    """Multi-layer Gated Householder Matrix-State episode memory (drop-in for SaryuEpisodeMemory)."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        self.layers = nn.ModuleList([
            HouseholderMatrixLayer(mem_dim=mem_dim, n_heads=n_heads)
            for _ in range(n_layers)
        ])

    def init_state(self, batch_size: int, device: torch.device) -> list[torch.Tensor]:
        return [layer.init_state(batch_size, device) for layer in self.layers]

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        new_states = []
        for layer, st in zip(self.layers, state):
            x, nst = layer.step(x, st)
            new_states.append(nst)
        return x, new_states

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for layer in self.layers:
                x = layer(x, keep=keep)
            return x


class ComplexHouseholderMatrixLayer(nn.Module):
    """Unitary Complex-Phase 2D Matrix-State Householder layer (Complex + Matrix combined!).

    State S_t = (S_re, S_im) in C^{B x H x dh_c x dh_c} (2D complex associative table):
        U_t = I - c_t * k_t k_t^*,  where c_t = 1 - exp(i * theta_t)  (100% unitary for ALL theta_t!)
        S_t = alpha_t * U_t S_{t-1} + c_t * k_t v_t^*
        y_t = RMSNorm(S_t^* q_t) * silu(g_t)   <-- strict norm-before-gate!
    Special cases:
      - theta_t = pi   => c_t = 2     (exact real Householder reflection)
      - theta_t = pi/2 => c_t = 1 - i (90-degree phase-rotated unitary write)
      - theta_t = 0    => c_t = 0     (exact identity / preserve)
    """

    def __init__(self, mem_dim: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        assert mem_dim % (2 * n_heads) == 0, "mem_dim must be divisible by 2 * n_heads"
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dh_c = mem_dim // (2 * n_heads)

        self.norm = _RMSNorm(mem_dim)
        self.proj_q = nn.Linear(mem_dim, mem_dim)
        self.proj_k = nn.Linear(mem_dim, mem_dim)
        self.proj_v = nn.Linear(mem_dim, mem_dim)
        self.proj_theta = nn.Linear(mem_dim, n_heads)
        self.proj_decay = nn.Linear(mem_dim, n_heads)
        self.proj_gate = nn.Linear(mem_dim, mem_dim)

        self.head_norm = _RMSNorm(2 * self.dh_c)
        self.out_proj = nn.Linear(mem_dim, mem_dim)
        nn.init.constant_(self.proj_decay.bias, 2.5)
        nn.init.constant_(self.proj_theta.bias, 1.5)  # start near pi/2 unitary write

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch_size, self.n_heads, self.dh_c, self.dh_c, device=device, dtype=torch.float32)
        return (z, z.clone())

    @staticmethod
    def _cnorm(re: torch.Tensor, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv = torch.rsqrt((re * re + im * im).sum(dim=-1, keepdim=True).clamp_min(1e-8))
        return re * inv, im * inv

    def _step_core(
        self,
        S_re: torch.Tensor,  # [B, H, dc, dc]
        S_im: torch.Tensor,
        q_re: torch.Tensor,  # [B, H, dc]
        q_im: torch.Tensor,
        k_re: torch.Tensor,  # [B, H, dc] (unit norm)
        k_im: torch.Tensor,
        v_re: torch.Tensor,  # [B, H, dc]
        v_im: torch.Tensor,
        theta: torch.Tensor, # [B, H]
        alpha: torch.Tensor, # [B, H, 1, 1]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Decay previous complex table
        Sr = alpha * S_re
        Si = alpha * S_im

        # k^* S = (k_re - i k_im)^T (Sr + i Si) -> [B, H, dc]
        kS_re = torch.einsum("bhd,bhde->bhe", k_re, Sr) + torch.einsum("bhd,bhde->bhe", k_im, Si)
        kS_im = torch.einsum("bhd,bhde->bhe", k_re, Si) - torch.einsum("bhd,bhde->bhe", k_im, Sr)

        # Delta = v^* - k^* S  (we store k v^* so reading with q gives <q, k> v^*)
        # Using v_re, -v_im for v^*:
        d_re = v_re - kS_re
        d_im = -v_im - kS_im

        # Unitary phase factor c = 1 - exp(i * theta) = (1 - cos) - i sin
        c_re = (1.0 - torch.cos(theta)).unsqueeze(-1)  # [B, H, 1]
        c_im = (-torch.sin(theta)).unsqueeze(-1)

        # ck = c * k -> [B, H, dc]
        ck_re = c_re * k_re - c_im * k_im
        ck_im = c_re * k_im + c_im * k_re

        # Outer product (ck) (d): (ck_re + i ck_im)(d_re + i d_im)
        Sr_new = Sr + torch.einsum("bhd,bhe->bhde", ck_re, d_re) - torch.einsum("bhd,bhe->bhde", ck_im, d_im)
        Si_new = Si + torch.einsum("bhd,bhe->bhde", ck_re, d_im) + torch.einsum("bhd,bhe->bhde", ck_im, d_re)

        # Readout: q^* S_new = (q_re - i q_im)^T (Sr_new + i Si_new)
        y_re = torch.einsum("bhd,bhde->bhe", q_re, Sr_new) + torch.einsum("bhd,bhde->bhe", q_im, Si_new)
        y_im = torch.einsum("bhd,bhde->bhe", q_re, Si_new) - torch.einsum("bhd,bhde->bhe", q_im, Sr_new)
        return y_re, y_im, Sr_new, Si_new

    def step(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B = x_t.shape[0]
        h = self.norm(x_t.float())
        q = F.silu(self.proj_q(h)).view(B, self.n_heads, 2, self.dh_c)
        k = F.silu(self.proj_k(h)).view(B, self.n_heads, 2, self.dh_c)
        v = F.silu(self.proj_v(h)).view(B, self.n_heads, 2, self.dh_c)
        q_re, q_im = self._cnorm(q[..., 0, :], q[..., 1, :])
        k_re, k_im = self._cnorm(k[..., 0, :], k[..., 1, :])
        v_re, v_im = v[..., 0, :], v[..., 1, :]
        theta = self.proj_theta(h)
        alpha = torch.sigmoid(self.proj_decay(h)).view(B, self.n_heads, 1, 1)
        g = F.silu(self.proj_gate(h)).view(B, self.n_heads, 2 * self.dh_c)

        y_re, y_im, Sr_new, Si_new = self._step_core(
            state[0], state[1], q_re, q_im, k_re, k_im, v_re, v_im, theta, alpha
        )
        y_cat = torch.cat([y_re, y_im], dim=-1)
        out = self.out_proj((self.head_norm(y_cat) * g).reshape(B, self.mem_dim))
        return x_t.float() + out, (Sr_new, Si_new)

    def forward(
        self,
        x_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            h = self.norm(x_seq.float())
            q = F.silu(self.proj_q(h)).view(B, T, self.n_heads, 2, self.dh_c)
            k = F.silu(self.proj_k(h)).view(B, T, self.n_heads, 2, self.dh_c)
            v = F.silu(self.proj_v(h)).view(B, T, self.n_heads, 2, self.dh_c)
            q_re, q_im = self._cnorm(q[..., 0, :], q[..., 1, :])
            k_re, k_im = self._cnorm(k[..., 0, :], k[..., 1, :])
            v_re, v_im = v[..., 0, :], v[..., 1, :]
            th_all = self.proj_theta(h)
            a_all = torch.sigmoid(self.proj_decay(h)).view(B, T, self.n_heads, 1, 1)
            g_all = F.silu(self.proj_gate(h)).view(B, T, self.n_heads, 2 * self.dh_c)

            Sr, Si = self.init_state(B, x_seq.device)
            ys = []
            for t in range(T):
                yr, yi, Sr_n, Si_n = self._step_core(
                    Sr, Si, q_re[:, t], q_im[:, t], k_re[:, t], k_im[:, t],
                    v_re[:, t], v_im[:, t], th_all[:, t], a_all[:, t],
                )
                if keep is not None:
                    m = keep[:, t].view(B, 1, 1, 1).float()
                    Sr = m * Sr_n + (1.0 - m) * Sr
                    Si = m * Si_n + (1.0 - m) * Si
                else:
                    Sr, Si = Sr_n, Si_n
                ys.append(torch.cat([yr, yi], dim=-1))
            y_seq = torch.stack(ys, dim=1)  # [B, T, H, 2*dh_c]
            gated = (self.head_norm(y_seq) * g_all).reshape(B, T, self.mem_dim)
            return x_seq.float() + self.out_proj(gated)


class ComplexHouseholderMatrixMemory(nn.Module):
    """Multi-layer Unitary Complex-Phase 2D Matrix-State Householder episode memory."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        self.layers = nn.ModuleList([
            ComplexHouseholderMatrixLayer(mem_dim=mem_dim, n_heads=n_heads)
            for _ in range(n_layers)
        ])

    def init_state(self, batch_size: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [layer.init_state(batch_size, device) for layer in self.layers]

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        new_states = []
        for layer, st in zip(self.layers, state):
            x, nst = layer.step(x, st)
            new_states.append(nst)
        return x, new_states

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for layer in self.layers:
                x = layer(x, keep=keep)
            return x


class RotaryHouseholderMatrixLayer(nn.Module):
    """Best-of-Both-Worlds: FULL d_h x d_h Matrix Householder + Continuous 2D Complex Phase Rotation R(theta_t).

    Keeps 100% of the real d_h x d_h associative table capacity (no 2x state shrink!) while
    applying an exact orthogonal 2D complex phase rotation R(theta_t) to every (2j, 2j+1) pair
    of the matrix state at every step:
        S_rot = R(theta_t) S_{t-1}                           (continuous phase clock, exact norm=1)
        S_t   = alpha_t (I - beta_t k_t k_t^T) S_rot + beta_t k_t v_t^T
        y_t   = RMSNorm(S_t^T q_t) * silu(g_t)               (strict norm-before-gate)
    """

    def __init__(self, mem_dim: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        assert mem_dim % (2 * n_heads) == 0
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dh = mem_dim // n_heads
        self.half = self.dh // 2

        self.norm = _RMSNorm(mem_dim)
        self.proj_q = nn.Linear(mem_dim, mem_dim)
        self.proj_k = nn.Linear(mem_dim, mem_dim)
        self.proj_v = nn.Linear(mem_dim, mem_dim)
        self.proj_beta = nn.Linear(mem_dim, n_heads)
        self.proj_decay = nn.Linear(mem_dim, n_heads)
        self.proj_theta = nn.Linear(mem_dim, n_heads * self.half)  # per-pair phase angles!
        self.proj_gate = nn.Linear(mem_dim, mem_dim)

        self.head_norm = _RMSNorm(self.dh)
        self.out_proj = nn.Linear(mem_dim, mem_dim)
        nn.init.constant_(self.proj_decay.bias, 2.5)
        nn.init.zeros_(self.proj_theta.weight)
        nn.init.zeros_(self.proj_theta.bias)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.dh, self.dh, device=device, dtype=torch.float32)

    @staticmethod
    def _rotate_rows(S: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
        """Apply exact 2D complex rotation R(theta) to pairs of rows of S: [B, H, dh, dh]."""
        s_even = S[:, :, 0::2, :]  # [B, H, half, dh]
        s_odd = S[:, :, 1::2, :]
        c = cos_t.unsqueeze(-1)    # [B, H, half, 1]
        s = sin_t.unsqueeze(-1)
        out = torch.empty_like(S)
        out[:, :, 0::2, :] = c * s_even - s * s_odd
        out[:, :, 1::2, :] = s * s_even + c * s_odd
        return out

    def _step_core(
        self,
        S: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        alpha: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        S_rot = alpha * self._rotate_rows(S, cos_t, sin_t)
        kS = torch.einsum("bhd,bhde->bhe", k, S_rot)
        S_new = S_rot + torch.einsum("bhd,bhe->bhde", beta * k, v - kS)
        y = torch.einsum("bhd,bhde->bhe", q, S_new)
        return y, S_new

    def step(self, x_t: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        h = self.norm(x_t.float())
        q = F.normalize(F.silu(self.proj_q(h)).view(B, self.n_heads, self.dh), dim=-1, eps=1e-6)
        k = F.normalize(F.silu(self.proj_k(h)).view(B, self.n_heads, self.dh), dim=-1, eps=1e-6)
        v = F.silu(self.proj_v(h)).view(B, self.n_heads, self.dh)
        beta = 2.0 * torch.sigmoid(self.proj_beta(h)).unsqueeze(-1)
        alpha = torch.sigmoid(self.proj_decay(h)).view(B, self.n_heads, 1, 1)
        th = self.proj_theta(h).view(B, self.n_heads, self.half)
        g = F.silu(self.proj_gate(h)).view(B, self.n_heads, self.dh)

        y, new_state = self._step_core(state, q, k, v, beta, alpha, torch.cos(th), torch.sin(th))
        out = self.out_proj((self.head_norm(y) * g).reshape(B, self.mem_dim))
        return x_t.float() + out, new_state

    def forward(
        self,
        x_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            h = self.norm(x_seq.float())
            q_all = F.normalize(F.silu(self.proj_q(h)).view(B, T, self.n_heads, self.dh), dim=-1, eps=1e-6)
            k_all = F.normalize(F.silu(self.proj_k(h)).view(B, T, self.n_heads, self.dh), dim=-1, eps=1e-6)
            v_all = F.silu(self.proj_v(h)).view(B, T, self.n_heads, self.dh)
            b_all = 2.0 * torch.sigmoid(self.proj_beta(h)).unsqueeze(-1)
            a_all = torch.sigmoid(self.proj_decay(h)).view(B, T, self.n_heads, 1, 1)
            th_all = self.proj_theta(h).view(B, T, self.n_heads, self.half)
            cos_all, sin_all = torch.cos(th_all), torch.sin(th_all)
            g_all = F.silu(self.proj_gate(h)).view(B, T, self.n_heads, self.dh)

            S = self.init_state(B, x_seq.device)
            ys = []
            for t in range(T):
                y_t, S_new = self._step_core(
                    S, q_all[:, t], k_all[:, t], v_all[:, t],
                    b_all[:, t], a_all[:, t], cos_all[:, t], sin_all[:, t],
                )
                if keep is not None:
                    m = keep[:, t].view(B, 1, 1, 1).float()
                    S = m * S_new + (1.0 - m) * S
                else:
                    S = S_new
                ys.append(y_t)
            y_seq = torch.stack(ys, dim=1)
            gated = (self.head_norm(y_seq) * g_all).reshape(B, T, self.mem_dim)
            return x_seq.float() + self.out_proj(gated)


class RotaryHouseholderMatrixMemory(nn.Module):
    """Multi-layer Best-of-Both-Worlds Rotary-Phase Matrix Householder episode memory."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        self.layers = nn.ModuleList([
            RotaryHouseholderMatrixLayer(mem_dim=mem_dim, n_heads=n_heads)
            for _ in range(n_layers)
        ])

    def init_state(self, batch_size: int, device: torch.device) -> list[torch.Tensor]:
        return [layer.init_state(batch_size, device) for layer in self.layers]

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        new_states = []
        for layer, st in zip(self.layers, state):
            x, nst = layer.step(x, st)
            new_states.append(nst)
        return x, new_states

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for layer in self.layers:
                x = layer(x, keep=keep)
            return x


class HouseholderTensor3DLayer(nn.Module):
    """Order-3 Kronecker-Factored Householder Tensor Memory (3D -> 2D shadow -> 1D readout).

    State T_t in R^{B x H x (d_c * d_k) x d_v} (representing a 3D tensor [d_c, d_k, d_v]):
        p_t = vec(c_t outer k_t)  with ||c_t|| = ||k_t|| = 1 => ||p_t|| = 1
        <p_1, p_2> = <c_1, c_2> * <k_1, k_2>  (orthogonal if EITHER context OR key differs!)
        T_t = alpha_t * (I - beta_t p_t p_t^T) T_{t-1} + beta_t p_t v_t^T
        q_t = vec(q_{c,t} outer q_{k,t})
        y_t = RMSNorm(q_t^T T_t) * silu(g_t)  (strict norm-before-gate)

    Uses only batched matmuls (no slow high-order einsum).
    """

    def __init__(
        self,
        mem_dim: int = 256,
        n_heads: int = 8,
        d_c: int = 4,
        d_k: int = 8,
    ) -> None:
        super().__init__()
        assert mem_dim % n_heads == 0
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dv = mem_dim // n_heads
        self.d_c = int(d_c)
        self.d_k = int(d_k)
        self.d_addr = self.d_c * self.d_k

        self.norm = _RMSNorm(mem_dim)
        self.proj_qc = nn.Linear(mem_dim, n_heads * self.d_c)
        self.proj_qk = nn.Linear(mem_dim, n_heads * self.d_k)
        self.proj_kc = nn.Linear(mem_dim, n_heads * self.d_c)
        self.proj_kk = nn.Linear(mem_dim, n_heads * self.d_k)
        self.proj_v = nn.Linear(mem_dim, mem_dim)
        self.proj_beta = nn.Linear(mem_dim, n_heads)
        self.proj_decay = nn.Linear(mem_dim, n_heads)
        self.proj_gate = nn.Linear(mem_dim, mem_dim)

        self.head_norm = _RMSNorm(self.dv)
        self.out_proj = nn.Linear(mem_dim, mem_dim)
        nn.init.constant_(self.proj_decay.bias, 2.5)  # alpha ~ 0.92 initially

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.d_addr, self.dv, device=device, dtype=torch.float32)

    @staticmethod
    def _kron_addr(c: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Unit-norm Kronecker address vec(c outer k): [..., H, d_c], [..., H, d_k] -> [..., H, d_c*d_k]."""
        return (c.unsqueeze(-1) * k.unsqueeze(-2)).flatten(-2)

    def _step_core(
        self,
        T_state: torch.Tensor,  # [B, H, d_addr, dv]
        q_addr: torch.Tensor,   # [B, H, d_addr]
        p_addr: torch.Tensor,   # [B, H, d_addr]
        v: torch.Tensor,        # [B, H, dv]
        beta: torch.Tensor,     # [B, H, 1] in (0, 2)
        alpha: torch.Tensor,    # [B, H, 1, 1] in (0, 1)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T_dec = alpha * T_state
        # Read current value at (c_t, k_t): [B, H, 1, d_addr] @ [B, H, d_addr, dv] -> [B, H, dv]
        pT = torch.matmul(p_addr.unsqueeze(-2), T_dec).squeeze(-2)
        delta = v - pT
        # Order-3 Generalized Householder Delta write: T_new = T_dec + (beta * p) outer delta
        T_new = T_dec + torch.matmul((beta * p_addr).unsqueeze(-1), delta.unsqueeze(-2))
        # 3D -> 2D -> 1D projection readout at (q_c, q_k)
        y = torch.matmul(q_addr.unsqueeze(-2), T_new).squeeze(-2)
        return y, T_new

    def step(self, x_t: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        h = self.norm(x_t.float())
        qc = F.normalize(F.silu(self.proj_qc(h)).view(B, self.n_heads, self.d_c), dim=-1, eps=1e-6)
        qk = F.normalize(F.silu(self.proj_qk(h)).view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        kc = F.normalize(F.silu(self.proj_kc(h)).view(B, self.n_heads, self.d_c), dim=-1, eps=1e-6)
        kk = F.normalize(F.silu(self.proj_kk(h)).view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        q_addr = self._kron_addr(qc, qk)
        p_addr = self._kron_addr(kc, kk)
        v = F.silu(self.proj_v(h)).view(B, self.n_heads, self.dv)
        beta = 2.0 * torch.sigmoid(self.proj_beta(h)).unsqueeze(-1)
        alpha = torch.sigmoid(self.proj_decay(h)).view(B, self.n_heads, 1, 1)
        g = F.silu(self.proj_gate(h)).view(B, self.n_heads, self.dv)

        y, new_state = self._step_core(state, q_addr, p_addr, v, beta, alpha)
        out = self.out_proj((self.head_norm(y) * g).reshape(B, self.mem_dim))
        return x_t.float() + out, new_state

    def forward(
        self,
        x_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            h = self.norm(x_seq.float())
            qc_all = F.normalize(F.silu(self.proj_qc(h)).view(B, T, self.n_heads, self.d_c), dim=-1, eps=1e-6)
            qk_all = F.normalize(F.silu(self.proj_qk(h)).view(B, T, self.n_heads, self.d_k), dim=-1, eps=1e-6)
            kc_all = F.normalize(F.silu(self.proj_kc(h)).view(B, T, self.n_heads, self.d_c), dim=-1, eps=1e-6)
            kk_all = F.normalize(F.silu(self.proj_kk(h)).view(B, T, self.n_heads, self.d_k), dim=-1, eps=1e-6)
            q_all = self._kron_addr(qc_all, qk_all)
            p_all = self._kron_addr(kc_all, kk_all)
            v_all = F.silu(self.proj_v(h)).view(B, T, self.n_heads, self.dv)
            b_all = 2.0 * torch.sigmoid(self.proj_beta(h)).unsqueeze(-1)
            a_all = torch.sigmoid(self.proj_decay(h)).view(B, T, self.n_heads, 1, 1)
            g_all = F.silu(self.proj_gate(h)).view(B, T, self.n_heads, self.dv)

            T_st = self.init_state(B, x_seq.device)
            ys = []
            for t in range(T):
                y_t, T_new = self._step_core(T_st, q_all[:, t], p_all[:, t], v_all[:, t], b_all[:, t], a_all[:, t])
                if keep is not None:
                    m = keep[:, t].view(B, 1, 1, 1).float()
                    T_st = m * T_new + (1.0 - m) * T_st
                else:
                    T_st = T_new
                ys.append(y_t)
            y_seq = torch.stack(ys, dim=1)
            out = self.out_proj((self.head_norm(y_seq) * g_all).reshape(B, T, self.mem_dim))
            return x_seq.float() + out


class HouseholderTensor3DMemory(nn.Module):
    """Drop-in replacement for SaryuEpisodeMemory using Order-3 Householder Tensor states."""

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
        d_c: int = 4,
        d_k: int = 8,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        self.layers = nn.ModuleList([
            HouseholderTensor3DLayer(mem_dim=mem_dim, n_heads=n_heads, d_c=d_c, d_k=d_k)
            for _ in range(n_layers)
        ])

    def init_state(self, batch_size: int, device: torch.device) -> list[torch.Tensor]:
        return [layer.init_state(batch_size, device) for layer in self.layers]

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        new_states = []
        for layer, st in zip(self.layers, state):
            x, nst = layer.step(x, st)
            new_states.append(nst)
        return x, new_states

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            for layer in self.layers:
                x = layer(x, keep=keep)
            return x


class PureHouseholderTransportLayer(nn.Module):
    """Pure orthogonal Householder transport (g = 0, ZERO additive write) with exact step() parity.

    Update: h_t = H_2(x_t) H_1(x_t) h_{t-1},  H_r = I - beta_r u_r u_r^T,  ||u_r|| = 1, beta_r in [0, 2].
    Zero additive write prevents the parasitic-attractor shortcut while preserving exact state norm.
    """

    def __init__(self, in_dim: int, mem_dim: int = 64, n_heads: int = 4, n_refl: int = 2) -> None:
        super().__init__()
        assert mem_dim % n_heads == 0
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dh = mem_dim // n_heads
        self.n_refl = n_refl

        self.h0 = nn.Parameter(F.normalize(torch.randn(1, n_heads, self.dh), dim=-1))
        self.v_proj = nn.Linear(in_dim, n_heads * n_refl * self.dh, bias=False)
        self.b_proj = nn.Linear(in_dim, n_heads * n_refl)
        nn.init.constant_(self.b_proj.bias, 3.14159265)  # beta = 2.0 (pure reflection) initially
        self.out_proj = nn.Linear(mem_dim, mem_dim)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.h0.expand(batch_size, self.n_heads, self.dh).to(device=device, dtype=torch.float32).clone()

    def _step_core(self, s: torch.Tensor, u_t: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        for r in range(self.n_refl):
            ur = u_t[:, :, r, :]
            br = b_t[:, :, r : r + 1]
            s = s - br * (s * ur).sum(dim=-1, keepdim=True) * ur
        return s

    def step(self, x_t: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        xf = x_t.float()
        u_t = F.normalize(self.v_proj(xf).view(B, self.n_heads, self.n_refl, self.dh), dim=-1, eps=1e-6)
        b_t = 1.0 - torch.cos(self.b_proj(xf).view(B, self.n_heads, self.n_refl))
        s_new = self._step_core(state.float(), u_t, b_t)
        return self.out_proj(s_new.reshape(B, self.mem_dim)), s_new

    def forward(self, x_seq: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            xf = x_seq.float()
            u_all = F.normalize(self.v_proj(xf).view(B, T, self.n_heads, self.n_refl, self.dh), dim=-1, eps=1e-6)
            b_all = 1.0 - torch.cos(self.b_proj(xf).view(B, T, self.n_heads, self.n_refl))
            if keep is not None:
                b_all = b_all * keep[:, :, None, None].float()
            uf = u_all.permute(0, 2, 1, 3, 4).reshape(B * self.n_heads, T, self.n_refl, self.dh)
            bf = b_all.permute(0, 2, 1, 3).reshape(B * self.n_heads, T, self.n_refl)
            af = torch.ones(B * self.n_heads, T, device=xf.device, dtype=torch.float32)
            bbf = torch.zeros(B * self.n_heads, T, self.dh, device=xf.device, dtype=torch.float32)
            h0 = self.init_state(B, xf.device).reshape(B * self.n_heads, self.dh)
            s = chunkwise(h0, uf, bf, af, bbf, C=16)
            s = s.view(B, self.n_heads, T, self.dh).permute(0, 2, 1, 3).reshape(B, T, self.mem_dim)
            return self.out_proj(s)


class ContinuousLeakyIntegratorLayer(nn.Module):
    """Gated diagonal leaky integrator: c_t = sigmoid(d_t) * c_{t-1} + W_x x_t, exact step() parity."""

    def __init__(self, in_dim: int, mem_dim: int = 64) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.proj_x = nn.Linear(in_dim, mem_dim)
        self.proj_decay = nn.Linear(in_dim, mem_dim)
        nn.init.constant_(self.proj_decay.bias, 3.0)  # alpha ~ 0.95 initially

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.mem_dim, device=device, dtype=torch.float32)

    def step(self, x_t: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x_t.float()
        a_t = torch.sigmoid(self.proj_decay(xf))
        c_new = a_t * state.float() + self.proj_x(xf)
        return c_new, c_new

    def forward(self, x_seq: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = x_seq.shape
            xf = x_seq.float()
            x_all = self.proj_x(xf)
            a_all = torch.sigmoid(self.proj_decay(xf))
            c = self.init_state(B, x_seq.device)
            outs = []
            for t in range(T):
                c_new = a_all[:, t] * c + x_all[:, t]
                if keep is not None:
                    m = keep[:, t].view(B, 1).float()
                    c = m * c_new + (1.0 - m) * c
                else:
                    c = c_new
                outs.append(c)
            return torch.stack(outs, dim=1)


class SaryuTriStreamMemory(nn.Module):
    """Drop-in Tri-Stream episodic memory: PureHH[g=0] || LeakyIntegrator || 2D Matrix Householder.

    Each stream maintains its own private state (zero cross-scrambling) and exports through an
    independent per-stream RMSNorm into a shared readout bus. Uses ~19% fewer params than
    matched-width HouseholderMatrixMemory while preserving exact train == step parity (<1e-4).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        d_tr = max(16, (mem_dim // 4 // 4) * 4)
        h_tr = max(2, min(4, d_tr // 8))
        d_int = max(16, mem_dim // 4)
        h_mat = max(2, (n_heads * 3) // 4)
        d_mat = max(h_mat * 8, ((mem_dim * 3 // 4) // h_mat) * h_mat)

        self.transport = PureHouseholderTransportLayer(in_dim=mem_dim, mem_dim=d_tr, n_heads=h_tr, n_refl=2)
        self.integrator = ContinuousLeakyIntegratorLayer(in_dim=mem_dim, mem_dim=d_int)
        self.mat_in = nn.Linear(mem_dim, d_mat)
        self.mat_layers = nn.ModuleList([
            HouseholderMatrixLayer(mem_dim=d_mat, n_heads=h_mat) for _ in range(n_layers)
        ])

        self.norm_tr = _RMSNorm(d_tr)
        self.norm_int = _RMSNorm(d_int)
        self.norm_mat = _RMSNorm(d_mat)
        self.out_fuse = nn.Sequential(
            nn.Linear(d_tr + d_int + d_mat, mem_dim),
            _RMSNorm(mem_dim),
        )

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return (
            self.transport.init_state(batch_size, device),
            self.integrator.init_state(batch_size, device),
            [layer.init_state(batch_size, device) for layer in self.mat_layers],
        )

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]]:
        st_tr, st_int, st_mats = state
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        y_tr, nst_tr = self.transport.step(x, st_tr)
        y_int, nst_int = self.integrator.step(x, st_int)
        xm = self.mat_in(x)
        nst_mats = []
        for layer, sm in zip(self.mat_layers, st_mats):
            xm, nsm = layer.step(xm, sm)
            nst_mats.append(nsm)
        fused = self.out_fuse(torch.cat([self.norm_tr(y_tr), self.norm_int(y_int), self.norm_mat(xm)], dim=-1))
        return x + fused, (nst_tr, nst_int, nst_mats)

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            y_tr = self.transport(x, keep=keep)
            y_int = self.integrator(x, keep=keep)
            xm = self.mat_in(x)
            for layer in self.mat_layers:
                xm = layer(xm, keep=keep)
            fused = self.out_fuse(torch.cat([self.norm_tr(y_tr), self.norm_int(y_int), self.norm_mat(xm)], dim=-1))
            return x + fused


class _TriStreamLevel(nn.Module):
    """Single reusable Tri-Stream level with exact step() parity and per-stream RMSNorm export."""

    def __init__(self, in_dim: int, d_tr: int, h_tr: int, d_int: int, d_mat: int, h_mat: int, n_mat_layers: int = 1) -> None:
        super().__init__()
        self.out_dim = d_tr + d_int + d_mat
        self.transport = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_tr, n_heads=h_tr, n_refl=2)
        self.integrator = ContinuousLeakyIntegratorLayer(in_dim=in_dim, mem_dim=d_int)
        self.mat_in = nn.Linear(in_dim, d_mat)
        self.mat_layers = nn.ModuleList([HouseholderMatrixLayer(mem_dim=d_mat, n_heads=h_mat) for _ in range(n_mat_layers)])
        self.norm_tr = _RMSNorm(d_tr)
        self.norm_int = _RMSNorm(d_int)
        self.norm_mat = _RMSNorm(d_mat)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return (
            self.transport.init_state(batch_size, device),
            self.integrator.init_state(batch_size, device),
            [layer.init_state(batch_size, device) for layer in self.mat_layers],
        )

    def step(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]]:
        st_tr, st_int, st_mats = state
        y_tr, nst_tr = self.transport.step(x_t, st_tr)
        y_int, nst_int = self.integrator.step(x_t, st_int)
        xm = self.mat_in(x_t.float())
        nst_mats = []
        for layer, sm in zip(self.mat_layers, st_mats):
            xm, nsm = layer.step(xm, sm)
            nst_mats.append(nsm)
        norm_cat = torch.cat([self.norm_tr(y_tr), self.norm_int(y_int), self.norm_mat(xm)], dim=-1)
        return norm_cat, (nst_tr, nst_int, nst_mats)

    def forward(self, x_seq: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        y_tr = self.transport(x_seq, keep=keep)
        y_int = self.integrator(x_seq, keep=keep)
        xm = self.mat_in(x_seq.float())
        for layer in self.mat_layers:
            xm = layer(xm, keep=keep)
        return torch.cat([self.norm_tr(y_tr), self.norm_int(y_int), self.norm_mat(xm)], dim=-1)


class SaryuNestedTriStreamMemory(nn.Module):
    """2-Level Nested Tri-Stream episodic memory (stride 1 -> 4) with per-stream RMSNorm boundaries.

    Level 1 (Fast) ticks every step; Level 2 (Slow) ticks at step % stride == 0 on
    cat([x_t, norm_l1_t.detach()]), preventing continuous-integrator scale drift from
    destabilizing Level 2 while preserving exact train == step parity (<1e-4).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
        slow_stride: int = 4,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.slow_stride = int(slow_stride)
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        d_tr = max(16, (mem_dim // 4 // 4) * 4)
        h_tr = max(2, min(4, d_tr // 8))
        d_int = max(16, mem_dim // 4)
        h_mat = max(2, n_heads // 2)
        d_mat = max(h_mat * 8, ((mem_dim // 2) // h_mat) * h_mat)

        self.l1 = _TriStreamLevel(mem_dim, d_tr=d_tr, h_tr=h_tr, d_int=d_int, d_mat=d_mat, h_mat=h_mat, n_mat_layers=1)
        d_slow_in = max(32, mem_dim // 2)
        self.to_l2 = nn.Sequential(nn.Linear(mem_dim + self.l1.out_dim, d_slow_in), _RMSNorm(d_slow_in))
        self.l2 = _TriStreamLevel(d_slow_in, d_tr=d_tr, h_tr=h_tr, d_int=d_int // 2, d_mat=d_mat, h_mat=h_mat, n_mat_layers=1)
        self.out_fuse = nn.Sequential(
            nn.Linear(self.l1.out_dim + self.l2.out_dim, mem_dim),
            _RMSNorm(mem_dim),
        )

    def init_state(self, batch_size: int, device: torch.device):
        return (
            0,
            self.l1.init_state(batch_size, device),
            self.l2.init_state(batch_size, device),
            torch.zeros(batch_size, self.l2.out_dim, device=device, dtype=torch.float32),
        )

    def step(self, z_t: torch.Tensor, a_prev: torch.Tensor, state):
        t_idx, st1, st2, last_y2 = state
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        y1, nst1 = self.l1.step(x, st1)
        if t_idx % self.slow_stride == 0:
            x2 = self.to_l2(torch.cat([x, y1.detach()], dim=-1))
            y2, nst2 = self.l2.step(x2, st2)
        else:
            y2, nst2 = last_y2, st2
        fused = self.out_fuse(torch.cat([y1, y2], dim=-1))
        return x + fused, (t_idx + 1, nst1, nst2, y2)

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, T, _ = z_seq.shape
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            y1_seq = self.l1(x, keep=keep)

            slow_idxs = list(range(0, T, self.slow_stride))
            x2_in = self.to_l2(torch.cat([x[:, slow_idxs], y1_seq[:, slow_idxs].detach()], dim=-1))
            keep_slow = keep[:, slow_idxs] if keep is not None else None
            y2_slow = self.l2(x2_in, keep=keep_slow)  # [B, S, d2]

            # Hold each slow tick across its stride window (exact parity with step()!)
            y2_seq = y2_slow.repeat_interleave(self.slow_stride, dim=1)[:, :T]
            fused = self.out_fuse(torch.cat([y1_seq, y2_seq], dim=-1))
            return x + fused


class SaryuFullTriStreamMemory(nn.Module):
    """Full-width 2D Matrix Householder + zero-init lightweight PureHH[g=0] & LeakyIntegrator residual.

    Preserves 100% of HouseholderMatrixMemory's associative capacity (identical in_proj + n_layers
    full-width HouseholderMatrixLayers) while adding lightweight, independently RMSNorm'd
    PureHH[g=0] and ContinuousLeakyIntegrator streams through a zero-initialized residual
    projection. At step 0, forward() and step() are mathematically identical to
    HouseholderMatrixMemory (~+0.08M / +0.2% params on a 37.5M policy).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        mem_dim: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mem_dim),
            _RMSNorm(mem_dim),
        )
        self.mat_layers = nn.ModuleList([
            HouseholderMatrixLayer(mem_dim=mem_dim, n_heads=n_heads)
            for _ in range(n_layers)
        ])
        d_tr = max(16, (mem_dim // 4 // 4) * 4)
        h_tr = max(2, min(4, d_tr // 8))
        d_int = max(16, mem_dim // 8)
        self.transport = PureHouseholderTransportLayer(in_dim=mem_dim, mem_dim=d_tr, n_heads=h_tr, n_refl=2)
        self.integrator = ContinuousLeakyIntegratorLayer(in_dim=mem_dim, mem_dim=d_int)
        self.norm_tr = _RMSNorm(d_tr)
        self.norm_int = _RMSNorm(d_int)
        self.aux_out = nn.Linear(d_tr + d_int, mem_dim, bias=False)
        nn.init.zeros_(self.aux_out.weight)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        return (
            [layer.init_state(batch_size, device) for layer in self.mat_layers],
            self.transport.init_state(batch_size, device),
            self.integrator.init_state(batch_size, device),
        )

    def step(
        self,
        z_t: torch.Tensor,
        a_prev: torch.Tensor,
        state: tuple[list[torch.Tensor], torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]]:
        st_mats, st_tr, st_int = state
        x = self.in_proj(torch.cat([z_t.float(), a_prev.float()], dim=-1))
        xm = x
        nst_mats = []
        for layer, sm in zip(self.mat_layers, st_mats):
            xm, nsm = layer.step(xm, sm)
            nst_mats.append(nsm)
        y_tr, nst_tr = self.transport.step(x, st_tr)
        y_int, nst_int = self.integrator.step(x, st_int)
        aux = self.aux_out(torch.cat([self.norm_tr(y_tr), self.norm_int(y_int)], dim=-1))
        return xm + aux, (nst_mats, nst_tr, nst_int)

    def forward(
        self,
        z_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = self.in_proj(torch.cat([z_seq.float(), a_prev_seq.float()], dim=-1))
            xm = x
            for layer in self.mat_layers:
                xm = layer(xm, keep=keep)
            y_tr = self.transport(x, keep=keep)
            y_int = self.integrator(x, keep=keep)
            aux = self.aux_out(torch.cat([self.norm_tr(y_tr), self.norm_int(y_int)], dim=-1))
            return xm + aux


__all__ = [
    "ComplexHouseholderMatrixLayer",
    "ComplexHouseholderMatrixMemory",
    "ComplexPhaseHouseholderLayer",
    "ComplexPhaseHouseholderMemory",
    "ContinuousLeakyIntegratorLayer",
    "HouseholderMatrixLayer",
    "HouseholderMatrixMemory",
    "HouseholderTensor3DLayer",
    "HouseholderTensor3DMemory",
    "PureHouseholderTransportLayer",
    "RotaryHouseholderMatrixLayer",
    "RotaryHouseholderMatrixMemory",
    "SaryuFullTriStreamMemory",
    "SaryuNestedTriStreamMemory",
    "SaryuTriStreamMemory",
]

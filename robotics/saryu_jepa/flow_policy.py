"""Saryu-Flow-JEPA: High-Accuracy (~90-95% target) Recurrent Flow-Matching JEPA Policy.

Addresses all 5 bottlenecks between ~30% and 95%+ on LIBERO while staying ~15M trainable:
  1. 5-step Rectified Flow Matching over 10-step action chunks (eliminates unimodal averaging).
  2. Frozen DINOv3 ConvNeXt-Tiny at 224x224 keeping 98 spatial patch tokens (7x7 room + 7x7 wrist)
     with direct cross-attention (millimeter grasp geometry).
  3. Full-episode Saryu Householder memory (scans from t=0 to t, stride 2, up to 400 frames) with
     exact chunk-parallel training and O(1) single-step robot inference.
  4. Token-level frozen SigLIP language cross-attention + JEPA tangent-intent conditioning.
  5. EMA weight tracking for rock-solid closed-loop grasping.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from .memory import GRUEpisodeMemory, SaryuEpisodeMemory  # noqa: E402
from .model import RMSProjector, TangentBundleMorphism  # noqa: E402


class DINOv3PatchExtractor(nn.Module):
    """Frozen DINOv3 ConvNeXt-Tiny at 224x224 -> (spatial_tokens [B, 98, 384], pooled [B, 768])."""

    def __init__(
        self,
        model_name: str = "convnext_tiny.dinov3_lvd1689m",
        pretrained: bool = True,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        import timm

        self.img_size = img_size
        self.trunk = timm.create_model(
            model_name, pretrained=pretrained, features_only=True, out_indices=(2,),
        )
        self.feat_dim = self.trunk.feature_info.channels()[0]  # 384 for convnext_tiny stage 2
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.trunk.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.trunk.eval()
        return self

    @torch.no_grad()
    def _extract_single(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = img.float()
        if x.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std
        f = self.trunk(x)[0]  # [B, 384, 14, 14] at 224x224
        pooled = f.mean(dim=(-2, -1))  # [B, 384]
        grid = F.adaptive_avg_pool2d(f, (7, 7))  # [B, 384, 7, 7]
        tokens = grid.flatten(2).transpose(1, 2)  # [B, 49, 384]
        return tokens, pooled

    @torch.no_grad()
    def forward(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (spatial_tokens [B, 98, 384], pooled [B, 768])."""
        both = torch.cat([agentview, wrist], dim=0)
        toks, pool = self._extract_single(both)
        t_av, t_wr = toks.chunk(2, dim=0)
        p_av, p_wr = pool.chunk(2, dim=0)
        return torch.cat([t_av, t_wr], dim=1), torch.cat([p_av, p_wr], dim=-1)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowActionBlock(nn.Module):
    """Pre-norm Transformer decoder block with AdaLN flow-time modulation + cross-attention."""

    def __init__(self, dim: int = 256, heads: int = 8, mlp_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_mult),
            nn.GELU(),
            nn.Linear(dim * mlp_mult, dim),
        )
        # AdaLN shift/scale from flow time + global conditioning
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        cond: torch.Tensor,
        ctx_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift, scale = self.ada(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        sa, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + sa
        ca, _ = self.cross_attn(
            self.norm2(x), ctx, ctx,
            key_padding_mask=ctx_key_padding_mask,
            need_weights=False,
        )
        x = x + ca
        x = x + self.mlp(self.norm3(x))
        return x


class SaryuFlowJEPA(nn.Module):
    """Unified Saryu-Flow-JEPA: 224x224 spatial cross-attn + full-episode Saryu + Flow Matching."""

    def __init__(
        self,
        vis_dim: int = 384,
        proprio_dim: int = 8,
        text_dim: int = 768,
        action_dim: int = 7,
        chunk_steps: int = 10,
        d_model: int = 256,
        n_flow_layers: int = 4,
        n_heads: int = 8,
        mem_type: str = "saryu",
        mem_layers: int = 2,
        mem_heads: int = 8,
        mem_chunk: int = 8,
        w_lex: Optional[torch.Tensor] = None,
        u_act: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.vis_dim = vis_dim
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.chunk_steps = chunk_steps
        self.d_model = d_model
        self.mem_type = mem_type

        # 1. Compact state encoder (pooled dual-cam 2*vis_dim + proprio -> z_t in R^{d_model})
        self.state_in = nn.Sequential(
            nn.Linear(2 * vis_dim + proprio_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, d_model),
        )
        self.projector = RMSProjector(d_model, d_model * 2, d_model)

        # 2. Full-episode recurrent memory (Saryu | GRU | none) over (z_{0:t}, a_prev_{0:t})
        if mem_type == "saryu":
            self.memory: Optional[nn.Module] = SaryuEpisodeMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
                chunk=mem_chunk,
            )
        elif mem_type == "gru":
            self.memory = GRUEpisodeMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
            )
        elif mem_type == "none":
            self.memory = None
        else:
            raise ValueError(f"Unknown mem_type {mem_type!r}")

        # 3. JEPA Tangent-Bundle language head (predicts physical state displacement m_hat)
        self.tangent_head = TangentBundleMorphism(
            text_dim=text_dim,
            latent_dim=d_model,
            mem_dim=d_model if self.memory is not None else 0,
            fiber_rank=16,
            hidden_dim=512,
            n_polarity_axes=6,
            w_lex=w_lex,
            u_act=u_act,
        )

        # 4. Context token projections for Flow-Matching cross-attention
        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, d_model), nn.LayerNorm(d_model))
        self.vis_pos = nn.Parameter(torch.randn(1, 98, d_model) * 0.02)
        self.txt_proj = nn.Sequential(nn.Linear(text_dim, d_model), nn.LayerNorm(d_model))
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.mem_token_norm = nn.LayerNorm(d_model)
        self.tan_token_norm = nn.LayerNorm(d_model)

        # 5. Rectified Flow Matching action chunk decoder
        self.act_in = nn.Linear(action_dim, d_model)
        self.act_pos = nn.Parameter(torch.randn(1, chunk_steps, d_model) * 0.02)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([FlowActionBlock(d_model, n_heads) for _ in range(n_flow_layers)])
        self.act_out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, action_dim))

    def encode_compact(self, pooled_vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Encode [..., 2*vis_dim] + [..., proprio_dim] -> z in R^{d_model}."""
        h = self.state_in(torch.cat([pooled_vis.float(), proprio.float()], dim=-1))
        return self.projector(h)

    def build_context(
        self,
        vis_tokens: torch.Tensor,      # [B, 98, vis_dim]
        txt_tokens: torch.Tensor,      # [B, L_txt, text_dim]
        txt_pad_mask: Optional[torch.Tensor],  # [B, L_txt] True = padding
        proprio: torch.Tensor,         # [B, proprio_dim]
        s_t: Optional[torch.Tensor],   # [B, d_model]
        m_hat: torch.Tensor,           # [B, d_model]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = vis_tokens.shape[0]
        v_tok = self.vis_proj(vis_tokens.float()) + self.vis_pos
        t_tok = self.txt_proj(txt_tokens.float())
        p_tok = self.proprio_proj(proprio.float()).unsqueeze(1)
        m_tok = self.tan_token_norm(m_hat.float()).unsqueeze(1)
        extra = [p_tok, m_tok]
        if s_t is not None:
            extra.append(self.mem_token_norm(s_t.float()).unsqueeze(1))
        extra_cat = torch.cat(extra, dim=1)  # [B, 2 or 3, d_model]
        ctx = torch.cat([v_tok, extra_cat, t_tok], dim=1)

        if txt_pad_mask is None:
            return ctx, None
        n_front = v_tok.shape[1] + extra_cat.shape[1]
        front_mask = torch.zeros(B, n_front, dtype=torch.bool, device=ctx.device)
        return ctx, torch.cat([front_mask, txt_pad_mask], dim=1)

    def flow_velocity(
        self,
        a_noisy: torch.Tensor,   # [B, K, 7]
        tau: torch.Tensor,       # [B] in [0, 1]
        ctx: torch.Tensor,       # [B, N_ctx, d_model]
        ctx_pad_mask: Optional[torch.Tensor],
        cond_vec: torch.Tensor,  # [B, d_model]
    ) -> torch.Tensor:
        x = self.act_in(a_noisy.float()) + self.act_pos
        cond = self.time_emb(tau) + cond_vec.float()
        for blk in self.blocks:
            x = blk(x, ctx, cond, ctx_key_padding_mask=ctx_pad_mask)
        return self.act_out(x)

    def flow_matching_loss(
        self,
        a_target: torch.Tensor,  # [B, K, 7]
        ctx: torch.Tensor,
        ctx_pad_mask: Optional[torch.Tensor],
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        B = a_target.shape[0]
        eps = torch.randn_like(a_target, dtype=torch.float32)
        # Beta(1.5, 1.0) or uniform tau in (0, 1) — uniform is clean and unbiased
        tau = torch.rand(B, device=a_target.device, dtype=torch.float32)
        t_view = tau.view(B, 1, 1)
        a_noisy = (1.0 - t_view) * eps + t_view * a_target.float()
        v_target = a_target.float() - eps
        v_pred = self.flow_velocity(a_noisy, tau, ctx, ctx_pad_mask, cond_vec)
        return F.mse_loss(v_pred, v_target)

    @torch.inference_mode()
    def sample_chunk(
        self,
        ctx: torch.Tensor,
        ctx_pad_mask: Optional[torch.Tensor],
        cond_vec: torch.Tensor,
        n_steps: int = 5,
    ) -> torch.Tensor:
        """5-step deterministic Euler integration from N(0, I) -> [B, K, 7] action chunk."""
        B = ctx.shape[0]
        a = torch.randn(B, self.chunk_steps, self.action_dim, device=ctx.device, dtype=torch.float32)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full((B,), i * dt, device=ctx.device, dtype=torch.float32)
            v = self.flow_velocity(a, tau, ctx, ctx_pad_mask, cond_vec)
            a = a + dt * v
        return a.clamp(-5.0, 5.0)


class ModelEMA:
    """Exponential Moving Average of trainable parameters for smooth closed-loop control."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.data.copy_(mb.data)

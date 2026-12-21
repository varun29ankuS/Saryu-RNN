"""Stage 5 Saryu-E2E-Flow-JEPA: End-to-End Fine-Tuned Dual FiLM-ResNet-18 + Full-Episode Saryu + Flow Matching.

Solves the frozen-vision 33% ceiling by combining:
  1. Separate end-to-end fine-tuned pretrained ResNet-18 (GroupNorm, no BatchNorm drift)
     for room (`agentview`) and wrist (`eye_in_hand`) cameras at 128x128, FiLM-conditioned
     on the SigLIP task language embedding -> 128 crisp 8x8 spatial tokens + 2 global tokens.
  2. Full-episode Saryu Householder memory (stride 2, up to 400 frames from t=0) over
     compact frozen DINOv3 pooled embeddings + proprioception + previous actions.
  3. Proper masked token-level SigLIP cross-attention + JEPA tangent-bundle head + SIGReg.
  4. 8-step Rectified Flow Matching over standardized 10-step action chunks + EMA.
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

from .flow_policy import FlowActionBlock, ModelEMA, SinusoidalTimeEmb  # noqa: E402
from .householder_plus import (  # noqa: E402
    ComplexHouseholderMatrixMemory,
    ComplexPhaseHouseholderMemory,
    HouseholderMatrixMemory,
    SaryuFullTriStreamMemory,
    SaryuNestedTriStreamMemory,
    SaryuTriStreamMemory,
)
from .memory import GRUEpisodeMemory, SaryuEpisodeMemory  # noqa: E402
from .model import RMSProjector, TangentBundleMorphism  # noqa: E402


def replace_bn_with_gn(module: nn.Module, max_groups: int = 16) -> nn.Module:
    """Replace all BatchNorm2d layers with GroupNorm to eliminate sim-vs-dataset stat drift."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = min(max_groups, c)
            while c % g != 0:
                g -= 1
            gn = nn.GroupNorm(g, c, affine=True)
            with torch.no_grad():
                if child.weight is not None:
                    gn.weight.copy_(child.weight)
                if child.bias is not None:
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, max_groups=max_groups)
    return module


class FiLM2d(nn.Module):
    """Language-conditioned Feature-wise Linear Modulation (gamma * x + beta)."""

    def __init__(self, text_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(text_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        gb = self.proj(text_emb).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class _GNResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(16, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(16, c_out), c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(min(16, c_out), c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(self.conv1(x)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.relu(h + self.skip(x), inplace=True)


class FiLMResNet18Encoder(nn.Module):
    """End-to-end fine-tuned GroupNorm ResNet (18 or 34) with FiLM language conditioning.

    At 128x128 input -> 8x8 = 64 spatial tokens + 1 global = 65 tokens/cam.
    At 160x160 input -> 10x10 = 100 spatial tokens + 1 global = 101 tokens/cam.
    """

    def __init__(
        self,
        text_dim: int = 768,
        out_dim: int = 256,
        pretrained: bool = True,
        backbone: str = "resnet18",
        img_size: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.img_size = int(img_size)
        use_timm = pretrained
        if not use_timm:
            try:
                import timm  # noqa: F401
                use_timm = True
            except ImportError:
                use_timm = False

        if use_timm:
            import timm

            net = timm.create_model(backbone, pretrained=pretrained)
            replace_bn_with_gn(net, max_groups=16)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.act1, net.maxpool)
            self.layer1 = net.layer1  # 64, H/4
            self.layer2 = net.layer2  # 128, H/8
            self.layer3 = net.layer3  # 256, H/16
            self.layer4 = net.layer4  # 512, H/32
        else:
            depths = (3, 4, 6, 3) if backbone == "resnet34" else (2, 2, 2, 2)
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.GroupNorm(16, 64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            self.layer1 = nn.Sequential(*[_GNResBlock(64, 64) for _ in range(depths[0])])
            self.layer2 = nn.Sequential(
                _GNResBlock(64, 128, stride=2), *[_GNResBlock(128, 128) for _ in range(depths[1] - 1)]
            )
            self.layer3 = nn.Sequential(
                _GNResBlock(128, 256, stride=2), *[_GNResBlock(256, 256) for _ in range(depths[2] - 1)]
            )
            self.layer4 = nn.Sequential(
                _GNResBlock(256, 512, stride=2), *[_GNResBlock(512, 512) for _ in range(depths[3] - 1)]
            )

        self.film2 = FiLM2d(text_dim, 128)
        self.film3 = FiLM2d(text_dim, 256)
        self.film4 = FiLM2d(text_dim, 512)

        self.tok_proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))
        self.glob_proj = nn.Sequential(nn.Linear(512, out_dim), nn.LayerNorm(out_dim))

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """img: [B, 3, H, W] in [0, 1] or uint8 -> tokens [B, (S/16)^2 + 1, out_dim]."""
        x = img.float()
        if x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std

        x = self.stem(x)
        x = self.layer1(x)
        x = self.film2(self.layer2(x), text_emb)
        f3 = self.film3(self.layer3(x), text_emb)          # [B, 256, S/16, S/16]
        f4 = self.film4(self.layer4(f3), text_emb)         # [B, 512, S/32, S/32]

        spatial = f3.flatten(2).transpose(1, 2)            # [B, (S/16)^2, 256]
        glob = f4.mean(dim=(-2, -1)).unsqueeze(1)          # [B, 1, 512]
        return torch.cat([self.tok_proj(spatial), self.glob_proj(glob)], dim=1)


class FiLMNanoEncoder(nn.Module):
    """Lightweight GroupNorm FiLM-ResNet (~1.1M) shared across room & wrist cameras for Saryu-Nano (<5M)."""

    def __init__(
        self,
        text_dim: int = 768,
        out_dim: int = 192,
        img_size: int = 128,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(_GNResBlock(32, 32), _GNResBlock(32, 32))
        self.layer2 = nn.Sequential(_GNResBlock(32, 64, stride=2), _GNResBlock(64, 64))
        self.layer3 = nn.Sequential(_GNResBlock(64, 96, stride=2), _GNResBlock(96, 96))
        self.layer4 = nn.Sequential(_GNResBlock(96, 128, stride=2), _GNResBlock(128, 128))

        self.film2 = FiLM2d(text_dim, 64)
        self.film3 = FiLM2d(text_dim, 96)
        self.film4 = FiLM2d(text_dim, 128)

        self.tok_proj = nn.Sequential(nn.Linear(96, out_dim), nn.LayerNorm(out_dim))
        self.glob_proj = nn.Sequential(nn.Linear(128, out_dim), nn.LayerNorm(out_dim))

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        x = img.float()
        if x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std

        x = self.stem(x)
        x = self.layer1(x)
        x = self.film2(self.layer2(x), text_emb)
        f3 = self.film3(self.layer3(x), text_emb)
        f4 = self.film4(self.layer4(f3), text_emb)

        spatial = f3.flatten(2).transpose(1, 2)
        glob = f4.mean(dim=(-2, -1)).unsqueeze(1)
        return torch.cat([self.tok_proj(spatial), self.glob_proj(glob)], dim=1)


class LowRankFiLM2d(nn.Module):
    """Rank-r bottleneck FiLM (768 -> r -> 2C), cutting 98% of dead FiLM params."""

    def __init__(self, text_dim: int, channels: int, rank: int = 16) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(text_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, 2 * channels),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        gb = self.proj(text_emb).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class FiLMResNet18PrunedEncoder(nn.Module):
    """ImageNet-pretrained ResNet-18 truncated at layer3 (drops 16.8M dead layer4) + rank-16 FiLM.

    Only ~2.8M params (shared across both cameras), retaining 100% of pretrained spatial features!
    """

    def __init__(
        self,
        text_dim: int = 768,
        out_dim: int = 160,
        pretrained: bool = True,
        img_size: int = 128,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        use_timm = pretrained
        if not use_timm:
            try:
                import timm  # noqa: F401
                use_timm = True
            except ImportError:
                use_timm = False

        if use_timm:
            import timm

            net = timm.create_model("resnet18", pretrained=pretrained)
            replace_bn_with_gn(net, max_groups=16)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.act1, net.maxpool)
            self.layer1 = net.layer1  # 64, H/4
            self.layer2 = net.layer2  # 128, H/8
            self.layer3 = net.layer3  # 256, H/16
            # layer4 (8.39M per cam = 16.79M total) intentionally dropped!
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.GroupNorm(16, 64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            self.layer1 = nn.Sequential(_GNResBlock(64, 64), _GNResBlock(64, 64))
            self.layer2 = nn.Sequential(_GNResBlock(64, 128, stride=2), _GNResBlock(128, 128))
            self.layer3 = nn.Sequential(_GNResBlock(128, 256, stride=2), _GNResBlock(256, 256))

        self.film2 = LowRankFiLM2d(text_dim, 128, rank=16)
        self.film3 = LowRankFiLM2d(text_dim, 256, rank=16)
        self.tok_proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))
        self.glob_proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        x = img.float()
        if x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std

        x = self.stem(x)
        x = self.layer1(x)
        x = self.film2(self.layer2(x), text_emb)
        f3 = self.film3(self.layer3(x), text_emb)          # [B, 256, S/16, S/16]
        spatial = f3.flatten(2).transpose(1, 2)            # [B, (S/16)^2, 256]
        glob = f3.mean(dim=(-2, -1)).unsqueeze(1)          # [B, 1, 256]
        return torch.cat([self.tok_proj(spatial), self.glob_proj(glob)], dim=1)


class SaryuE2EFlowJEPA(nn.Module):
    """Unified Stage 5 policy: Dual FiLM-ResNet-18 + Full-Episode Saryu + Rectified Flow."""

    def __init__(
        self,
        hist_vis_dim: int = 768,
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
        pretrained_vision: bool = True,
        vision_backbone: str = "resnet18",
        img_size: int = 128,
        use_jepa: bool = True,
        w_lex: Optional[torch.Tensor] = None,
        u_act: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_steps = chunk_steps
        self.d_model = d_model
        self.mem_type = mem_type
        self.vision_backbone = vision_backbone
        self.img_size = int(img_size)
        self.use_jepa = bool(use_jepa)

        # 1. End-to-end FiLM vision encoders (separate ResNet-18/34, shared Pruned ResNet-18, or shared Nano)
        if vision_backbone == "nano_shared":
            self.cam_av: nn.Module = FiLMNanoEncoder(text_dim=text_dim, out_dim=d_model, img_size=self.img_size)
            self.cam_wr: nn.Module = self.cam_av  # shared weights; camera identity carried by vis_pos
        elif vision_backbone == "resnet18_pruned_shared":
            self.cam_av = FiLMResNet18PrunedEncoder(
                text_dim=text_dim, out_dim=d_model, pretrained=pretrained_vision, img_size=self.img_size,
            )
            self.cam_wr = self.cam_av  # shared pretrained layer1-3; camera identity carried by vis_pos
        else:
            self.cam_av = FiLMResNet18Encoder(
                text_dim=text_dim, out_dim=d_model, pretrained=pretrained_vision,
                backbone=vision_backbone, img_size=self.img_size,
            )
            self.cam_wr = FiLMResNet18Encoder(
                text_dim=text_dim, out_dim=d_model, pretrained=pretrained_vision,
                backbone=vision_backbone, img_size=self.img_size,
            )
        n_vis_tokens = 2 * ((self.img_size // 16) ** 2 + 1)
        self.vis_pos = nn.Parameter(torch.randn(1, n_vis_tokens, d_model) * 0.02)

        # 2. Compact episode-stream encoder (frozen DINOv3 pooled + proprio -> z_t)
        h_in = d_model if vision_backbone in ("nano_shared", "resnet18_pruned_shared") else 512
        self.state_in = nn.Sequential(
            nn.Linear(hist_vis_dim + proprio_dim, h_in),
            nn.LayerNorm(h_in),
            nn.GELU(),
            nn.Linear(h_in, d_model),
        )
        self.projector = RMSProjector(d_model, d_model * 2, d_model)

        # 3. Full-episode recurrent memory (Saryu | GRU | none)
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
        elif mem_type == "complex_householder":
            self.memory = ComplexPhaseHouseholderMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
                rank_k=2,
            )
        elif mem_type == "matrix_householder":
            self.memory = HouseholderMatrixMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
            )
        elif mem_type == "complex_matrix_householder":
            self.memory = ComplexHouseholderMatrixMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
            )
        elif mem_type == "tri_stream":
            self.memory = SaryuTriStreamMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
            )
        elif mem_type == "nested_tri_stream":
            self.memory = SaryuNestedTriStreamMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
                slow_stride=4,
            )
        elif mem_type == "full_tri_stream":
            self.memory = SaryuFullTriStreamMemory(
                latent_dim=d_model,
                action_dim=action_dim,
                mem_dim=d_model,
                n_layers=mem_layers,
                n_heads=mem_heads,
            )
        elif mem_type == "none":
            self.memory = None
        else:
            raise ValueError(f"Unknown mem_type {mem_type!r}")

        # 4. JEPA Tangent-Bundle language head (optional; when disabled, use lightweight Cross-View alignment)
        if self.use_jepa:
            self.tangent_head: Optional[nn.Module] = TangentBundleMorphism(
                text_dim=text_dim,
                latent_dim=d_model,
                mem_dim=d_model if self.memory is not None else 0,
                fiber_rank=16,
                hidden_dim=512,
                n_polarity_axes=6,
                w_lex=w_lex,
                u_act=u_act,
            )
            self.xview_align: Optional[nn.Module] = None
        else:
            self.tangent_head = None
            self.xview_align = nn.Linear(d_model, d_model, bias=False)

        # 5. Context projections
        self.txt_proj = nn.Sequential(nn.Linear(text_dim, d_model), nn.LayerNorm(d_model))
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.mem_token_norm = nn.LayerNorm(d_model)
        self.tan_token_norm = nn.LayerNorm(d_model)

        # 6. Rectified Flow Matching action chunk decoder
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

    def vision_param_groups(self, lr_vis: float, lr_head: float) -> list[dict]:
        vis_params, head_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (name.startswith("cam_av.") or name.startswith("cam_wr.")) and "film" not in name and "proj" not in name:
                vis_params.append(p)
            else:
                head_params.append(p)
        return [
            {"params": vis_params, "lr": lr_vis},
            {"params": head_params, "lr": lr_head},
        ]

    def encode_compact_with_pre(
        self, pooled_vis: torch.Tensor, proprio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.state_in(torch.cat([pooled_vis.float(), proprio.float()], dim=-1))
        return h, self.projector(h)

    def encode_compact(self, pooled_vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.encode_compact_with_pre(pooled_vis, proprio)[1]

    def encode_live_vision(
        self,
        av_img: torch.Tensor,
        wr_img: torch.Tensor,
        txt_pool: torch.Tensor,
        cnn_fp16: bool = False,
    ) -> torch.Tensor:
        use_amp = cnn_fp16 and av_img.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            t_av = self.cam_av(av_img, txt_pool.float())
            t_wr = self.cam_wr(wr_img, txt_pool.float())
        return torch.cat([t_av.float(), t_wr.float()], dim=1) + self.vis_pos

    def cross_view_jepa_loss(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """Symmetric Cross-View JEPA loss between room & wrist global tokens (2610.39302 'good views')."""
        n_per_cam = vis_tokens.shape[1] // 2
        g_av = F.normalize(vis_tokens[:, n_per_cam - 1], dim=-1, eps=1e-6)
        g_wr = F.normalize(vis_tokens[:, -1], dim=-1, eps=1e-6)
        pred_wr = F.normalize(self.xview_align(g_av), dim=-1, eps=1e-6) if self.xview_align is not None else g_av
        l1 = F.mse_loss(pred_wr, g_wr.detach())
        l2 = F.mse_loss(g_wr, pred_wr.detach())
        return 0.5 * (l1 + l2)

    def build_context(
        self,
        vis_tokens: torch.Tensor,              # [B, 130, D]
        txt_tokens: torch.Tensor,              # [B, L_txt, text_dim]
        txt_pad_mask: Optional[torch.Tensor],  # [B, L_txt] True = padding
        proprio: torch.Tensor,                 # [B, 8]
        s_t: Optional[torch.Tensor],           # [B, D]
        m_hat: Optional[torch.Tensor],         # [B, D] or None when use_jepa=False
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = vis_tokens.shape[0]
        t_tok = self.txt_proj(txt_tokens.float())
        p_tok = self.proprio_proj(proprio.float()).unsqueeze(1)
        extra = [p_tok]
        if m_hat is not None:
            extra.append(self.tan_token_norm(m_hat.float()).unsqueeze(1))
        if s_t is not None:
            extra.append(self.mem_token_norm(s_t.float()).unsqueeze(1))
        extra_cat = torch.cat(extra, dim=1)
        ctx = torch.cat([vis_tokens, extra_cat, t_tok], dim=1)

        if txt_pad_mask is None:
            return ctx, None
        n_front = vis_tokens.shape[1] + extra_cat.shape[1]
        front_mask = torch.zeros(B, n_front, dtype=torch.bool, device=ctx.device)
        return ctx, torch.cat([front_mask, txt_pad_mask], dim=1)

    def flow_velocity(
        self,
        a_noisy: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
        ctx_pad_mask: Optional[torch.Tensor],
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        x = self.act_in(a_noisy.float()) + self.act_pos
        cond = self.time_emb(tau) + cond_vec.float()
        for blk in self.blocks:
            x = blk(x, ctx, cond, ctx_key_padding_mask=ctx_pad_mask)
        return self.act_out(x)

    def flow_matching_loss(
        self,
        a_target: torch.Tensor,
        ctx: torch.Tensor,
        ctx_pad_mask: Optional[torch.Tensor],
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        B = a_target.shape[0]
        eps = torch.randn_like(a_target, dtype=torch.float32)
        # Beta(1.5, 1.0) slightly emphasizes clean fine-grained denoising (pi0 style)
        tau = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(a_target.device, dtype=torch.float32)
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
        n_steps: int = 8,
    ) -> torch.Tensor:
        B = ctx.shape[0]
        a = torch.randn(B, self.chunk_steps, self.action_dim, device=ctx.device, dtype=torch.float32)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full((B,), i * dt, device=ctx.device, dtype=torch.float32)
            v = self.flow_velocity(a, tau, ctx, ctx_pad_mask, cond_vec)
            a = a + dt * v
        return a.clamp(-5.0, 5.0)


__all__ = ["FiLMResNet18Encoder", "ModelEMA", "SaryuE2EFlowJEPA", "replace_bn_with_gn"]

"""Vision encoders for Saryu-JEPA (Stages 2-4).

Drop-in replacements for `VectorObsEncoder` inside `SaryuJEPA`:
  - `resnet18`:             Cut-down trainable ResNet-18 + SpatialSoftmax (~3.4M, fast baseline).
  - `dinov3_convnext_tiny`: Frozen DINOv3 ConvNeXt-Tiny (29M, gated) + trainable SpatialSoftmax adapter.
  - `dinov2_vits14`:        Frozen DINOv2 ViT-S/14 w/ registers (22M, Apache-2.0, ungated) + adapter.
  - `dinov3_vits16`:        Frozen DINOv3 ViT-S/16 (21M, gated) + adapter.

All frozen backbones override `train()` so BatchNorm/Dropout inside the frozen trunk stay
in `.eval()` mode during training, and run under `torch.no_grad()` for 5-10x faster T4 steps.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmax(nn.Module):
    """2D Spatial Softmax extracting expected (x, y) keypoint coordinates in [-1, 1]."""

    def __init__(self, height: int = 16, width: int = 16, temperature: float = 1.0) -> None:
        super().__init__()
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        exp_x = (attn * self.pos_x[None, None, :]).sum(dim=-1)
        exp_y = (attn * self.pos_y[None, None, :]).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class DualViewSpatialEncoder(nn.Module):
    """Trainable ResNet-18 (out_indices 2,3) + SpatialSoftmax dual-cam + proprio -> h_t."""

    def __init__(
        self,
        proprio_dim: int = 8,
        embed_dim: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        import timm

        self.trunk = timm.create_model(
            "resnet18",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3),  # stride 8 (128ch, 16x16) and stride 16 (256ch, 8x8)
        )
        self.kp_reduce = nn.Conv2d(128, 64, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(16, 16)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(384 * 2 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def _encode_cam(self, img: torch.Tensor) -> torch.Tensor:
        x = img.float()
        if x.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2:] != (128, 128):
            x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std
        f2, f3 = self.trunk(x)
        kp = self.spatial_softmax(self.kp_reduce(f2))  # [N, 128]
        ctx = f3.mean(dim=(-2, -1))                    # [N, 256]
        return torch.cat([kp, ctx], dim=-1)            # [N, 384]

    def forward(self, obs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        agentview, wrist, proprio = obs
        has_time = agentview.ndim == 5
        if has_time:
            b, t = agentview.shape[:2]
            av, wr, pr = agentview.flatten(0, 1), wrist.flatten(0, 1), proprio.flatten(0, 1)
        else:
            av, wr, pr = agentview, wrist, proprio

        both = torch.cat([av, wr], dim=0)
        f_av, f_wr = self._encode_cam(both).chunk(2, dim=0)
        f_pr = self.proprio_mlp(pr.float())
        h = self.fuse(torch.cat([f_av, f_wr, f_pr], dim=-1))
        return h.reshape(b, t, -1) if has_time else h


class FrozenDINOEncoder(nn.Module):
    """Frozen DINOv2 / DINOv3 dual-camera encoder + lightweight trainable spatial adapter.

    Supports:
      - `dinov3_convnext_tiny`: convnext_tiny.dinov3_lvd1689m (hierarchical 16x16 + 8x8 CNN)
      - `dinov2_vits14`:        vit_small_patch14_reg4_dinov2.lvd142m (Apache-2.0, ungated)
      - `dinov3_vits16`:        vit_small_patch16_dinov3.lvd1689m (gated)
    """

    SPECS = {
        "dinov3_convnext_tiny": ("convnext_tiny.dinov3_lvd1689m", "cnn", 128),
        "dinov2_vits14": ("vit_small_patch14_reg4_dinov2.lvd142m", "vit", 126),
        "dinov3_vits16": ("vit_small_patch16_dinov3.lvd1689m", "vit", 128),
    }

    def __init__(
        self,
        backbone: str = "dinov2_vits14",
        proprio_dim: int = 8,
        embed_dim: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        import timm

        if backbone not in self.SPECS:
            raise ValueError(f"Unknown DINO backbone {backbone!r}; choose from {list(self.SPECS)}")
        model_name, self.kind, self.img_size = self.SPECS[backbone]
        self.backbone_name = backbone

        if self.kind == "cnn":
            self.trunk = timm.create_model(
                model_name, pretrained=pretrained, features_only=True, out_indices=(1, 2),
            )
            c1, c2 = self.trunk.feature_info.channels()  # e.g. 192, 384
            grid_hw = self.img_size // 8                 # 16
            self.kp_reduce = nn.Conv2d(c1, 64, kernel_size=1)
            self.spatial_softmax = SpatialSoftmax(grid_hw, grid_hw)
            cam_dim = 128 + c2
        else:
            self.trunk = timm.create_model(
                model_name, pretrained=pretrained, num_classes=0, dynamic_img_size=True,
            )
            c_vit = self.trunk.num_features              # 384 for ViT-S
            patch = self.trunk.patch_embed.patch_size[0] # 14 or 16
            self.grid_hw = self.img_size // patch        # 9 or 8
            self.n_prefix = getattr(self.trunk, "num_prefix_tokens", 1)
            self.kp_reduce = nn.Conv2d(c_vit, 64, kernel_size=1)
            self.spatial_softmax = SpatialSoftmax(self.grid_hw, self.grid_hw)
            cam_dim = 128 + c_vit

        # Freeze entire vision trunk
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.trunk.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(cam_dim * 2 + 128, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.trunk.eval()  # keep frozen trunk strictly in eval mode
        return self

    def _encode_cam(self, img: torch.Tensor) -> torch.Tensor:
        x = img.float()
        if x.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std

        with torch.no_grad():
            if self.kind == "cnn":
                f1, f2 = self.trunk(x)
            else:
                tokens = self.trunk.forward_features(x)  # [N, n_prefix + H*W, C]
                cls_tok = tokens[:, 0]
                patches = tokens[:, self.n_prefix :]
                n, _, c = patches.shape
                f1 = patches.transpose(1, 2).reshape(n, c, self.grid_hw, self.grid_hw)
                f2 = cls_tok

        kp = self.spatial_softmax(self.kp_reduce(f1.float()))  # [N, 128]
        ctx = f2.float().mean(dim=(-2, -1)) if self.kind == "cnn" else f2.float()
        return torch.cat([kp, ctx], dim=-1)

    def forward(self, obs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        agentview, wrist, proprio = obs
        has_time = agentview.ndim == 5
        if has_time:
            b, t = agentview.shape[:2]
            av, wr, pr = agentview.flatten(0, 1), wrist.flatten(0, 1), proprio.flatten(0, 1)
        else:
            av, wr, pr = agentview, wrist, proprio

        both = torch.cat([av, wr], dim=0)
        f_av, f_wr = self._encode_cam(both).chunk(2, dim=0)
        f_pr = self.proprio_mlp(pr.float())
        h = self.fuse(torch.cat([f_av, f_wr, f_pr], dim=-1))
        return h.reshape(b, t, -1) if has_time else h


def build_vision_encoder(
    backbone: str = "resnet18",
    proprio_dim: int = 8,
    embed_dim: int = 256,
    pretrained: bool = True,
) -> nn.Module:
    if backbone == "resnet18":
        return DualViewSpatialEncoder(proprio_dim=proprio_dim, embed_dim=embed_dim, pretrained=pretrained)
    return FrozenDINOEncoder(backbone=backbone, proprio_dim=proprio_dim, embed_dim=embed_dim, pretrained=pretrained)

"""Standalone anti-collapse (SIGReg), CKA, and tangent-space alignment losses.

Zero external dependencies beyond PyTorch. Designed to work identically on CPU
synthetic benchmarks (Stage 1) and LIBERO vision runs on Kaggle T4 (Stages 2-3).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Centered linear CKA similarity in [0, 1] between [B, D1] and [B, D2]."""
    x = x.float()
    y = y.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)

    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y

    hsic_xy = (xty * xty).sum()
    norm_x = torch.sqrt((xtx * xtx).sum().clamp_min(eps))
    norm_y = torch.sqrt((yty * yty).sum().clamp_min(eps))
    return (hsic_xy / (norm_x * norm_y + eps)).clamp(0.0, 1.0)


def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """Roy & Vetterli (2007) spectral entropy effective rank of centered [N, D] features."""
    with torch.no_grad():
        zf = z.float()
        zf = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zf)
        p = s * s
        p = p / p.sum().clamp_min(eps)
        ent = -(p * (p + eps).log()).sum()
        return float(torch.exp(ent).item())


class SIGReg(nn.Module):
    """Standalone Sketched Isotropic Gaussian Regularizer (LeJEPA, Balestriero & LeCun).

    Projects embeddings onto `num_proj` random unit directions and matches each 1D
    marginal characteristic function to N(0, 1) via the weighted Epps-Pulley L2 statistic
    evaluated on `knots` Gauss-Hermite / uniform quadrature points in [0, t_max].
    """

    def __init__(
        self,
        num_proj: int = 256,
        knots: int = 17,
        t_max: float = 3.0,
        weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_proj = num_proj
        self.weight = weight
        t = torch.linspace(0.0, t_max, knots)
        dt = t_max / max(1, knots - 1)
        # Trapezoidal integration weights with Gaussian damping exp(-t^2 / 2)
        w = torch.full((knots,), dt)
        w[0] *= 0.5
        w[-1] *= 0.5
        phi = torch.exp(-0.5 * t * t)
        self.register_buffer("t_grid", t)          # [K]
        self.register_buffer("quad_w", w * phi)    # [K]
        self.register_buffer("target_cf", phi)     # [K] (real part of N(0,1) CF; imag=0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute isotropic Gaussian anti-collapse loss on [..., D] tensor."""
        zf = z.float().reshape(-1, z.shape[-1])
        n, d = zf.shape
        if n < 2:
            return zf.sum() * 0.0

        # Sample random unit directions A: [D, M]
        proj_dirs = torch.randn(d, self.num_proj, device=zf.device, dtype=torch.float32)
        proj_dirs = F.normalize(proj_dirs, dim=0, eps=1e-6)
        # 1D projections: [N, M]
        u = zf @ proj_dirs
        # Characteristic function evaluated at t_grid: [N, M, K] -> mean over N -> [M, K]
        angles = u.unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        cf_re = torch.cos(angles).mean(dim=0)
        cf_im = torch.sin(angles).mean(dim=0)
        err = (cf_re - self.target_cf.unsqueeze(0)).square() + cf_im.square()
        ep_stat = (err * self.quad_w.unsqueeze(0)).sum(dim=-1).mean()
        return self.weight * ep_stat


class SADLSupplyDemandLoss(nn.Module):
    """SADL (arXiv:2611.21596) Supply-Demand guard on pre-projector features H.

    Catches silent encoder collapse where H = huge_constant + tiny_whisper gets masked
    by projector normalization before SIGReg(Z):
      - Measures normalized excitation F(U) = logdet(I + gamma * Cov(U) / E[||U||^2])
        including raw mean energy e = E[||U||^2] so a large constant offset lowers F(H)!
      - Penalizes H whenever supply F(H) falls below demand F(sg(Z)):
            S(H, sg(Z)) = relu(log((q + eps) / (k + eps)))^2
    """

    def __init__(self, gamma: float = 10.0, weight: float = 0.05, eps: float = 1e-4) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.eps = eps

    def excitation(self, u: torch.Tensor) -> torch.Tensor:
        """Compute scale-aware excitation F(U) in [0, 1] including raw mean energy."""
        uf = u.float().reshape(-1, u.shape[-1])
        n, d = uf.shape
        if n < 2:
            return torch.ones((), device=uf.device, dtype=torch.float32)
        # Raw energy e = E[||u||^2] (INCLUDES mean offset -> penalizes constant-bias collapse!)
        e = uf.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
        uc = uf - uf.mean(dim=0, keepdim=True)
        # Use smaller Gram matrix (N x N if N < D else D x D) for speed & numerical stability
        if n <= d:
            gram = (uc @ uc.T) / (n * e)
            m = n - 1
        else:
            gram = (uc.T @ uc) / (n * e)
            m = d
        eye = torch.eye(gram.shape[0], device=uf.device, dtype=torch.float32)
        sign, logdet = torch.linalg.slogdet(eye + self.gamma * gram)
        # Normalize by theoretical isotropic maximum m * log(1 + gamma / m)
        denom = max(1e-6, m * math.log(1.0 + self.gamma / max(1, m)))
        return (logdet / denom).clamp(0.0, 1.0)

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        k = self.excitation(h)
        with torch.no_grad():
            q = self.excitation(z.detach())
        ratio = torch.log((q + self.eps) / (k + self.eps))
        return self.weight * F.relu(ratio).pow(2)


def tangent_hybrid_loss(
    pred_m: torch.Tensor,
    target_dz: torch.Tensor,
    sem_fiber: torch.Tensor | None = None,
    w_cos: float = 1.0,
    w_l1: float = 2.0,
    w_norm: float = 1.0,
    w_cka: float = 0.5,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Tangent-space alignment loss (`siglip_cka_delta_hybrid`).

    Aligns predicted tangent vectors `pred_m` to physical state displacements
    `target_dz = z_{t+tau} - z_t` in direction (cosine), vector L1, magnitude (tempo),
    relational Gram geometry (linear CKA), and pairwise batch differences.
    """
    pm = pred_m.float()
    dz = target_dz.float()

    dz_norm = torch.sqrt(dz.square().sum(dim=-1).clamp_min(1e-8))
    pm_norm = torch.sqrt(pm.square().sum(dim=-1).clamp_min(1e-8))
    valid = dz_norm > 1e-4

    if valid.any():
        cos_sim = F.cosine_similarity(pm[valid], dz[valid], dim=-1, eps=eps)
        loss_cos = (1.0 - cos_sim).mean()
        mean_cos = cos_sim.mean().detach()
    else:
        loss_cos = pm.sum() * 0.0
        mean_cos = torch.zeros((), device=pm.device)

    loss_l1 = F.smooth_l1_loss(pm, dz, beta=0.05)
    loss_norm = F.smooth_l1_loss(pm_norm, dz_norm, beta=0.05)

    cka_m = linear_cka(pm, dz, eps=eps)
    loss_cka = 1.0 - cka_m
    if sem_fiber is not None:
        cka_sem = linear_cka(sem_fiber.float(), dz, eps=eps)
        loss_cka = 0.5 * loss_cka + 0.5 * (1.0 - cka_sem)
    else:
        cka_sem = cka_m

    if pm.shape[0] > 1:
        pm_diff = pm - torch.roll(pm, shifts=1, dims=0)
        dz_diff = dz - torch.roll(dz, shifts=1, dims=0)
        diff_valid = dz_diff.norm(dim=-1) > 1e-4
        if diff_valid.any():
            loss_pair = (
                1.0 - F.cosine_similarity(pm_diff[diff_valid], dz_diff[diff_valid], dim=-1, eps=eps)
            ).mean()
        else:
            loss_pair = pm.sum() * 0.0
    else:
        loss_pair = pm.sum() * 0.0

    total = (
        w_cos * loss_cos
        + w_l1 * loss_l1
        + w_norm * loss_norm
        + w_cka * loss_cka
        + w_pair * loss_pair
    )
    return {
        "loss": total,
        "cos": mean_cos,
        "cka": cka_m.detach(),
        "cka_sem": cka_sem.detach(),
        "loss_cos": loss_cos.detach(),
        "loss_l1": loss_l1.detach(),
        "loss_norm": loss_norm.detach(),
        "loss_pair": loss_pair.detach(),
    }

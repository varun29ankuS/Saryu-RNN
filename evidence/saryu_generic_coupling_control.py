"""Falsifiable CPU Control (#67): Generic Learned (MLP / Bilinear) Coupling vs Explicit
Directed Geometric Coupling on #59B (Object-Centric 3D Memory) & #60 (Contact-Gated SE(3)).

Directly answers external review critique of Table 2:
  Uncoupled parallel streams fail because they cannot communicate at all. Does ANY
  learned cross-stream coupling (MLP or bilinear fusion of the same manifolds) suffice,
  or is the EXPLICIT physical/geometric interface (`T_ego o T_local` / `T_ego^{-1} o T_world`
  and multiplicative twist compliance gating `PureHH -> (gw, gv) * (w, v)`) required?
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from robotics.saryu_jepa.spinor_se3 import DualQuatSE3Layer, SaryuHybridO3SE3Layer
from evidence.saryu_spinor_imu_trigeo_verify import CompactMatrix2D
from evidence.saryu_spinor_verify import geodesic_deg
from evidence.saryu_kalman_obj_se3_verify import (
    CoupledObjectSE3Matrix2D,
    UncoupledSE3Matrix2D,
    make_object_se3_batch,
)
from evidence.saryu_contact_gated_se3_verify import (
    ContactGatedSE3Layer,
    build_s3,
    make_contact_se3_batch,
)


# ======================== Part A: Generic Coupling Controls for #59B ========================
class GenericMLPCoupledSE3Mat2D(nn.Module):
    """Generic MLP coupling: SE(3) ego-pose features are fed into Matrix2D's inputs via a 2-layer
    MLP AND Matrix2D's recalled features are fused with SE(3) via a 2-layer MLP (no explicit
    T_ego o T_local or T_ego^{-1} o T_world group action).
    """

    def __init__(self, in_dim: int = 32):
        super().__init__()
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=2)
        self.pre_mlp = nn.Sequential(
            nn.Linear(2 * in_dim, in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, in_dim),
        )
        self.m2d = CompactMatrix2D(in_dim=in_dim, d_k=16)
        self.post_mlp = nn.Sequential(
            nn.Linear(2 * in_dim, in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, in_dim),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        se3_feat = self.se3(x_seq)
        m2d_in = self.pre_mlp(torch.cat([x_seq, se3_feat], dim=-1))
        m2d_feat = self.m2d(m2d_in)
        return self.post_mlp(torch.cat([se3_feat, m2d_feat], dim=-1))


class GenericBilinearCoupledSE3Mat2D(nn.Module):
    """Generic low-rank bilinear/multiplicative coupling between SE(3) and Matrix2D."""

    def __init__(self, in_dim: int = 32):
        super().__init__()
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=2)
        self.pre_a = nn.Linear(in_dim, in_dim)
        self.pre_b = nn.Linear(in_dim, in_dim)
        self.m2d = CompactMatrix2D(in_dim=in_dim, d_k=16)
        self.post_a = nn.Linear(in_dim, in_dim)
        self.post_b = nn.Linear(in_dim, in_dim)
        self.out_proj = nn.Linear(3 * in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        se3_feat = self.se3(x_seq)
        m2d_in = x_seq + self.pre_a(x_seq) * self.pre_b(se3_feat)
        m2d_feat = self.m2d(m2d_in)
        inter = self.post_a(se3_feat) * self.post_b(m2d_feat)
        return self.out_proj(torch.cat([se3_feat, m2d_feat, inter], dim=-1))


def run_part_a(kind: str, seed: int, steps: int = 900):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(24, d)
    if kind == "uncoupled":
        core = UncoupledSE3Matrix2D(in_dim=d)
    elif kind == "mlp_coupled":
        core = GenericMLPCoupledSE3Mat2D(in_dim=d)
    elif kind == "bilinear_coupled":
        core = GenericBilinearCoupledSE3Mat2D(in_dim=d)
    else:
        core = CoupledObjectSE3Matrix2D(in_dim=d, d_k=8)

    dec_ego_r = nn.Linear(d, 9)
    dec_ego_p = nn.Linear(d, 3)
    dec_obj_r = nn.Linear(d, 9)
    dec_obj_p = nn.Linear(d, 3)
    params = (
        list(inp.parameters()) + list(core.parameters())
        + list(dec_ego_r.parameters()) + list(dec_ego_p.parameters())
        + list(dec_obj_r.parameters()) + list(dec_obj_p.parameters())
    )
    opt = torch.optim.AdamW(params, lr=5e-3)

    for _ in range(steps):
        x_raw, R_ego, p_ego, R_tgt, p_tgt = make_object_se3_batch(64, 12)
        y = core(inp(x_raw))
        loss = (
            0.5 * F.mse_loss(dec_ego_r(y), R_ego.reshape(64, 12, 9))
            + 0.5 * F.mse_loss(dec_ego_p(y), p_ego)
            + 1.0 * F.mse_loss(dec_obj_r(y[:, -1]), R_tgt.reshape(64, 9))
            + 1.0 * F.mse_loss(dec_obj_p(y[:, -1]), p_tgt)
        )
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (12, 48, 96):
            torch.manual_seed(9700 + T_ev)
            x_raw, _, _, R_tgt, p_tgt = make_object_se3_batch(256, T_ev)
            y = core(inp(x_raw))
            p_rms = p_tgt.pow(2).mean().sqrt().item()
            deg = geodesic_deg(dec_obj_r(y[:, -1]), R_tgt)
            relp = (dec_obj_p(y[:, -1]) - p_tgt).pow(2).mean().sqrt().item() / p_rms
            res[T_ev] = (deg, relp)
    return sum(p.numel() for p in params), res


# ======================== Part B: Generic Coupling Controls for #60 ========================
class GenericMLPCoupledHHSE3(nn.Module):
    """Generic MLP coupling: PureHH mode state h_t is concatenated with x_seq and passed
    through a 2-layer SiLU MLP into Dual-Quat SE(3) (no explicit multiplicative compliance gate).
    """

    def __init__(self, in_dim: int = 32, d_hh: int = 16, n_se3_heads: int = 2):
        super().__init__()
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_hh, n_heads=2, n_refl=2)
        self.pre_mlp = nn.Sequential(
            nn.Linear(in_dim + d_hh, in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, in_dim),
        )
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_se3_heads)
        self.proj = nn.Linear(d_hh + in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h_mode = self.hh(x_seq)
        se3_in = self.pre_mlp(torch.cat([x_seq, h_mode], dim=-1))
        se3_feat = self.se3(se3_in)
        return self.proj(torch.cat([h_mode, se3_feat], dim=-1))


class GenericPostMLPHHSE3(nn.Module):
    """Generic post-fusion MLP coupling: PureHH || SE(3) fused by a 2-layer SiLU MLP."""

    def __init__(self, in_dim: int = 32, d_hh: int = 16, n_se3_heads: int = 2):
        super().__init__()
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_hh, n_heads=2, n_refl=2)
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_se3_heads)
        self.post_mlp = nn.Sequential(
            nn.Linear(d_hh + in_dim, in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, in_dim),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.post_mlp(torch.cat([self.hh(x_seq), self.se3(x_seq)], dim=-1))


def run_part_b(kind: str, cay: torch.Tensor, seed: int, steps: int = 900):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(9, d)
    if kind == "uncoupled":
        core = SaryuHybridO3SE3Layer(in_dim=d, d_hh=16, n_se3_heads=2)
    elif kind == "post_mlp":
        core = GenericPostMLPHHSE3(in_dim=d, d_hh=16, n_se3_heads=2)
    elif kind == "pre_mlp":
        core = GenericMLPCoupledHHSE3(in_dim=d, d_hh=16, n_se3_heads=2)
    else:
        core = ContactGatedSE3Layer(in_dim=d, d_hh=16, n_se3_heads=2)

    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    dec_m = nn.Linear(d, 6)
    params = (
        list(inp.parameters()) + list(core.parameters())
        + list(dec_r.parameters()) + list(dec_p.parameters()) + list(dec_m.parameters())
    )
    opt = torch.optim.AdamW(params, lr=5e-3)

    for _ in range(steps):
        x_raw, Rs, ps, st = make_contact_se3_batch(64, 12, cay)
        y = core(inp(x_raw))
        loss = (
            F.mse_loss(dec_r(y), Rs.reshape(64, 12, 9))
            + F.mse_loss(dec_p(y), ps)
            + 0.5 * F.cross_entropy(dec_m(y).reshape(-1, 6), st.reshape(-1))
        )
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (12, 48, 96):
            torch.manual_seed(9800 + T_ev)
            x_raw, Rs, ps, st = make_contact_se3_batch(256, T_ev, cay)
            y = core(inp(x_raw))
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            deg = geodesic_deg(dec_r(y[:, -1]), Rs[:, -1])
            relp = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms
            acc_m = (dec_m(y[:, -1]).argmax(-1) == st[:, -1]).float().mean().item() * 100.0
            res[T_ev] = (deg, relp, acc_m)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    seeds = (0, 1, 2)
    print("=== #67 PART A: GENERIC COUPLING CONTROL ON #59B OBJECT-CENTRIC 3D MEMORY (3 seeds, T=12 -> 8x) ===", flush=True)
    print(f"{'Coupling Mechanism':<34s} | {'Params':>6s} | {'1x (T=12)':>15s} | {'4x (T=48)':>15s} | {'8x (T=96)':>15s}", flush=True)
    print("-" * 96, flush=True)
    for k, lbl in (
        ("uncoupled", "Uncoupled SE(3) || Mat2D"),
        ("mlp_coupled", "Generic MLP-Coupled SE(3)->Mat2D"),
        ("bilinear_coupled", "Generic Bilinear SE(3)*Mat2D"),
        ("geometric", "Explicit SE(3)<->Mat2D (Group)"),
    ):
        rs = [run_part_a(k, s) for s in seeds]
        cols = [f"{sum(r[1][T][0] for r in rs)/3:5.1f}°/{sum(r[1][T][1] for r in rs)/3:5.3f}" for T in (12, 48, 96)]
        print(f"{lbl:<34s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s}", flush=True)

    cay = build_s3()
    print("\n=== #67 PART B: GENERIC COUPLING CONTROL ON #60 CONTACT/SLIP/JAM SE(3) (3 seeds, T=12 -> 8x) ===", flush=True)
    print(f"{'Coupling Mechanism':<34s} | {'Params':>6s} | {'1x (deg/relP|M)':>19s} | {'4x (deg/relP|M)':>19s} | {'8x (deg/relP|M)':>19s}", flush=True)
    print("-" * 108, flush=True)
    for k, lbl in (
        ("uncoupled", "Uncoupled PureHH || SE(3)"),
        ("post_mlp", "Generic Post-MLP(HH, SE(3))"),
        ("pre_mlp", "Generic Pre-MLP(HH->SE(3) in)"),
        ("geometric", "Explicit ContactGatedSE3"),
    ):
        rs = [run_part_b(k, cay, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:5.1f}°/{sum(r[1][T][1] for r in rs)/3:4.2f}|{sum(r[1][T][2] for r in rs)/3:5.1f}%"
            for T in (12, 48, 96)
        ]
        print(f"{lbl:<34s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>19s} | {cols[1]:>19s} | {cols[2]:>19s}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

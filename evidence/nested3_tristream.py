"""3-Level Nested Tri-Stream (Stride 1 -> 4 -> 16) with Per-Stream RMSNorm Boundaries.

Tests whether a 3rd nested loop (stride 16) beats a 2-level nested model at SMALLER parameter count
on a genuine 3-scale hierarchical task (64 steps = 4 global x 4 mid x 4 fast + 1 query):
  - Level 1 (Fast,   every  1 step) : Fast_S3 + Static Facts (4-way) + Continuous Impulses
  - Level 2 (Mid,    every  4 steps): Mid_S3  (16 ticks)
  - Level 3 (Global, every 16 steps): Global_S3 (4 ticks)

Trains ONLY on T=64 (2 seeds x 800 steps), evaluates frozen at T=64 (1x), 128 (2x), 256 (4x), 384 (6x),
plus measures CPU inference latency (ms/seq, us/step, Hz).
Logs to evidence/results/nested3_tristream.txt.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evidence.dual_transport_verify import (
    PureHouseholderTransport,
    S3_GENS,
    S3_IDX,
    make_cb,
    s3_compose,
)
from evidence.tristream_verify import ContinuousIntegrator
from robotics.saryu_jepa.householder_plus import HouseholderMatrixMemory, _RMSNorm


class TriBlock(nn.Module):
    """Reusable Tri-Stream level with per-stream RMSNorm for scale-stable inter-level transfer."""

    def __init__(self, in_dim: int, d_tr: int, h_tr: int, d_int: int, d_mat: int, h_mat: int) -> None:
        super().__init__()
        self.tr = PureHouseholderTransport(in_dim=in_dim, mem_dim=d_tr, n_heads=h_tr, n_refl=2, g_cap=0.0)
        self.integ = ContinuousIntegrator(in_dim=in_dim, mem_dim=d_int, dead=False)
        self.mat = HouseholderMatrixMemory(latent_dim=in_dim, action_dim=7, mem_dim=d_mat, n_layers=1, n_heads=h_mat)
        self.n_tr = _RMSNorm(d_tr)
        self.n_int = _RMSNorm(d_int)
        self.n_mat = _RMSNorm(d_mat)
        self.out_dim = d_tr + d_int + d_mat

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        a_zero = torch.zeros(B, T, 7, device=x.device)
        tr_s = self.tr(x)
        in_s = self.integ(x)
        ma_s = self.mat(x, a_zero)
        raw_cat = torch.cat([tr_s, in_s, ma_s], dim=-1)
        # Per-stream RMSNorm prevents continuous integrator scale drift from destabilizing higher levels!
        norm_cat = torch.cat([self.n_tr(tr_s), self.n_int(in_s), self.n_mat(ma_s)], dim=-1)
        return tr_s, raw_cat, norm_cat


class Nested2On3Scale(nn.Module):
    """2-Level control (stride 1 -> 4) trying to handle all 3 scales."""

    def __init__(self, in_dim: int = 43) -> None:
        super().__init__()
        self.l1 = TriBlock(in_dim, d_tr=24, h_tr=3, d_int=12, d_mat=36, h_mat=3)
        self.to_l2 = nn.Sequential(nn.Linear(in_dim + self.l1.out_dim, 24), nn.LayerNorm(24))
        self.l2 = TriBlock(24, d_tr=32, h_tr=4, d_int=12, d_mat=36, h_mat=3)
        tot = self.l1.out_dim + self.l2.out_dim
        self.h_fast = nn.Linear(24, 6)
        self.h_mid = nn.Linear(32, 6)
        self.h_glob = nn.Linear(tot, 6)
        self.h_fact = nn.Linear(tot, 4)
        self.h_reg = nn.Linear(tot, 1)

    def forward(self, z: torch.Tensor):
        T = z.shape[1]
        tr1, raw1, norm1 = self.l1(z)
        idx2 = list(range(3, T - 1, 4)) + [T - 1]
        x2 = self.to_l2(torch.cat([z[:, idx2], norm1[:, idx2].detach()], dim=-1))
        tr2, raw2, _ = self.l2(x2)
        feat = torch.cat([raw1[:, -1], raw2[:, -1]], dim=-1)
        return self.h_fast(tr1), self.h_mid(tr2), self.h_glob(feat), self.h_fact(feat), self.h_reg(feat).squeeze(-1)


class Nested3On3Scale(nn.Module):
    """3-Level Nested Tri-Stream (stride 1 -> 4 -> 16) with per-stream RMSNorm boundaries."""

    def __init__(self, in_dim: int = 43) -> None:
        super().__init__()
        self.l1 = TriBlock(in_dim, d_tr=24, h_tr=3, d_int=12, d_mat=36, h_mat=3)
        self.to_l2 = nn.Sequential(nn.Linear(in_dim + self.l1.out_dim, 24), nn.LayerNorm(24))
        self.l2 = TriBlock(24, d_tr=24, h_tr=3, d_int=8, d_mat=24, h_mat=3)
        self.to_l3 = nn.Sequential(nn.Linear(in_dim + self.l2.out_dim, 24), nn.LayerNorm(24))
        self.l3 = TriBlock(24, d_tr=24, h_tr=3, d_int=8, d_mat=24, h_mat=3)

        tot = self.l1.out_dim + self.l2.out_dim + self.l3.out_dim
        self.h_fast = nn.Linear(24, 6)
        self.h_mid = nn.Linear(24, 6)
        self.h_glob = nn.Linear(tot, 6)
        self.h_fact = nn.Linear(tot, 4)
        self.h_reg = nn.Linear(tot, 1)

    def forward(self, z: torch.Tensor):
        T = z.shape[1]
        tr1, raw1, norm1 = self.l1(z)
        idx2 = list(range(3, T - 1, 4)) + [T - 1]
        x2 = self.to_l2(torch.cat([z[:, idx2], norm1[:, idx2].detach()], dim=-1))
        tr2, raw2, norm2 = self.l2(x2)
        # Level 3 ticks every 4 ticks of Level 2 (= every 16 raw steps) + final query
        idx3_raw = list(range(15, T - 1, 16)) + [T - 1]
        idx3_in2 = list(range(3, len(idx2) - 1, 4)) + [len(idx2) - 1]
        x3 = self.to_l3(torch.cat([z[:, idx3_raw], norm2[:, idx3_in2].detach()], dim=-1))
        _, raw3, _ = self.l3(x3)

        feat = torch.cat([raw1[:, -1], raw2[:, -1], raw3[:, -1]], dim=-1)
        return self.h_fast(tr1), self.h_mid(tr2), self.h_glob(feat), self.h_fact(feat), self.h_reg(feat).squeeze(-1)


def sample_3scale(B: int, n_glob: int, k_cb, v4_cb, af_cb, am_cb, ag_cb, gen):
    """n_glob chunks of 16 steps (default n_glob=4 -> 64 steps + 1 query = 65 steps)."""
    dk, dv, daf, dam, dag = k_cb.shape[1], v4_cb.shape[1], af_cb.shape[1], am_cb.shape[1], ag_cb.shape[1]
    n_tot = n_glob * 16
    T = n_tot + 1
    z = torch.zeros(B, T, dk + dv + daf + dam + dag + 1)
    y_fast_seq = torch.zeros(B, T, dtype=torch.long)
    n_mid = n_glob * 4
    y_mid_seq = torch.zeros(B, n_mid + 1, dtype=torch.long)
    y_glob = torch.zeros(B, dtype=torch.long)
    y_fact = torch.zeros(B, dtype=torch.long)
    y_sum = torch.zeros(B, dtype=torch.float32)

    for b in range(B):
        keys = torch.randperm(12, generator=gen)[:4]
        vals = torch.randint(0, 4, (4,), generator=gen)
        non_bnd = [t for t in range(n_tot) if (t + 1) % 4 != 0]
        f_pick = torch.randperm(len(non_bnd), generator=gen)[:4].tolist()
        fact_pos = {non_bnd[i] for i in f_pick}

        f_idx = 0
        pf, pm, pg = (0, 1, 2), (0, 1, 2), (0, 1, 2)
        impulses = torch.rand(n_tot, generator=gen) * 2.0 - 1.0
        mid_k = 0
        for t in range(n_tot):
            z[b, t, -1] = impulses[t]
            if t in fact_pos:
                z[b, t, :dk] = k_cb[keys[f_idx]]
                z[b, t, dk : dk + dv] = v4_cb[vals[f_idx]]
                f_idx += 1
            else:
                ai = int(torch.randint(0, 3, (1,), generator=gen).item())
                pf = s3_compose(pf, S3_GENS[ai])
                z[b, t, dk + dv : dk + dv + daf] = af_cb[ai]
            if (t + 1) % 4 == 0:
                mi = int(torch.randint(0, 3, (1,), generator=gen).item())
                pm = s3_compose(pm, S3_GENS[mi])
                z[b, t, dk + dv + daf : dk + dv + daf + dam] = am_cb[mi]
                y_mid_seq[b, mid_k] = S3_IDX[pm]
                mid_k += 1
            if (t + 1) % 16 == 0:
                gi = int(torch.randint(0, 3, (1,), generator=gen).item())
                pg = s3_compose(pg, S3_GENS[gi])
                z[b, t, dk + dv + daf + dam : dk + dv + daf + dam + dag] = ag_cb[gi]
            y_fast_seq[b, t] = S3_IDX[pf]

        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        y_fast_seq[b, -1] = S3_IDX[pf]
        y_mid_seq[b, -1] = S3_IDX[pm]
        y_glob[b] = S3_IDX[pg]
        y_fact[b] = int(vals[qi])
        y_sum[b] = impulses.sum() / 8.0

    return z, y_fast_seq, y_mid_seq, y_glob, y_fact, y_sum


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb = make_cb(12, 12, 201)
    v4_cb = make_cb(4, 12, 302)
    af_cb = make_cb(3, 6, 401)
    am_cb = make_cb(3, 6, 402)
    ag_cb = make_cb(3, 6, 403)

    eval_globs = (4, 8, 16, 24)  # T = 64 (1x), 128 (2x), 256 (4x), 384 (6x)
    log("=== 3-Scale Hierarchical Task (T=64 train -> 64, 128, 256, 384 eval; 2 seeds x 800 steps) ===")
    for name, fn in [
        ("Nested 2-Level (1->4)     ", lambda: Nested2On3Scale(43)),
        ("Nested 3-Level (1->4->16) ", lambda: Nested3On3Scale(43)),
    ]:
        agg = {g: {"fast": [], "mid": [], "glob": [], "fact": [], "r2": []} for g in eval_globs}
        n_p = 0
        t0 = time.perf_counter()
        last_m = None
        for s in (0, 1):
            torch.manual_seed(s)
            gtr = torch.Generator().manual_seed(s * 100 + 66)
            m = fn()
            n_p = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sup_fast = list(range(3, 64, 4)) + [64]
            sup_mid = [3, 7, 11, 15, 16]
            for _ in range(800):
                z, yfs, yms, yg, yfa, ysum = sample_3scale(64, 4, k_cb, v4_cb, af_cb, am_cb, ag_cb, gtr)
                lfs, lms, lg, lfa, psum = m(z)
                loss = (
                    F.cross_entropy(lfs[:, sup_fast].reshape(-1, 6), yfs[:, sup_fast].reshape(-1))
                    + F.cross_entropy(lms[:, sup_mid].reshape(-1, 6), yms[:, sup_mid].reshape(-1))
                    + F.cross_entropy(lg, yg)
                    + F.cross_entropy(lfa, yfa)
                    + 2.0 * F.mse_loss(psum, ysum)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            last_m = m
            with torch.no_grad():
                for ng in eval_globs:
                    ze, yfs, yms, yg, yfa, ysum = sample_3scale(256, ng, k_cb, v4_cb, af_cb, am_cb, ag_cb, torch.Generator().manual_seed(9000 + ng))
                    lfs, lms, lg, lfa, psum = m(ze)
                    agg[ng]["fast"].append((lfs[:, -1].argmax(-1) == yfs[:, -1]).float().mean().item() * 100.0)
                    agg[ng]["mid"].append((lms[:, -1].argmax(-1) == yms[:, -1]).float().mean().item() * 100.0)
                    agg[ng]["glob"].append((lg.argmax(-1) == yg).float().mean().item() * 100.0)
                    agg[ng]["fact"].append((lfa.argmax(-1) == yfa).float().mean().item() * 100.0)
                    mse = F.mse_loss(psum, ysum).item()
                    agg[ng]["r2"].append((1.0 - mse / max(ysum.var().item(), 1e-8)) * 100.0)

        sec = time.perf_counter() - t0
        # Latency at T=384 (batch=1)
        x384 = torch.randn(1, 385, 43)
        with torch.no_grad():
            last_m(x384)
            lt0 = time.perf_counter()
            for _ in range(10):
                last_m(x384)
            lat_ms = (time.perf_counter() - lt0) / 10 * 1000.0
        log(f"  {name} | params={n_p:6d} | train={sec/2:.1f}s/seed | T=384 lat={lat_ms:.1f}ms ({384/(lat_ms/1000):.0f} Hz)")
        for ng in eval_globs:
            T_n = ng * 16
            log(
                f"    T={T_n:3d} ({ng//4}x) | Fast={sum(agg[ng]['fast'])/2:5.1f}% | "
                f"Mid={sum(agg[ng]['mid'])/2:5.1f}% | Global={sum(agg[ng]['glob'])/2:5.1f}% | "
                f"Fact={sum(agg[ng]['fact'])/2:5.1f}% | R^2={sum(agg[ng]['r2'])/2:5.1f}%"
            )

    out_path = Path(ROOT) / "evidence" / "results" / "nested3_tristream.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

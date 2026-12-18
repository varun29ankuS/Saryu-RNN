"""Verification Suite: Saryu Independent Transport (g=0) + 2D Matrix Associative Memory.

Runs three controlled CPU experiments and logs to evidence/results/dual_transport_verify.txt:
  1. 3-seed Joint Mod-4 Phase (24 steps) + Static Fact Recall (32-way, 800 steps):
     GRU vs. Matrix2D vs. Parallel(PureHH [g=0], Matrix2D) at matched/smaller params,
     plus exact 4x4 Phase Confusion Matrix for Parallel(PureHH, Matrix2D).
  2. Gradual Additive-Write Sweep (g_cap in {0.0, 0.02, 0.10, 0.50}, 2 seeds, 600 steps)
     on 24-step Mod-4 Phase Counter to test the causal "Parasitic Attractor" effect.
  3. Non-Abelian S_3 (order 6, 12 steps) + Static Fact Recall (48-way, 2 seeds, 800 steps)
     to verify true non-commutativity (event-order sensitivity) + 100% fact preservation.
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

from robotics.saryu_jepa.householder_plus import HouseholderMatrixMemory
from robotics.saryu_jepa.memory import GRUEpisodeMemory


class PureHouseholderTransport(nn.Module):
    """Orthogonal Householder transport with controllable additive-write cap g_cap.

    When g_cap == 0.0: pure orthogonal transport h_t = H_2(x_t) H_1(x_t) h_{t-1}.
    When g_cap > 0.0:  h_t = (1 - g_t) * H_2 H_1 h_{t-1} + g_t * c_t,  g_t in (0, g_cap).
    """

    def __init__(self, in_dim: int, mem_dim: int = 32, n_heads: int = 4, n_refl: int = 2, g_cap: float = 0.0) -> None:
        super().__init__()
        assert mem_dim % n_heads == 0
        self.mem_dim = mem_dim
        self.n_heads = n_heads
        self.dh = mem_dim // n_heads
        self.n_refl = n_refl
        self.g_cap = float(g_cap)

        self.h0 = nn.Parameter(F.normalize(torch.randn(1, n_heads, self.dh), dim=-1))
        self.v_proj = nn.Linear(in_dim, n_heads * n_refl * self.dh, bias=False)
        self.b_proj = nn.Linear(in_dim, n_heads * n_refl)
        nn.init.constant_(self.b_proj.bias, 3.14159)
        if self.g_cap > 0.0:
            self.g_proj = nn.Linear(in_dim, n_heads)
            self.c_proj = nn.Linear(in_dim, mem_dim)
        self.out_proj = nn.Linear(mem_dim, mem_dim)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = z_seq.shape
        H, R, dh = self.n_heads, self.n_refl, self.dh
        u = F.normalize(self.v_proj(z_seq).view(B, T, H, R, dh), dim=-1, eps=1e-6)
        beta = 1.0 - torch.cos(self.b_proj(z_seq).view(B, T, H, R))
        if self.g_cap > 0.0:
            g_all = self.g_cap * torch.sigmoid(self.g_proj(z_seq)).unsqueeze(-1)  # [B, T, H, 1]
            c_all = self.c_proj(z_seq).view(B, T, H, dh)
        s = self.h0.expand(B, H, dh)
        outs = []
        for t in range(T):
            for r in range(R):
                ur = u[:, t, :, r, :]
                br = beta[:, t, :, r : r + 1]
                s = s - br * (s * ur).sum(-1, keepdim=True) * ur
            if self.g_cap > 0.0:
                gt = g_all[:, t]
                s = (1.0 - gt) * s + gt * c_all[:, t]
            outs.append(s.reshape(B, self.mem_dim))
        return self.out_proj(torch.stack(outs, dim=1))


class ParallelPureHHMatrix(nn.Module):
    """Dual-stream: PureHH Transport (g=0) || 2D Matrix Householder, cooperating via readout bus."""

    def __init__(self, latent_dim: int = 32, n_classes: int = 32) -> None:
        super().__init__()
        self.transport = PureHouseholderTransport(in_dim=latent_dim, mem_dim=32, n_heads=4, n_refl=2, g_cap=0.0)
        self.matrix = HouseholderMatrixMemory(latent_dim=latent_dim, action_dim=7, mem_dim=48, n_layers=2, n_heads=3)
        self.head = nn.Linear(32 + 48, n_classes)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = z_seq.shape
        a_zero = torch.zeros(B, T, 7, device=z_seq.device)
        return self.head(torch.cat([self.transport(z_seq)[:, -1], self.matrix(z_seq, a_zero)[:, -1]], dim=-1))


class MatchedMatrix2D(nn.Module):
    def __init__(self, latent_dim: int = 32, n_classes: int = 32) -> None:
        super().__init__()
        self.m = HouseholderMatrixMemory(latent_dim=latent_dim, action_dim=7, mem_dim=56, n_layers=2, n_heads=4)
        self.head = nn.Linear(56, n_classes)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.m(z_seq, torch.zeros(z_seq.shape[0], z_seq.shape[1], 7))[:, -1])


class MatchedGRU(nn.Module):
    def __init__(self, latent_dim: int = 32, n_classes: int = 32) -> None:
        super().__init__()
        self.m = GRUEpisodeMemory(latent_dim=latent_dim, action_dim=7, mem_dim=64, n_layers=2)
        self.head = nn.Linear(64, n_classes)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.m(z_seq, torch.zeros(z_seq.shape[0], z_seq.shape[1], 7))[:, -1])


def make_cb(n: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, dim, generator=g), dim=-1)


def sample_z4_joint(B: int, k_cb: torch.Tensor, v_cb: torch.Tensor, a_cb: torch.Tensor, gen: torch.Generator):
    dk, dv, da = k_cb.shape[1], v_cb.shape[1], a_cb.shape[1]
    T = 4 + 24 + 1
    z = torch.zeros(B, T, dk + dv + da)
    yj = torch.zeros(B, dtype=torch.long)
    yp = torch.zeros(B, dtype=torch.long)
    yf = torch.zeros(B, dtype=torch.long)
    deltas = [0, 1, -1]
    for b in range(B):
        keys = torch.randperm(12, generator=gen)[:4]
        vals = torch.randint(0, 8, (4,), generator=gen)
        for i in range(4):
            z[b, i, :dk] = k_cb[keys[i]]
            z[b, i, dk : dk + dv] = v_cb[vals[i]]
        phase = 0
        for t in range(24):
            ai = int(torch.randint(0, 3, (1,), generator=gen).item())
            phase = (phase + deltas[ai]) % 4
            z[b, 4 + t, dk + dv :] = a_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        yp[b], yf[b], yj[b] = phase, int(vals[qi]), phase * 8 + int(vals[qi])
    return z, yj, yp, yf


def sample_z4_pure(B: int, a_cb: torch.Tensor, gen: torch.Generator, T: int = 24):
    z = torch.zeros(B, T, a_cb.shape[1])
    y = torch.zeros(B, dtype=torch.long)
    deltas = [0, 1, -1]
    for b in range(B):
        phase = 0
        for t in range(T):
            ai = int(torch.randint(0, 3, (1,), generator=gen).item())
            phase = (phase + deltas[ai]) % 4
            z[b, t] = a_cb[ai]
        y[b] = phase
    return z, y


# Non-abelian symmetric group S_3 (6 permutations of (0,1,2))
S3_ELEMS = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
S3_IDX = {p: i for i, p in enumerate(S3_ELEMS)}
S3_GENS = [(0, 1, 2), (1, 0, 2), (0, 2, 1)]  # identity e, swap(0,1), swap(1,2)


def s3_compose(p: tuple[int, int, int], g: tuple[int, int, int]) -> tuple[int, int, int]:
    return (p[g[0]], p[g[1]], p[g[2]])


def sample_s3_joint(B: int, k_cb: torch.Tensor, v_cb: torch.Tensor, a_cb: torch.Tensor, gen: torch.Generator):
    """Non-abelian S_3 (12 steps, 6 states) + 4 static facts (8 values) = 48-way joint."""
    dk, dv, da = k_cb.shape[1], v_cb.shape[1], a_cb.shape[1]
    T = 4 + 12 + 1
    z = torch.zeros(B, T, dk + dv + da)
    yj = torch.zeros(B, dtype=torch.long)
    yp = torch.zeros(B, dtype=torch.long)
    yf = torch.zeros(B, dtype=torch.long)
    for b in range(B):
        keys = torch.randperm(12, generator=gen)[:4]
        vals = torch.randint(0, 8, (4,), generator=gen)
        for i in range(4):
            z[b, i, :dk] = k_cb[keys[i]]
            z[b, i, dk : dk + dv] = v_cb[vals[i]]
        perm = (0, 1, 2)
        for t in range(12):
            ai = int(torch.randint(0, 3, (1,), generator=gen).item())
            perm = s3_compose(perm, S3_GENS[ai])
            z[b, 4 + t, dk + dv :] = a_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        gid = S3_IDX[perm]
        yp[b], yf[b], yj[b] = gid, int(vals[qi]), gid * 8 + int(vals[qi])
    return z, yj, yp, yf


def train_and_eval_joint(model_fn, sampler, n_classes: int, n_facts: int, seed: int, steps: int = 800, bs: int = 64):
    torch.manual_seed(seed)
    gen_tr = torch.Generator().manual_seed(seed * 100 + 33)
    gen_ev = torch.Generator().manual_seed(7777)
    model = model_fn()
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    for _ in range(steps):
        z, yj, _, _ = sampler(bs, gen_tr)
        loss = F.cross_entropy(model(z), yj)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sec = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        z, yj, yp, yf = sampler(512, gen_ev)
        pred = model(z).argmax(dim=-1)
        p_hat = pred // n_facts
        f_hat = pred % n_facts
        aj = (pred == yj).float().mean().item() * 100.0
        ap = (p_hat == yp).float().mean().item() * 100.0
        af = (f_hat == yf).float().mean().item() * 100.0
        n_phase = n_classes // n_facts
        conf = torch.zeros(n_phase, n_phase, dtype=torch.long)
        for t_i, p_i in zip(yp.tolist(), p_hat.tolist()):
            conf[t_i, p_i] += 1
    return aj, ap, af, n_p, sec, conf


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb, v_cb, a_cb = make_cb(12, 12, 201), make_cb(8, 12, 202), make_cb(3, 8, 203)
    z4_sampler = lambda b, g: sample_z4_joint(b, k_cb, v_cb, a_cb, g)
    s3_sampler = lambda b, g: sample_s3_joint(b, k_cb, v_cb, a_cb, g)

    log("=== 1. Joint Z_4 Phase (24 steps) + Static Fact Recall (32-way, 3 seeds x 800 steps) ===")
    for name, fn in [
        ("Matched GRU", lambda: MatchedGRU(32, 32)),
        ("Matched Matrix2D", lambda: MatchedMatrix2D(32, 32)),
        ("Parallel(PureHH[g=0], Mat2D)", lambda: ParallelPureHHMatrix(32, 32)),
    ]:
        res = [train_and_eval_joint(fn, z4_sampler, 32, 8, seed=s, steps=800) for s in (0, 1, 2)]
        aj = [r[0] for r in res]
        ap = [r[1] for r in res]
        af = [r[2] for r in res]
        log(
            f"  {name:30s} | params={res[0][3]:6d} | "
            f"joint={sum(aj)/3:5.1f}% {[round(x,1) for x in aj]} | "
            f"phase={sum(ap)/3:5.1f}% | fact={sum(af)/3:5.1f}% | {sum(r[4] for r in res)/3:.1f}s/seed"
        )
        if "PureHH" in name:
            conf_sum = sum(r[5] for r in res)
            log("    4x4 Phase Confusion Matrix (rows=true 0..3, cols=pred 0..3, summed over 3 seeds):")
            for r_idx in range(4):
                log(f"      true {r_idx}: {conf_sum[r_idx].tolist()}")

    log("\n=== 2. Causal Additive-Write Sweep on Pure Z_4 (24 steps, 2 seeds x 600 steps) ===")
    for g_cap in (0.0, 0.02, 0.10, 0.50):
        accs = []
        for s in (0, 1):
            torch.manual_seed(s)
            gen_tr = torch.Generator().manual_seed(s * 100 + 55)
            gen_ev = torch.Generator().manual_seed(7777)
            m = nn.Sequential()
            tr = PureHouseholderTransport(in_dim=8, mem_dim=32, n_heads=4, n_refl=2, g_cap=g_cap)
            hd = nn.Linear(32, 4)
            opt = torch.optim.AdamW(list(tr.parameters()) + list(hd.parameters()), lr=3e-3, weight_decay=1e-4)
            for _ in range(600):
                z, y = sample_z4_pure(64, a_cb, gen_tr)
                loss = F.cross_entropy(hd(tr(z)[:, -1]), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(tr.parameters()) + list(hd.parameters()), 1.0)
                opt.step()
            tr.eval(); hd.eval()
            with torch.no_grad():
                z, y = sample_z4_pure(512, a_cb, gen_ev)
                accs.append((hd(tr(z)[:, -1]).argmax(dim=-1) == y).float().mean().item() * 100.0)
        log(f"  g_cap={g_cap:4.2f} | phase_acc={sum(accs)/2:5.1f}% {[round(x,1) for x in accs]}")

    log("\n=== 3. Non-Abelian S_3 (12 steps, order-sensitive!) + Static Facts (48-way, 2 seeds x 800 steps) ===")
    for name, fn in [
        ("Matched GRU", lambda: MatchedGRU(32, 48)),
        ("Matched Matrix2D", lambda: MatchedMatrix2D(32, 48)),
        ("Parallel(PureHH[g=0], Mat2D)", lambda: ParallelPureHHMatrix(32, 48)),
    ]:
        res = [train_and_eval_joint(fn, s3_sampler, 48, 8, seed=s, steps=800) for s in (0, 1)]
        aj = [r[0] for r in res]
        ap = [r[1] for r in res]
        af = [r[2] for r in res]
        log(
            f"  {name:30s} | params={res[0][3]:6d} | "
            f"joint={sum(aj)/2:5.1f}% {[round(x,1) for x in aj]} | "
            f"S3_acc={sum(ap)/2:5.1f}% (chance=16.7%) | fact={sum(af)/2:5.1f}%"
        )

    out_path = Path(ROOT) / "evidence" / "results" / "dual_transport_verify.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()

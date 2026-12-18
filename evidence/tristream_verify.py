"""Tri-Stream Verification Suite (CPU, auto-logs to evidence/results/tristream_verify.txt).

Directly tests all 4 controls requested after the 2-seed Dual vs. Tri-Stream result:
  1. 3-seed replication: Dual-Stream vs. Tri-Stream(dead integrator, alpha=0) vs. Tri-Stream(live)
     at matched ~31.8k params on Interleaved Static Facts + Non-Abelian S_3 + Continuous Sum.
  2. Dead-integrator ablation (alpha=0): exact same 16D pathway & params, zero temporal accumulation.
  3. Gradient conflict measurement: cos(grad_L_cls, grad_L_reg) on PureHH parameters.
  4. Zero-retraining length extrapolation: train T_ops=12 (16 steps) -> eval 1x, 2x, 4x, 8x
     on all three signals simultaneously (S3, fact, continuous R^2).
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
from robotics.saryu_jepa.householder_plus import HouseholderMatrixMemory


class ContinuousIntegrator(nn.Module):
    def __init__(self, in_dim: int, mem_dim: int = 16, dead: bool = False) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.dead = dead
        self.proj_x = nn.Linear(in_dim, mem_dim)
        self.proj_decay = nn.Linear(in_dim, mem_dim)
        nn.init.constant_(self.proj_decay.bias, 3.0)  # alpha ~ 0.95 initially

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = z_seq.shape
        x = self.proj_x(z_seq)
        if self.dead:
            # Exact same 16D pathway & parameter count, but alpha = 0 (zero temporal accumulation!)
            return x + 0.0 * self.proj_decay(z_seq)
        a = torch.sigmoid(self.proj_decay(z_seq))
        c = torch.zeros(B, self.mem_dim, device=z_seq.device)
        outs = []
        for t in range(T):
            c = a[:, t] * c + x[:, t]
            outs.append(c)
        return torch.stack(outs, dim=1)


class DualStreamTriTask(nn.Module):
    def __init__(self, in_dim: int = 33) -> None:
        super().__init__()
        self.transport = PureHouseholderTransport(in_dim=in_dim, mem_dim=32, n_heads=4, n_refl=2, g_cap=0.0)
        self.matrix = HouseholderMatrixMemory(latent_dim=in_dim, action_dim=7, mem_dim=48, n_layers=2, n_heads=3)
        self.head_cls = nn.Linear(80, 24)
        self.head_reg = nn.Linear(80, 1)

    def forward(self, z_seq: torch.Tensor):
        B, T, _ = z_seq.shape
        a_zero = torch.zeros(B, T, 7, device=z_seq.device)
        feat = torch.cat([self.transport(z_seq)[:, -1], self.matrix(z_seq, a_zero)[:, -1]], dim=-1)
        return self.head_cls(feat), self.head_reg(feat).squeeze(-1)


class TriStreamTriTask(nn.Module):
    def __init__(self, in_dim: int = 33, dead_integrator: bool = False) -> None:
        super().__init__()
        self.transport = PureHouseholderTransport(in_dim=in_dim, mem_dim=24, n_heads=3, n_refl=2, g_cap=0.0)
        self.integrator = ContinuousIntegrator(in_dim=in_dim, mem_dim=16, dead=dead_integrator)
        self.matrix = HouseholderMatrixMemory(latent_dim=in_dim, action_dim=7, mem_dim=48, n_layers=2, n_heads=3)
        self.head_cls = nn.Linear(88, 24)
        self.head_reg = nn.Linear(88, 1)

    def forward(self, z_seq: torch.Tensor):
        B, T, _ = z_seq.shape
        a_zero = torch.zeros(B, T, 7, device=z_seq.device)
        feat = torch.cat([
            self.transport(z_seq)[:, -1],
            self.integrator(z_seq)[:, -1],
            self.matrix(z_seq, a_zero)[:, -1],
        ], dim=-1)
        return self.head_cls(feat), self.head_reg(feat).squeeze(-1)


def sample_tri_task(B: int, n_ops: int, k_cb, v4_cb, a_cb, gen):
    """4 static facts + `n_ops` S_3 ops randomly interleaved + signed continuous impulse at every step."""
    dk, dv, da = k_cb.shape[1], v4_cb.shape[1], a_cb.shape[1]
    n_tot = 4 + n_ops
    T = n_tot + 1
    z = torch.zeros(B, T, dk + dv + da + 1)
    y_cls = torch.zeros(B, dtype=torch.long)
    y_s3 = torch.zeros(B, dtype=torch.long)
    y_f = torch.zeros(B, dtype=torch.long)
    y_sum = torch.zeros(B, dtype=torch.float32)
    for b in range(B):
        keys = torch.randperm(12, generator=gen)[:4]
        vals = torch.randint(0, 4, (4,), generator=gen)
        fact_pos = set(torch.randperm(n_tot, generator=gen)[:4].tolist())
        f_idx = 0
        perm = (0, 1, 2)
        impulses = torch.rand(n_tot, generator=gen) * 2.0 - 1.0
        for t in range(n_tot):
            z[b, t, -1] = impulses[t]
            if t in fact_pos:
                z[b, t, :dk] = k_cb[keys[f_idx]]
                z[b, t, dk : dk + dv] = v4_cb[vals[f_idx]]
                f_idx += 1
            else:
                ai = int(torch.randint(0, 3, (1,), generator=gen).item())
                perm = s3_compose(perm, S3_GENS[ai])
                z[b, t, dk + dv : dk + dv + da] = a_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        gid = S3_IDX[perm]
        y_s3[b], y_f[b], y_cls[b] = gid, int(vals[qi]), gid * 4 + int(vals[qi])
        y_sum[b] = impulses.sum() / 4.0
    return z, y_cls, y_s3, y_f, y_sum


def grad_cos_on_transport(model, z, yc, ysum) -> float:
    """Measure cosine similarity between grad(L_cls) and grad(L_reg) on PureHH parameters."""
    tr_params = [p for p in model.transport.parameters() if p.requires_grad]
    logits, pred_sum = model(z)
    l_cls = F.cross_entropy(logits, yc)
    l_reg = 2.0 * F.mse_loss(pred_sum, ysum)
    g_cls = torch.autograd.grad(l_cls, tr_params, retain_graph=True, allow_unused=True)
    g_reg = torch.autograd.grad(l_reg, tr_params, retain_graph=False, allow_unused=True)
    v1 = torch.cat([g.reshape(-1) for g in g_cls if g is not None])
    v2 = torch.cat([g.reshape(-1) for g in g_reg if g is not None])
    return float(F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item())


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb = make_cb(12, 12, 201)
    v4_cb = make_cb(4, 12, 302)
    a_cb = make_cb(3, 8, 203)

    log("=== 1. 3-Seed Replication + Dead-Integrator Control + Gradient Conflict (800 steps) ===")
    extrap_lens = (12, 24, 48, 96)
    tri_extrap = {L: {"s3": [], "f": [], "r2": []} for L in extrap_lens}

    for name, fn in [
        ("Dual-Stream (2 streams)", lambda: DualStreamTriTask(33)),
        ("Tri-Stream (DEAD alpha=0)", lambda: TriStreamTriTask(33, dead_integrator=True)),
        ("Tri-Stream (LIVE integ.)", lambda: TriStreamTriTask(33, dead_integrator=False)),
    ]:
        s3s, fs, mses, r2s, gcos_all = [], [], [], [], []
        n_p = 0
        for s in (0, 1, 2):
            torch.manual_seed(s)
            gtr = torch.Generator().manual_seed(s * 100 + 99)
            gev = torch.Generator().manual_seed(8888)
            m = fn()
            n_p = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            gcos_s = []
            for step in range(1, 801):
                z, yc, _, _, ysum = sample_tri_task(64, 12, k_cb, v4_cb, a_cb, gtr)
                if step in (100, 300, 600):
                    gcos_s.append(grad_cos_on_transport(m, z, yc, ysum))
                logits, pred_sum = m(z)
                loss = F.cross_entropy(logits, yc) + 2.0 * F.mse_loss(pred_sum, ysum)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            gcos_all.append(sum(gcos_s) / len(gcos_s))

            m.eval()
            with torch.no_grad():
                z, yc, ys3, yf, ysum = sample_tri_task(512, 12, k_cb, v4_cb, a_cb, gev)
                logits, pred_sum = m(z)
                pred = logits.argmax(dim=-1)
                s3s.append(((pred // 4) == ys3).float().mean().item() * 100.0)
                fs.append(((pred % 4) == yf).float().mean().item() * 100.0)
                mse = F.mse_loss(pred_sum, ysum).item()
                var = ysum.var().item()
                mses.append(mse)
                r2s.append((1.0 - mse / max(var, 1e-8)) * 100.0)

                if "LIVE" in name:
                    for L in extrap_lens:
                        ze, _, ys3e, yfe, ysume = sample_tri_task(512, L, k_cb, v4_cb, a_cb, torch.Generator().manual_seed(7000 + L))
                        le, pse = m(ze)
                        pe = le.argmax(dim=-1)
                        tri_extrap[L]["s3"].append(((pe // 4) == ys3e).float().mean().item() * 100.0)
                        tri_extrap[L]["f"].append(((pe % 4) == yfe).float().mean().item() * 100.0)
                        me = F.mse_loss(pse, ysume).item()
                        ve = ysume.var().item()
                        tri_extrap[L]["r2"].append((1.0 - me / max(ve, 1e-8)) * 100.0)

        log(
            f"  {name:26s} | params={n_p:6d} | "
            f"S3={sum(s3s)/3:5.1f}% {[round(x,1) for x in s3s]} | "
            f"fact={sum(fs)/3:5.1f}% | R^2={sum(r2s)/3:5.1f}% | "
            f"grad_cos(PureHH)={sum(gcos_all)/3:+.3f}"
        )

    log("\n=== 2. Tri-Stream (LIVE) Zero-Retraining Length Extrapolation (3 seeds, T_ops=12 -> 96) ===")
    for L in extrap_lens:
        log(
            f"  T_ops={L:2d} ({L//12}x) | S3={sum(tri_extrap[L]['s3'])/3:5.1f}% | "
            f"fact={sum(tri_extrap[L]['f'])/3:5.1f}% | cont R^2={sum(tri_extrap[L]['r2'])/3:5.1f}%"
        )

    out_path = Path(ROOT) / "evidence" / "results" / "tristream_verify.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved verified Tri-Stream results to {out_path}")


if __name__ == "__main__":
    main()

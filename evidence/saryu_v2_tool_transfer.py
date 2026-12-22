"""Saryu v2 CPU Proof (#51): Closed-Loop Self-Correction + Zero-Shot Multi-Goal Tool Transfer.

Task (true Haar-uniform O(8), ZERO teacher pairs, 100% frozen weights at eval):
  - Each episode samples a brand-new unseen 8D orthogonal tool/remapping R in O(8)
    (Haar-corrected via Q * sign(diag(R)) so blind chance = 0.000), plus THREE
    independent unit goals g1, g2, g3.
  - Tries 1..8: Agent acts closed-loop toward Goal 1 (g1), seeing only its own past
                [a_{t-1}, o_{t-1}, g_cur, r_{t-1}, try_id].
  - Try 9:      Goal switches to brand-new Goal 2 (g2) -- ZERO-SHOT 1st try with same tool R!
  - Try 10:     Goal switches to brand-new Goal 3 (g3) -- ZERO-SHOT 1st try with same tool R!

Fair controls (all 5 architectures trained identically, 2 seeds, 900 steps, B=64):
  1. Blind MLP (7.0k):        open-loop sanity check (verifies ~0.000 Haar chance).
  2. Reactive MLP (7.0k):     1-step closed-loop feedback (no multi-step memory).
  3. GRU (20.5k):             1D vector recurrent state (full history).
  4. Transformer 2L (40.3k):  O(T^2) full-context self-attention ceiling.
  5. Matrix2D (12.6k):        O(1) 2D Householder fast weights (small residual init).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from robotics.saryu_jepa.householder_plus import HouseholderMatrixLayer

D = 8
N_TRIES = 10  # Tries 0..7 = g1, Try 8 = g2 (0-shot), Try 9 = g3 (0-shot)


def sample_haar_multigoal(B: int):
    Q, R_qr = torch.linalg.qr(torch.randn(B, D, D))
    sign = torch.sign(torch.diagonal(R_qr, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    Q = Q * sign.unsqueeze(-2)
    g1 = F.normalize(torch.randn(B, D), dim=-1)
    g2 = F.normalize(torch.randn(B, D), dim=-1)
    g3 = F.normalize(torch.randn(B, D), dim=-1)
    return Q, g1, g2, g3


class ToolAgent(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        in_d = 3 * D + 1 + N_TRIES
        if kind in ("blind", "mlp"):
            self.net = nn.Sequential(nn.Linear(in_d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, D))
        elif kind == "gru":
            self.inp = nn.Linear(in_d, 32)
            self.core = nn.GRU(32, 64, batch_first=True)
            self.out = nn.Linear(64, D)
        elif kind == "tfm":
            self.inp = nn.Linear(in_d, 48)
            layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0.0, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.out = nn.Linear(48, D)
        elif kind == "m2d":
            self.inp = nn.Linear(in_d, 32)
            self.l1 = HouseholderMatrixLayer(mem_dim=32, n_heads=4)
            self.l2 = HouseholderMatrixLayer(mem_dim=32, n_heads=4)
            self.out = nn.Linear(32, D)


def run_seed(kind: str, seed: int, steps: int = 900):
    torch.manual_seed(seed)
    agent = ToolAgent(kind)
    opt = torch.optim.AdamW(agent.parameters(), lr=3e-3)
    eye_t = torch.eye(N_TRIES)

    def rollout(B: int, R, g1, g2, g3):
        prev_a = torch.zeros(B, D)
        prev_o = torch.zeros(B, D)
        prev_r = torch.zeros(B, 1)
        if kind == "gru":
            h = torch.zeros(1, B, 64)
        elif kind == "m2d":
            s1 = agent.l1.init_state(B, g1.device)
            s2 = agent.l2.init_state(B, g1.device)
        elif kind == "tfm":
            hist = []

        rs = []
        for t in range(N_TRIES):
            g_cur = g1 if t < 8 else (g2 if t == 8 else g3)
            r_in = prev_r if t < 8 else torch.zeros(B, 1)
            t_oh = eye_t[t].unsqueeze(0).expand(B, -1)
            if kind == "blind":
                tok = torch.cat([torch.zeros(B, D), torch.zeros(B, D), g_cur, torch.zeros(B, 1), t_oh], dim=-1)
                a_t = F.normalize(agent.net(tok), dim=-1, eps=1e-6)
            elif kind == "mlp":
                tok = torch.cat([prev_a, prev_o, g_cur, r_in, t_oh], dim=-1)
                a_t = F.normalize(agent.net(tok), dim=-1, eps=1e-6)
            elif kind == "gru":
                x0 = agent.inp(torch.cat([prev_a, prev_o, g_cur, r_in, t_oh], dim=-1)).unsqueeze(1)
                out_t, h = agent.core(x0, h)
                a_t = F.normalize(agent.out(out_t[:, 0]), dim=-1, eps=1e-6)
            elif kind == "tfm":
                tok = torch.cat([prev_a, prev_o, g_cur, r_in, t_oh], dim=-1)
                hist.append(tok)
                seq = torch.stack(hist, dim=1)
                enc_out = agent.enc(agent.inp(seq))[:, -1]
                a_t = F.normalize(agent.out(enc_out), dim=-1, eps=1e-6)
            else:
                x0 = agent.inp(torch.cat([prev_a, prev_o, g_cur, r_in, t_oh], dim=-1))
                y1, s1 = agent.l1.step(x0, s1)
                h1 = x0 + y1  # amplified skip (2*x0 + out1): clean step-0 signal without throttling out_proj grad
                y2, s2 = agent.l2.step(h1, s2)
                h2 = h1 + y2
                a_t = F.normalize(agent.out(h2), dim=-1, eps=1e-6)

            o_t = torch.einsum("bij,bj->bi", R, a_t)
            r_t = F.cosine_similarity(o_t, g_cur, dim=-1, eps=1e-6)
            rs.append(r_t)
            prev_a, prev_o, prev_r = a_t, o_t, r_t.unsqueeze(-1)
        return rs

    for _ in range(steps):
        B = 64
        R, g1, g2, g3 = sample_haar_multigoal(B)
        rs = rollout(B, R, g1, g2, g3)
        losses = []
        for t in range(1, N_TRIES):
            w = 1.0 if t >= 7 else 0.1
            losses.append(w * (1.0 - rs[t]).mean())
        loss = sum(losses) / len(losses)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        opt.step()

    agent.eval()
    with torch.no_grad():
        torch.manual_seed(999)
        R, g1, g2, g3 = sample_haar_multigoal(512)
        t_eval = time.perf_counter()
        rs = rollout(512, R, g1, g2, g3)
        ms_ep = (time.perf_counter() - t_eval) * 1000.0 / 512.0
        scores = {t + 1: rs[t].mean().item() for t in range(N_TRIES)}
    return sum(p.numel() for p in agent.parameters()), scores, ms_ep


def main():
    t0 = time.time()
    print("=== Saryu v2 (#51): Closed-Loop Self-Correction + Zero-Shot Multi-Goal Tool Transfer (Haar O(8), 2 seeds) ===", flush=True)
    print(
        f"{'Agent (frozen eval)':<28s} | {'Params':>6s} | {'G1 Try1':>7s} | {'G1 Try8':>7s} | "
        f"{'G2 0-shot':>9s} | {'G3 0-shot':>9s} | {'ms/ep':>6s}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for kind, label in (
        ("blind", "Blind MLP (open-loop)"),
        ("mlp", "Reactive MLP (1-step fb)"),
        ("gru", "GRU (1D vector state)"),
        ("tfm", "Transformer 2L (O(T^2))"),
        ("m2d", "Matrix2D (O(1) 2D state)"),
    ):
        runs = [run_seed(kind, s) for s in (0, 1)]
        np_ = runs[0][0]
        avg = {k: sum(r[1][k] for r in runs) / 2 for k in (1, 8, 9, 10)}
        ms = sum(r[2] for r in runs) / 2
        print(
            f"{label:<28s} | {np_/1e3:4.1f}k | {avg[1]:+.3f} | {avg[8]:+.3f} | "
            f"{avg[9]:+9.3f} | {avg[10]:+9.3f} | {ms:5.2f}",
            flush=True,
        )
    print(f"Done in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

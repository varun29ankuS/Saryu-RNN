"""Extreme Length Extrapolation for Nested 2-Level Tri-Stream (24 -> 48 -> 96 -> 192 -> 384 steps = 16x!).

Trains ONLY on 24-step hierarchical episodes (6 chunks x 4 steps, 2 seeds x 800 steps)
with dense chunk-end supervision, then evaluates frozen weights at:
  24 (1x), 48 (2x), 96 (4x), 192 (8x), and 384 (16x) steps (zero retraining!).
Logs to evidence/results/nested_tristream_extrap.txt.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evidence.dual_transport_verify import make_cb
from scratch.verify_nested_dense import NestedTriDense, sample_nested_dense


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb = make_cb(12, 12, 201)
    v4_cb = make_cb(4, 12, 302)
    af_cb = make_cb(3, 6, 401)
    am_cb = make_cb(3, 6, 402)

    chunk_counts = (6, 12, 24, 48, 96)  # 24, 48, 96, 192, 384 steps (1x -> 16x!)
    agg = {c: {"fast": [], "macro": [], "fact": [], "r2": []} for c in chunk_counts}
    n_p = 0
    t0 = time.perf_counter()

    for s in (0, 1):
        torch.manual_seed(s)
        gtr = torch.Generator().manual_seed(s * 100 + 55)
        m = NestedTriDense(37, stride=4)
        n_p = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        sup_idxs = [3, 7, 11, 15, 19, 23, 24]
        for _ in range(800):
            z, yf_seq, ym, yfa, ysum = sample_nested_dense(64, 6, k_cb, v4_cb, af_cb, am_cb, gtr)
            lf_seq, lm, lfa, psum = m(z)
            l_fast = F.cross_entropy(lf_seq[:, sup_idxs, :].reshape(-1, 6), yf_seq[:, sup_idxs].reshape(-1))
            loss = l_fast + F.cross_entropy(lm, ym) + F.cross_entropy(lfa, yfa) + 2.0 * F.mse_loss(psum, ysum)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        m.eval()
        with torch.no_grad():
            for n_ch in chunk_counts:
                ze, yfe, yme, yfae, ysume = sample_nested_dense(
                    256, n_ch, k_cb, v4_cb, af_cb, am_cb, torch.Generator().manual_seed(8000 + n_ch)
                )
                lfe, lme, lfae, psume = m(ze)
                agg[n_ch]["fast"].append((lfe[:, -1].argmax(-1) == yfe[:, -1]).float().mean().item() * 100.0)
                agg[n_ch]["macro"].append((lme.argmax(-1) == yme).float().mean().item() * 100.0)
                agg[n_ch]["fact"].append((lfae.argmax(-1) == yfae).float().mean().item() * 100.0)
                mse = F.mse_loss(psume, ysume).item()
                agg[n_ch]["r2"].append((1.0 - mse / max(ysume.var().item(), 1e-8)) * 100.0)

    sec = time.perf_counter() - t0
    log(f"=== Nested 2-Level Tri-Stream Extreme Extrapolation (Train=24 steps -> Eval up to 384 steps = 16x!) ===")
    log(f"    params={n_p} | 2 seeds x 800 steps | total={sec:.1f}s")
    for n_ch in chunk_counts:
        steps_n = n_ch * 4
        mult = steps_n // 24
        log(
            f"  T={steps_n:3d} ({mult:2d}x) | "
            f"Fast_S3={sum(agg[n_ch]['fast'])/2:5.1f}% {[round(x,1) for x in agg[n_ch]['fast']]} | "
            f"Macro_S3={sum(agg[n_ch]['macro'])/2:5.1f}% {[round(x,1) for x in agg[n_ch]['macro']]} | "
            f"Fact={sum(agg[n_ch]['fact'])/2:5.1f}% | "
            f"R^2={sum(agg[n_ch]['r2'])/2:5.1f}%"
        )

    out_path = Path(ROOT) / "evidence" / "results" / "nested_tristream_extrap.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

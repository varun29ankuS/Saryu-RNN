"""CPU Stress Tests for Saryu Dual-Stream (PureHH[g=0] || Matrix2D).

Logs to evidence/results/dual_transport_stress.txt:
  Test A: Zero-retraining length extrapolation on Non-Abelian S_3 + Static Facts
          Train at T_ops = 12, evaluate frozen weights at T_ops in {12, 24, 48, 96} (2 seeds).
  Test B: Randomly Interleaved Facts + Non-Abelian S_3 Transitions (no manual phase boundary!)
          4 fact writes + 12 S_3 ops shuffled randomly across 16 steps (2 seeds x 800 steps),
          comparing Matched Matrix2D (38.0k) vs. Parallel(PureHH[g=0], Matrix2D) (33.5k).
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

from evidence.dual_transport_verify import (
    MatchedMatrix2D,
    ParallelPureHHMatrix,
    S3_GENS,
    S3_IDX,
    make_cb,
    s3_compose,
)


def sample_s3_len(B: int, n_ops: int, k_cb: torch.Tensor, v_cb: torch.Tensor, a_cb: torch.Tensor, gen: torch.Generator):
    """4 static facts followed by `n_ops` S_3 transitions + 1 query."""
    dk, dv, da = k_cb.shape[1], v_cb.shape[1], a_cb.shape[1]
    T = 4 + n_ops + 1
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
        for t in range(n_ops):
            ai = int(torch.randint(0, 3, (1,), generator=gen).item())
            perm = s3_compose(perm, S3_GENS[ai])
            z[b, 4 + t, dk + dv :] = a_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        gid = S3_IDX[perm]
        yp[b], yf[b], yj[b] = gid, int(vals[qi]), gid * 8 + int(vals[qi])
    return z, yj, yp, yf


def sample_s3_interleaved(B: int, n_ops: int, k_cb: torch.Tensor, v_cb: torch.Tensor, a_cb: torch.Tensor, gen: torch.Generator):
    """4 static facts and `n_ops` S_3 transitions RANDOMLY INTERLEAVED across (4 + n_ops) steps + 1 query."""
    dk, dv, da = k_cb.shape[1], v_cb.shape[1], a_cb.shape[1]
    n_tot = 4 + n_ops
    T = n_tot + 1
    z = torch.zeros(B, T, dk + dv + da)
    yj = torch.zeros(B, dtype=torch.long)
    yp = torch.zeros(B, dtype=torch.long)
    yf = torch.zeros(B, dtype=torch.long)
    for b in range(B):
        keys = torch.randperm(12, generator=gen)[:4]
        vals = torch.randint(0, 8, (4,), generator=gen)
        fact_pos = set(torch.randperm(n_tot, generator=gen)[:4].tolist())
        f_idx = 0
        perm = (0, 1, 2)
        for t in range(n_tot):
            if t in fact_pos:
                z[b, t, :dk] = k_cb[keys[f_idx]]
                z[b, t, dk : dk + dv] = v_cb[vals[f_idx]]
                f_idx += 1
            else:
                ai = int(torch.randint(0, 3, (1,), generator=gen).item())
                perm = s3_compose(perm, S3_GENS[ai])
                z[b, t, dk + dv :] = a_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        gid = S3_IDX[perm]
        yp[b], yf[b], yj[b] = gid, int(vals[qi]), gid * 8 + int(vals[qi])
    return z, yj, yp, yf


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb, v_cb, a_cb = make_cb(12, 12, 201), make_cb(8, 12, 202), make_cb(3, 8, 203)

    log("=== Test A: Zero-Retraining Length Extrapolation (Train T_ops=12 -> Eval T_ops=12, 24, 48, 96; 2 seeds) ===")
    extrap_lens = (12, 24, 48, 96)
    for name, fn in [
        ("Matched Matrix2D", lambda: MatchedMatrix2D(32, 48)),
        ("Saryu Dual-Stream", lambda: ParallelPureHHMatrix(32, 48)),
    ]:
        agg = {L: {"j": [], "s3": [], "f": []} for L in extrap_lens}
        n_p = 0
        for s in (0, 1):
            torch.manual_seed(s)
            gen_tr = torch.Generator().manual_seed(s * 100 + 33)
            model = fn()
            n_p = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            for _ in range(800):
                z, yj, _, _ = sample_s3_len(64, 12, k_cb, v_cb, a_cb, gen_tr)
                loss = F.cross_entropy(model(z), yj)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                for L in extrap_lens:
                    gen_ev = torch.Generator().manual_seed(7777 + L)
                    z, yj, yp, yf = sample_s3_len(512, L, k_cb, v_cb, a_cb, gen_ev)
                    pred = model(z).argmax(dim=-1)
                    agg[L]["j"].append((pred == yj).float().mean().item() * 100.0)
                    agg[L]["s3"].append(((pred // 8) == yp).float().mean().item() * 100.0)
                    agg[L]["f"].append(((pred % 8) == yf).float().mean().item() * 100.0)

        log(f"  {name} (params={n_p}):")
        for L in extrap_lens:
            jm = sum(agg[L]["j"]) / 2
            s3m = sum(agg[L]["s3"]) / 2
            fm = sum(agg[L]["f"]) / 2
            log(f"    T_ops={L:2d} ({L//12}x) | joint={jm:5.1f}% | S3={s3m:5.1f}% | fact={fm:5.1f}%")

    log("\n=== Test B: Randomly Interleaved Facts + S_3 Ops (No Phase Boundary, 2 seeds x 800 steps) ===")
    for name, fn in [
        ("Matched Matrix2D", lambda: MatchedMatrix2D(32, 48)),
        ("Saryu Dual-Stream", lambda: ParallelPureHHMatrix(32, 48)),
    ]:
        ajs, aps, afs, secs = [], [], [], []
        n_p = 0
        for s in (0, 1):
            torch.manual_seed(s)
            gen_tr = torch.Generator().manual_seed(s * 100 + 77)
            gen_ev = torch.Generator().manual_seed(9999)
            model = fn()
            n_p = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(800):
                z, yj, _, _ = sample_s3_interleaved(64, 12, k_cb, v_cb, a_cb, gen_tr)
                loss = F.cross_entropy(model(z), yj)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            secs.append(time.perf_counter() - t0)
            model.eval()
            with torch.no_grad():
                z, yj, yp, yf = sample_s3_interleaved(512, 12, k_cb, v_cb, a_cb, gen_ev)
                pred = model(z).argmax(dim=-1)
                ajs.append((pred == yj).float().mean().item() * 100.0)
                aps.append(((pred // 8) == yp).float().mean().item() * 100.0)
                afs.append(((pred % 8) == yf).float().mean().item() * 100.0)
        log(
            f"  {name:22s} | params={n_p:6d} | joint={sum(ajs)/2:5.1f}% {[round(x,1) for x in ajs]} | "
            f"S3={sum(aps)/2:5.1f}% | fact={sum(afs)/2:5.1f}% | {sum(secs)/2:.1f}s/seed"
        )

    out_path = Path(ROOT) / "evidence" / "results" / "dual_transport_stress.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved stress test results to {out_path}")


if __name__ == "__main__":
    main()

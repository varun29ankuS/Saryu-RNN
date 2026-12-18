"""CPU Verification Part 2: Component Ablations, 128-Step Interleaving, Algebraic Operator Audit, Unseen Bigrams, and S_4 (24 states).

Logs to evidence/results/dual_transport_ablations.txt:
  1. Component Ablation (PureHH-only vs Matrix2D-only vs Saryu Dual-Stream) on Interleaved S_3 + Facts,
     plus zero-retraining extrapolation to T_ops = 12, 32, 64, 128 interleaved events (2 seeds).
  2. Algebraic Operator Audit on trained PureHH matrices M(g) = H_2(g) H_1(g):
     - Orthogonality ||M^T M - I||_F
     - Fact-token identity ||M(fact) - I||_F
     - S_3 group relations: ||M(s1)^2 - I||, ||M(s2)^2 - I||, braid ||M(s1)M(s2)M(s1) - M(s2)M(s1)M(s2)||
     - Non-commutativity ||M(s1)M(s2) - M(s2)M(s1)||
  3. Unseen Composition Generalization: train with adjacent bigram (s1, s2) completely forbidden,
     evaluate on held-out sequences rich in unseen (s1, s2) compositions.
  4. Larger Non-Abelian Group S_4 (24 states, 12 steps) + 4 Static Facts (4 values -> 96-way joint).
"""

from __future__ import annotations

import itertools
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
    MatchedMatrix2D,
    ParallelPureHHMatrix,
    PureHouseholderTransport,
    S3_GENS,
    S3_IDX,
    make_cb,
    s3_compose,
)
from evidence.dual_transport_stress import sample_s3_interleaved


class PureHHOnly(nn.Module):
    def __init__(self, latent_dim: int = 32, n_classes: int = 48) -> None:
        super().__init__()
        self.transport = PureHouseholderTransport(in_dim=latent_dim, mem_dim=32, n_heads=4, n_refl=2, g_cap=0.0)
        self.head = nn.Linear(32, n_classes)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.transport(z_seq)[:, -1])


@torch.no_grad()
def extract_hh_matrix(tr: PureHouseholderTransport, x_vec: torch.Tensor) -> torch.Tensor:
    """Return exact [H, dh, dh] orthogonal transition matrix M(x) = H_2(x) H_1(x) for input x_vec [1, D]."""
    H, R, dh = tr.n_heads, tr.n_refl, tr.dh
    u = F.normalize(tr.v_proj(x_vec).view(H, R, dh), dim=-1, eps=1e-6)
    beta = 1.0 - torch.cos(tr.b_proj(x_vec).view(H, R))
    eye = torch.eye(dh, device=x_vec.device).unsqueeze(0).expand(H, dh, dh).clone()
    M = eye
    for r in range(R):
        ur = u[:, r, :]  # [H, dh]
        br = beta[:, r].view(H, 1, 1)
        Hr = eye - br * torch.matmul(ur.unsqueeze(-1), ur.unsqueeze(-2))
        M = torch.matmul(Hr, M)
    return M


def audit_operators(tr: PureHouseholderTransport, k_cb: torch.Tensor, v_cb: torch.Tensor, a_cb: torch.Tensor) -> dict[str, float]:
    dk, dv, da = k_cb.shape[1], v_cb.shape[1], a_cb.shape[1]
    D = dk + dv + da
    I = torch.eye(tr.dh).unsqueeze(0).expand(tr.n_heads, tr.dh, tr.dh)

    def mk_op(ai: int) -> torch.Tensor:
        x = torch.zeros(1, D)
        x[0, dk + dv :] = a_cb[ai]
        return extract_hh_matrix(tr, x)

    Me, Ms1, Ms2 = mk_op(0), mk_op(1), mk_op(2)
    # Average operator over 8 random fact tokens
    f_errs = []
    for i in range(8):
        x = torch.zeros(1, D)
        x[0, :dk] = k_cb[i]
        x[0, dk : dk + dv] = v_cb[i]
        Mf = extract_hh_matrix(tr, x)
        f_errs.append((Mf - I).norm(dim=(-2, -1)).mean().item())

    orth_err = max(
        (torch.matmul(M.transpose(-1, -2), M) - I).norm(dim=(-2, -1)).max().item()
        for M in (Me, Ms1, Ms2)
    )
    e_id_err = (Me - I).norm(dim=(-2, -1)).mean().item()
    s1_sq_err = (torch.matmul(Ms1, Ms1) - I).norm(dim=(-2, -1)).mean().item()
    s2_sq_err = (torch.matmul(Ms2, Ms2) - I).norm(dim=(-2, -1)).mean().item()
    braid_lhs = torch.matmul(Ms1, torch.matmul(Ms2, Ms1))
    braid_rhs = torch.matmul(Ms2, torch.matmul(Ms1, Ms2))
    braid_err = (braid_lhs - braid_rhs).norm(dim=(-2, -1)).mean().item()
    noncomm = (torch.matmul(Ms1, Ms2) - torch.matmul(Ms2, Ms1)).norm(dim=(-2, -1)).mean().item()
    return {
        "orth_err": orth_err,
        "e_id_err": e_id_err,
        "fact_id_err": sum(f_errs) / len(f_errs),
        "s1_sq_err": s1_sq_err,
        "s2_sq_err": s2_sq_err,
        "braid_err": braid_err,
        "noncomm": noncomm,
    }


def sample_s3_bigram_split(B: int, n_ops: int, k_cb, v_cb, a_cb, gen, forbid_12: bool):
    """If forbid_12=True, NEVER allow adjacent (s1, s2); if False, REQUIRE at least 3 adjacent (s1, s2) pairs."""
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
        while True:
            ops = [int(torch.randint(0, 3, (1,), generator=gen).item()) for _ in range(n_ops)]
            c12 = sum(1 for i in range(n_ops - 1) if ops[i] == 1 and ops[i + 1] == 2)
            if (forbid_12 and c12 == 0) or ((not forbid_12) and c12 >= 3):
                break
        perm = (0, 1, 2)
        for t, ai in enumerate(ops):
            perm = s3_compose(perm, S3_GENS[ai])
            z[b, 4 + t, dk + dv :] = a_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        gid = S3_IDX[perm]
        yp[b], yf[b], yj[b] = gid, int(vals[qi]), gid * 8 + int(vals[qi])
    return z, yj, yp, yf


# S_4: 24 permutations of (0,1,2,3), generated by e, swap(0,1), swap(1,2), swap(2,3)
S4_ELEMS = list(itertools.permutations((0, 1, 2, 3)))
S4_IDX = {p: i for i, p in enumerate(S4_ELEMS)}
S4_GENS = [(0, 1, 2, 3), (1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)]


def s4_compose(p: tuple[int, ...], g: tuple[int, ...]) -> tuple[int, ...]:
    return (p[g[0]], p[g[1]], p[g[2]], p[g[3]])


def sample_s4_joint(B: int, n_ops: int, k_cb, v_cb, a4_cb, gen):
    """Non-abelian S_4 (24 states, 12 steps) + 4 static facts (4 values) = 96-way joint."""
    dk, dv, da = k_cb.shape[1], v_cb.shape[1], a4_cb.shape[1]
    T = 4 + n_ops + 1
    z = torch.zeros(B, T, dk + dv + da)
    yj = torch.zeros(B, dtype=torch.long)
    yp = torch.zeros(B, dtype=torch.long)
    yf = torch.zeros(B, dtype=torch.long)
    for b in range(B):
        keys = torch.randperm(12, generator=gen)[:4]
        vals = torch.randint(0, 4, (4,), generator=gen)
        for i in range(4):
            z[b, i, :dk] = k_cb[keys[i]]
            z[b, i, dk : dk + dv] = v_cb[vals[i]]
        perm = (0, 1, 2, 3)
        for t in range(n_ops):
            ai = int(torch.randint(0, 4, (1,), generator=gen).item())
            perm = s4_compose(perm, S4_GENS[ai])
            z[b, 4 + t, dk + dv :] = a4_cb[ai]
        qi = int(torch.randint(0, 4, (1,), generator=gen).item())
        z[b, -1, :dk] = k_cb[keys[qi]]
        gid = S4_IDX[perm]
        yp[b], yf[b], yj[b] = gid, int(vals[qi]), gid * 4 + int(vals[qi])
    return z, yj, yp, yf


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb, v_cb, a_cb = make_cb(12, 12, 201), make_cb(8, 12, 202), make_cb(3, 8, 203)

    # 1. Component Ablation + Long Interleaved Extrapolation (12, 32, 64, 128)
    log("=== 1. Component Ablation & Interleaved Length Extrapolation (Train T_ops=12 -> Eval 12, 32, 64, 128; 2 seeds) ===")
    test_lens = (12, 32, 64, 128)
    trained_dual = None
    for name, fn in [
        ("PureHH-only (g=0)", lambda: PureHHOnly(32, 48)),
        ("Matrix2D-only", lambda: MatchedMatrix2D(32, 48)),
        ("Saryu Dual-Stream", lambda: ParallelPureHHMatrix(32, 48)),
    ]:
        agg = {L: {"j": [], "s3": [], "f": []} for L in test_lens}
        n_p = 0
        for s in (0, 1):
            torch.manual_seed(s)
            gen_tr = torch.Generator().manual_seed(s * 100 + 77)
            model = fn()
            n_p = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            for _ in range(800):
                z, yj, _, _ = sample_s3_interleaved(64, 12, k_cb, v_cb, a_cb, gen_tr)
                loss = F.cross_entropy(model(z), yj)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            if name == "Saryu Dual-Stream" and s == 0:
                trained_dual = model
            with torch.no_grad():
                for L in test_lens:
                    gen_ev = torch.Generator().manual_seed(9999 + L)
                    z, yj, yp, yf = sample_s3_interleaved(512, L, k_cb, v_cb, a_cb, gen_ev)
                    pred = model(z).argmax(dim=-1)
                    agg[L]["j"].append((pred == yj).float().mean().item() * 100.0)
                    agg[L]["s3"].append(((pred // 8) == yp).float().mean().item() * 100.0)
                    agg[L]["f"].append(((pred % 8) == yf).float().mean().item() * 100.0)

        log(f"  {name} (params={n_p}):")
        for L in test_lens:
            log(
                f"    Interleaved T_ops={L:3d} | joint={sum(agg[L]['j'])/2:5.1f}% | "
                f"S3={sum(agg[L]['s3'])/2:5.1f}% | fact={sum(agg[L]['f'])/2:5.1f}%"
            )

    # 2. Algebraic Operator Audit
    log("\n=== 2. Algebraic Operator Audit on Trained Saryu Dual-Stream (seed 0) ===")
    aud = audit_operators(trained_dual.transport, k_cb, v_cb, a_cb)
    log(f"  Orthogonality max ||M^T M - I||_F        = {aud['orth_err']:.2e}")
    log(f"  Identity op ||M(e) - I||_F               = {aud['e_id_err']:.4f}")
    log(f"  Fact tokens mean ||M(fact) - I||_F       = {aud['fact_id_err']:.4f}")
    log(f"  Involution ||M(s1)^2 - I||_F             = {aud['s1_sq_err']:.4f}")
    log(f"  Involution ||M(s2)^2 - I||_F             = {aud['s2_sq_err']:.4f}")
    log(f"  Braid ||M(s1)M(s2)M(s1)-M(s2)M(s1)M(s2)||= {aud['braid_err']:.4f}")
    log(f"  Non-commutativity ||M(s1)M(s2)-M(s2)M(s1)|| = {aud['noncomm']:.4f}")

    # 3. Unseen Bigram Composition Generalization
    log("\n=== 3. Unseen Composition Generalization (Train: ZERO (s1,s2) bigrams -> Eval: >=3 (s1,s2) bigrams; 2 seeds) ===")
    ajs, aps, afs = [], [], []
    for s in (0, 1):
        torch.manual_seed(s)
        gen_tr = torch.Generator().manual_seed(s * 100 + 88)
        gen_ev = torch.Generator().manual_seed(6666)
        model = ParallelPureHHMatrix(32, 48)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(800):
            z, yj, _, _ = sample_s3_bigram_split(64, 12, k_cb, v_cb, a_cb, gen_tr, forbid_12=True)
            loss = F.cross_entropy(model(z), yj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            z, yj, yp, yf = sample_s3_bigram_split(512, 12, k_cb, v_cb, a_cb, gen_ev, forbid_12=False)
            pred = model(z).argmax(dim=-1)
            ajs.append((pred == yj).float().mean().item() * 100.0)
            aps.append(((pred // 8) == yp).float().mean().item() * 100.0)
            afs.append(((pred % 8) == yf).float().mean().item() * 100.0)
    log(f"  Saryu Dual-Stream | unseen (s1,s2) joint={sum(ajs)/2:5.1f}% {[round(x,1) for x in ajs]} | S3={sum(aps)/2:5.1f}% | fact={sum(afs)/2:5.1f}%")

    # 4. Larger Non-Abelian Group S_4 (24 states) + 4 Static Facts (96-way joint, 1200 steps)
    log("\n=== 4. Larger Non-Abelian Group S_4 (24 states, 12 steps) + 4 Static Facts (96-way, 1200 steps, seed 0) ===")
    a4_cb = make_cb(4, 8, 303)
    v4_cb = make_cb(4, 12, 302)
    for name, fn in [
        ("Matrix2D-only", lambda: MatchedMatrix2D(32, 96)),
        ("Saryu Dual-Stream", lambda: ParallelPureHHMatrix(32, 96)),
    ]:
        torch.manual_seed(0)
        gen_tr = torch.Generator().manual_seed(404)
        gen_ev = torch.Generator().manual_seed(5050)
        model = fn()
        n_p = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for _ in range(1200):
            z, yj, _, _ = sample_s4_joint(64, 12, k_cb, v4_cb, a4_cb, gen_tr)
            loss = F.cross_entropy(model(z), yj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sec = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            z, yj, yp, yf = sample_s4_joint(512, 12, k_cb, v4_cb, a4_cb, gen_ev)
            pred = model(z).argmax(dim=-1)
            aj = (pred == yj).float().mean().item() * 100.0
            as4 = ((pred // 4) == yp).float().mean().item() * 100.0
            af = ((pred % 4) == yf).float().mean().item() * 100.0
        log(f"  {name:20s} | params={n_p:6d} | joint={aj:5.1f}% | S4={as4:5.1f}% (chance=4.2%, S4/A4=8.3%, S4/V4=25.0%) | fact={af:5.1f}% | {sec:.1f}s")

    out_path = Path(ROOT) / "evidence" / "results" / "dual_transport_ablations.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved ablation results to {out_path}")


if __name__ == "__main__":
    main()

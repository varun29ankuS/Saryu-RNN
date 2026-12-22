"""Falsification controls for the three Saryu v2 CPU prototypes (CLAIMS.md #50).

A. Rollout: is the 100% from SEARCH or from PureHH? Same latent BFS planner on a GRU world model.
   Also measures world-model accuracy on 24-step walks (trained on 6-step walks) -> length generalization.
B. Online adaptation: the old frozen baseline never saw the K feedback pairs. Fair controls: GRU and
   Transformer that see the identical context, plus the exact least-squares oracle (ceiling).
   Evaluated at K=6 (underdetermined), K=12 (train), K=24 (more context than trained).
C. Event gate: old sparsity penalty was a hard threshold (zero gradient). Now differentiable p.mean(),
   swept lambda, and checks whether the gate fires on the TRUE event frames.
"""
from __future__ import annotations

import itertools
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.householder_plus import HouseholderMatrixLayer, PureHouseholderTransportLayer
from evidence.saryu_v2_event_driven import make_irregular_batch


# ============================ A. Rollout: PureHH vs GRU world model ============================
def build_s4():
    perms = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(perms)}
    gens = [(1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)]
    cayley = torch.zeros(24, 3, dtype=torch.long)
    for i, p in enumerate(perms):
        for a, g in enumerate(gens):
            cayley[i, a] = idx[tuple(p[g[k]] for k in range(4))]
    dist = torch.full((24, 24), 99, dtype=torch.long)
    for src in range(24):
        dist[src, src] = 0
        q = [src]
        while q:
            u = q.pop(0)
            for a in range(3):
                v = cayley[u, a].item()
                if dist[src, v] > dist[src, u] + 1:
                    dist[src, v] = dist[src, u] + 1
                    q.append(v)
    return cayley, dist


class HHWM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(3, 32)
        self.wm = PureHouseholderTransportLayer(in_dim=32, mem_dim=32, n_heads=4, n_refl=2)
        self.dec = nn.Linear(32, 24)

    def init_state(self, B):
        return self.wm.init_state(B, torch.device("cpu"))

    def step(self, a, h):
        y, h2 = self.wm.step(self.emb(a), h)
        return self.dec(y), h2

    def rollout(self, acts):
        return self.dec(self.wm(self.emb(acts)))


class GRUWM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(3, 32)
        self.cell = nn.GRUCell(32, 48)
        self.dec = nn.Linear(48, 24)
        self.h0 = nn.Parameter(torch.zeros(1, 48))

    def init_state(self, B):
        return self.h0.expand(B, -1)

    def step(self, a, h):
        h = self.cell(self.emb(a), h)
        return self.dec(h), h

    def rollout(self, acts):
        h = self.init_state(acts.shape[0])
        outs = []
        for t in range(acts.shape[1]):
            lg, h = self.step(acts[:, t], h)
            outs.append(lg)
        return torch.stack(outs, 1)


def walks(cayley, B, T):
    acts = torch.randint(0, 3, (B, T))
    states = torch.zeros(B, T, dtype=torch.long)
    s = torch.zeros(B, dtype=torch.long)
    for t in range(T):
        s = cayley[s, acts[:, t]]
        states[:, t] = s
    return acts, states


def plan_success(wm, cayley, dist):
    pairs = [(i, j) for i in range(24) for j in range(24) if 3 <= dist[i, j] <= 5]
    with torch.no_grad():
        h_states = [None] * 24
        h_states[0] = wm.init_state(1)
        q = [0]
        while q:
            u = q.pop(0)
            for a in range(3):
                v = cayley[u, a].item()
                if h_states[v] is None:
                    _, h_states[v] = wm.step(torch.tensor([a]), h_states[u])
                    q.append(v)
        ok = 0
        for s0, g in pairs:
            frontier, plan, seen = [(h_states[s0], [])], None, {s0}
            for _ in range(5):
                nxt = []
                for h_cur, path in frontier:
                    for a in range(3):
                        lg, h_n = wm.step(torch.tensor([a]), h_cur)
                        ps = lg.argmax(-1).item()
                        if ps == g:
                            plan = path + [a]
                            break
                        if ps not in seen:
                            seen.add(ps)
                            nxt.append((h_n, path + [a]))
                    if plan is not None:
                        break
                if plan is not None:
                    break
                frontier = nxt
            if plan is not None:
                cur = s0
                for a in plan:
                    cur = cayley[cur, a].item()
                ok += int(cur == g)
    return 100.0 * ok / len(pairs)


def run_a(kind, seed, cayley, dist):
    torch.manual_seed(seed)
    wm = HHWM() if kind == "purehh" else GRUWM()
    opt = torch.optim.AdamW(wm.parameters(), lr=5e-3)
    for _ in range(800):
        acts, st = walks(cayley, 64, 6)
        loss = F.cross_entropy(wm.rollout(acts).reshape(-1, 24), st.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    wm.eval()
    with torch.no_grad():
        acts, st = walks(cayley, 512, 24)
        lg = wm.rollout(acts)
        acc6 = (lg[:, 5].argmax(-1) == st[:, 5]).float().mean().item() * 100
        acc24 = (lg[:, 23].argmax(-1) == st[:, 23]).float().mean().item() * 100
    n_p = sum(p.numel() for p in wm.parameters())
    return n_p, acc6, acc24, plan_success(wm, cayley, dist)


# ============================ B. Online adaptation: fair context controls ============================
D = 8


def ttt_batch(B, K):
    Q, R_qr = torch.linalg.qr(torch.randn(B, D, D))
    sign = torch.sign(torch.diagonal(R_qr, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    Q = Q * sign.unsqueeze(-2)
    u = F.normalize(torch.randn(B, K + 1, D), dim=-1)
    y = torch.einsum("bij,bkj->bki", Q, u)
    x = torch.cat([u, torch.cat([y[:, :K], torch.zeros(B, 1, D)], 1)], -1)
    return x, y[:, K]


class M2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(2 * D, 32)
        self.l1 = HouseholderMatrixLayer(mem_dim=32, n_heads=4)
        self.l2 = HouseholderMatrixLayer(mem_dim=32, n_heads=4)
        self.out = nn.Linear(32, D)

    def forward(self, x):
        return self.out(self.l2(self.l1(self.inp(x)))[:, -1])


class GRUc(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(2 * D, 32)
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.out = nn.Linear(64, D)

    def forward(self, x):
        return self.out(self.gru(self.inp(x))[0][:, -1])


class TFMc(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(2 * D, 48)
        layer = nn.TransformerEncoderLayer(48, 4, 96, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.out = nn.Linear(48, D)

    def forward(self, x):
        return self.out(self.enc(self.inp(x))[:, -1])


def oracle_cos(x, yq, K):
    U, Y, uq = x[:, :K, :D], x[:, :K, D:], x[:, K, :D]
    Rt = torch.linalg.pinv(U) @ Y
    pred = torch.einsum("bd,bde->be", uq, Rt)
    return F.cosine_similarity(pred, yq, dim=-1).mean().item()


def run_b(kind, seed):
    torch.manual_seed(seed)
    m = {"m2d": M2D, "gru": GRUc, "tfm": TFMc}[kind]()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(800):
        x, yq = ttt_batch(64, 12)
        loss = F.mse_loss(m(x), yq)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    res = {}
    with torch.no_grad():
        for K in (6, 12, 24):
            torch.manual_seed(1000 + K)
            x, yq = ttt_batch(512, K)
            res[K] = F.cosine_similarity(m(x), yq, dim=-1).mean().item()
    return sum(p.numel() for p in m.parameters()), res


# ============================ C. Event gate with a real (differentiable) sparsity penalty ============================
class EventGate(nn.Module):
    def __init__(self, d_in=16, d=32):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.gate = nn.Sequential(nn.Linear(2 * d_in, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.gate[-1].bias, -1.5)
        self.slow = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
        self.head = nn.Linear(d, 6)

    def forward(self, x, hard=None):
        dx = torch.zeros_like(x)
        dx[:, 1:] = x[:, 1:] - x[:, :-1]
        p = torch.sigmoid(self.gate(torch.cat([x, dx], -1))).squeeze(-1)
        keep = (p >= hard).float() if hard is not None else p
        y = self.slow(self.inp(x), keep=keep)
        return self.head(y[:, -1]), p


def run_c(lam, seed):
    torch.manual_seed(seed)
    m = EventGate()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(700):
        x, y, _ = make_irregular_batch(64, 32, event_prob=0.20)
        lg, p = m(x)
        loss = F.cross_entropy(lg, y) + lam * p.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        x, y, ev = make_irregular_batch(512, 128, event_prob=0.10)
        lg, p = m(x, hard=0.2)
        fire = p >= 0.2
        acc = (lg.argmax(-1) == y).float().mean().item() * 100
        run_frac = fire.float().mean().item() * 100
        ev_recall = fire[ev > 0].float().mean().item() * 100
        idle_skip = (~fire[ev == 0]).float().mean().item() * 100
    return acc, run_frac, ev_recall, idle_skip


def main():
    t0 = time.time()
    cayley, dist = build_s4()
    print("=== A. Is the rollout win from SEARCH or from PureHH? (S4, WM trained on 6-step walks) ===")
    print(f"{'World model':<14s} | {'Params':>6s} | {'acc@6':>6s} | {'acc@24 (4x)':>11s} | {'Plan d=3..5':>11s}")
    for kind in ("purehh", "gru"):
        r = [run_a(kind, s, cayley, dist) for s in (0, 1)]
        print(f"{kind:<14s} | {r[0][0]/1e3:4.1f}k | {sum(x[1] for x in r)/2:5.1f}% | "
              f"{sum(x[2] for x in r)/2:10.1f}% | {sum(x[3] for x in r)/2:10.1f}%")

    print("\n=== B. Online adaptation with FAIR context-seeing baselines (unseen 8D rotation per episode) ===")
    torch.manual_seed(1012)
    print(f"Least-squares oracle (ceiling): K=6 {oracle_cos(*ttt_batch(512, 6), 6):+.3f} | "
          f"K=12 {oracle_cos(*ttt_batch(512, 12), 12):+.3f} | K=24 {oracle_cos(*ttt_batch(512, 24), 24):+.3f}")
    print(f"{'Model (trained K=12)':<22s} | {'Params':>6s} | {'K=6':>7s} | {'K=12':>7s} | {'K=24':>7s}")
    for kind, label in (("m2d", "Matrix2D (fast weights)"), ("gru", "GRU"), ("tfm", "Transformer (2L)")):
        r = [run_b(kind, s) for s in (0, 1)]
        avg = {K: sum(x[1][K] for x in r) / 2 for K in (6, 12, 24)}
        print(f"{label:<22s} | {r[0][0]/1e3:4.1f}k | {avg[6]:+.3f} | {avg[12]:+.3f} | {avg[24]:+.3f}")

    print("\n=== C. Event gate with differentiable sparsity penalty (T=128, 90% idle frames) ===")
    print(f"{'lambda':<8s} | {'Acc@4x':>7s} | {'Steps run':>9s} | {'Event recall':>12s} | {'Idle skipped':>12s}")
    for lam in (0.0, 0.05, 0.2):
        r = [run_c(lam, s) for s in (0, 1)]
        print(f"{lam:<8.2f} | {sum(x[0] for x in r)/2:6.1f}% | {sum(x[1] for x in r)/2:8.1f}% | "
              f"{sum(x[2] for x in r)/2:11.1f}% | {sum(x[3] for x in r)/2:11.1f}%")
    print(f"\nDone in {time.time()-t0:.1f}s on CPU.")


if __name__ == "__main__":
    main()

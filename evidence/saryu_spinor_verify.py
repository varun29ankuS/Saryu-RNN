"""Evidence #55: Lie-Spin(3) Quaternion Spinor Layer & Hybrid PureHH || Lie-Spin(3) Verification (CPU).

Self-contained verification script covering:
  1. Exact O(log T) associative parallel prefix scan (`quat_scan_parallel`) parity vs sequential
     and O(1) recurrent `step()` parity + CPU wall-clock speedup at T=64 and T=512.
  2. Continuous 3D SO(3) orientation integration (trained T=8 -> eval 1x/4x/8x, geodesic deg, 2 seeds):
     GRU vs PureHH vs Linear Spin(3) vs Lie-exp Spin(3) + Even R(q) readout.
  3. Non-Abelian Finite Groups Q_8 (8 states), S_4 (24 states, reflections), and A_5 (60 states,
     non-solvable simple icosahedral group, double cover 2I subset Spin(3); raw q vs even R(q) readout).
  4. Simultaneous Coupled SO(3) x S_4 (ONE single model -> BOTH tasks at 4x/8x, 2 seeds):
     GRU vs PureHH vs Lie-Spin(3) Even vs Hybrid (PureHH || Lie-Spin(3)).
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer


# ======================== 1. Exact Spin(3) Quaternion Primitives ========================
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton quaternion product a (x) b for [..., 4] (w, x, y, z). 16 muls, norm-preserving."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_scan_parallel(r_all: torch.Tensor, q0: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele O(log T) parallel prefix product: q_t = r_t (x) ... (x) r_1 (x) q0."""
    B, T, H, _ = r_all.shape
    cur = r_all
    offset = 1
    while offset < T:
        left = cur[:, offset:]
        right = cur[:, :-offset]
        cur = torch.cat([cur[:, :offset], quat_mul(left, right)], dim=1)
        offset <<= 1
    return quat_mul(cur, q0.unsqueeze(1).expand(B, T, H, 4))


def lie_exp_rotor(v: torch.Tensor) -> torch.Tensor:
    """Exact Lie exponential map so(3) -> Spin(3): v [..., 3] -> (cos||v||, v_hat * sin||v||)."""
    theta = v.norm(dim=-1, keepdim=True)
    sinc = torch.where(theta > 1e-4, torch.sin(theta) / theta.clamp_min(1e-4), 1.0 - theta.pow(2) / 6.0)
    return torch.cat([torch.cos(theta), v * sinc], dim=-1)


def quat_to_even_rot9(q: torch.Tensor) -> torch.Tensor:
    """Exact quadratic even map Spin(3) -> SO(3), strictly invariant to q -> -q double cover."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
    ], dim=-1)


class LinearSpin3Layer(nn.Module):
    """Baseline normalized-linear Spin(3) layer (no Lie exp, raw q readout)."""

    def __init__(self, in_dim: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.mem_dim = 4 * n_heads
        self.r_proj = nn.Linear(in_dim, self.mem_dim)
        nn.init.normal_(self.r_proj.weight, std=0.05)
        with torch.no_grad():
            bias = torch.zeros(n_heads, 4)
            bias[:, 0] = 1.0
            self.r_proj.bias.copy_(bias.reshape(-1))
        q0 = torch.zeros(n_heads, 4)
        q0[:, 0] = 1.0
        self.q0 = nn.Parameter(q0)
        self.out_proj = nn.Linear(self.mem_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        r_all = F.normalize(self.r_proj(x_seq).view(B, T, self.n_heads, 4), dim=-1, eps=1e-6)
        q0 = F.normalize(self.q0, dim=-1, eps=1e-6).unsqueeze(0).expand(B, -1, -1)
        q_seq = quat_scan_parallel(r_all, q0)
        return self.out_proj(q_seq.reshape(B, T, self.mem_dim))


class LieSpin3Layer(nn.Module):
    """Exact Lie-exp Spin(3) layer with O(log T) parallel train scan & O(1) recurrent step."""

    def __init__(self, in_dim: int, n_heads: int = 4, even_readout: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.even_readout = even_readout
        self.v_proj = nn.Linear(in_dim, 3 * n_heads)
        nn.init.normal_(self.v_proj.weight, std=0.05)
        nn.init.zeros_(self.v_proj.bias)
        q0 = torch.zeros(n_heads, 4)
        q0[:, 0] = 1.0
        self.q0 = nn.Parameter(q0)
        out_in = (9 if even_readout else 4) * n_heads
        self.out_proj = nn.Linear(out_in, in_dim)

    def init_state(self, batch_size: int) -> torch.Tensor:
        return F.normalize(self.q0, dim=-1, eps=1e-6).unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        v = self.v_proj(x_seq).view(B, T, self.n_heads, 3)
        r_all = lie_exp_rotor(v)
        q0 = self.init_state(B)
        q_seq = quat_scan_parallel(r_all, q0)
        feat = quat_to_even_rot9(q_seq) if self.even_readout else q_seq
        return self.out_proj(feat.reshape(B, T, -1))

    def step(self, x_t: torch.Tensor, q_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        v = self.v_proj(x_t).view(B, self.n_heads, 3)
        r_t = lie_exp_rotor(v)
        q_next = quat_mul(r_t, q_prev)
        feat = quat_to_even_rot9(q_next) if self.even_readout else q_next
        return self.out_proj(feat.reshape(B, -1)), q_next


class HybridPureHHLieSpin3(nn.Module):
    """Unified O(d) || Spin(3) Transport: PureHH (reflections, det=+-1) || Lie-Spin(3) (rotors, SU(2))."""

    def __init__(self, in_dim: int = 32, d_hh: int = 16, n_spin_heads: int = 2):
        super().__init__()
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_hh, n_heads=2, n_refl=2)
        self.sp = LieSpin3Layer(in_dim=in_dim, n_heads=n_spin_heads, even_readout=True)
        self.proj = nn.Linear(d_hh + in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.hh(x_seq), self.sp(x_seq)], dim=-1))


# ======================== 2. Tasks: SO(3), Q_8, S_4, A_5 ========================
def axis_angle_to_rotmat(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    k = w / theta
    kx, ky, kz = k.unbind(-1)
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], -1),
        torch.stack([kz, z, -kx], -1),
        torch.stack([-ky, kx, z], -1),
    ], dim=-2)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    th = theta.unsqueeze(-1)
    return I + torch.sin(th) * K + (1.0 - torch.cos(th)) * (K @ K)


def so3_batch(B: int, T: int):
    w = torch.randn(B, T, 3) * 0.6
    R_step = axis_angle_to_rotmat(w)
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    Rs = []
    for t in range(T):
        R = torch.bmm(R_step[:, t], R)
        Rs.append(R)
    return w, torch.stack(Rs, dim=1)


def geodesic_deg(R_pred_flat: torch.Tensor, R_true: torch.Tensor) -> float:
    M = R_pred_flat.view(-1, 3, 3)
    U, _, Vt = torch.linalg.svd(M)
    R_p = U @ Vt
    det = torch.linalg.det(R_p)
    U_fix = U.clone()
    U_fix[det < 0, :, -1] *= -1
    R_p = U_fix @ Vt
    rel = torch.bmm(R_p.transpose(-1, -2), R_true.reshape(-1, 3, 3))
    tr = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return (torch.acos(cos_a) * (180.0 / math.pi)).mean().item()


def build_q8():
    cay = torch.tensor([
        [2, 4], [3, 5], [1, 7], [0, 6],
        [6, 1], [7, 0], [5, 2], [4, 3],
    ], dtype=torch.long)
    return cay, 8, 2


def build_s4():
    perms = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(perms)}
    gens = [(1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)]
    cay = torch.zeros(24, 3, dtype=torch.long)
    for i, p in enumerate(perms):
        for a, g in enumerate(gens):
            cay[i, a] = idx[tuple(p[g[k]] for k in range(4))]
    return cay, 24, 3


def build_a5():
    def is_even(p):
        return sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j]) % 2 == 0
    perms = [p for p in itertools.permutations(range(5)) if is_even(p)]
    idx = {p: i for i, p in enumerate(perms)}
    gens = [(1, 2, 0, 3, 4), (1, 2, 3, 4, 0)]
    cay = torch.zeros(60, 2, dtype=torch.long)
    for i, p in enumerate(perms):
        for a, g in enumerate(gens):
            cay[i, a] = idx[tuple(p[g[k]] for k in range(5))]
    return cay, 60, 2


# ======================== 3. Benchmarks ========================
def check_scan_and_step_parity():
    torch.manual_seed(0)
    for T in (64, 512):
        B, H = 32, 8
        r = F.normalize(torch.randn(B, T, H, 4), dim=-1)
        q0 = F.normalize(torch.randn(B, H, 4), dim=-1)
        t0 = time.perf_counter()
        q = q0
        outs = []
        for t in range(T):
            q = quat_mul(r[:, t], q)
            outs.append(q)
        y_seq = torch.stack(outs, dim=1)
        ms_seq = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        y_par = quat_scan_parallel(r, q0)
        ms_par = (time.perf_counter() - t0) * 1000.0
        err = (y_seq - y_par).abs().max().item()
        print(f"  T={T:3d} | seq={ms_seq:6.2f} ms | par O(log T)={ms_par:6.2f} ms | speedup={ms_seq/ms_par:4.2f}x | max_err={err:.2e}", flush=True)

    # Exact forward() == step() parity + O(1) single-step latency
    layer = LieSpin3Layer(in_dim=32, n_heads=4, even_readout=True).eval()
    x = torch.randn(1, 64, 32)
    with torch.no_grad():
        y_par = layer(x)
        q = layer.init_state(1)
        ys = []
        t0 = time.perf_counter()
        for t in range(64):
            yt, q = layer.step(x[:, t], q)
            ys.append(yt)
        step_ms = (time.perf_counter() - t0) * 1000.0 / 64.0
        y_step = torch.stack(ys, dim=1)
        err_step = (y_par - y_step).abs().max().item()
    print(f"  LieSpin3 forward()==step() parity (T=64): max_err={err_step:.2e} | step_lat={step_ms:.3f} ms ({1000.0/step_ms:.0f} Hz)", flush=True)


def run_so3(kind: str, seed: int, steps: int = 700):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(3, d)
    if kind == "gru":
        core = nn.GRU(d, d, batch_first=True)
        dec = nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 9))
    elif kind == "purehh":
        core = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
        dec = nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 9))
    elif kind == "lin_spin3":
        core = LinearSpin3Layer(in_dim=d, n_heads=8)
        dec = nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 9))
    else:
        core = LieSpin3Layer(in_dim=d, n_heads=4, even_readout=True)
        dec = nn.Linear(d, 9)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind == "lie_spin3" else 4e-3)
    for _ in range(steps):
        w, Rs = so3_batch(64, 8)
        y = core(inp(w))[0] if kind == "gru" else core(inp(w))
        loss = F.mse_loss(dec(y), Rs.reshape(64, 8, 9))
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for T_ev in (8, 32, 64):
            torch.manual_seed(1000 + T_ev)
            w, Rs = so3_batch(256, T_ev)
            y = core(inp(w))[0] if kind == "gru" else core(inp(w))
            res[T_ev] = geodesic_deg(dec(y[:, -1]), Rs[:, -1])
    return sum(p.numel() for p in params), res


def run_group(grp: str, kind: str, seed: int, steps: int):
    torch.manual_seed(seed)
    cay, n_st, n_act = build_q8() if grp == "Q8" else (build_s4() if grp == "S4" else build_a5())
    d = 32
    emb = nn.Embedding(n_act, d)
    if kind == "gru":
        core = nn.GRU(d, d, batch_first=True)
    elif kind == "purehh":
        core = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
    elif kind == "lie_spin3_raw":
        core = LieSpin3Layer(in_dim=d, n_heads=4, even_readout=False)
    else:
        core = LieSpin3Layer(in_dim=d, n_heads=4, even_readout=True)
    dec = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n_st))
    params = list(emb.parameters()) + list(core.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3)
    T_tr = 8 if grp == "A5" else 6
    for _ in range(steps):
        acts = torch.randint(0, n_act, (64, T_tr))
        s = torch.zeros(64, dtype=torch.long)
        st = torch.zeros(64, T_tr, dtype=torch.long)
        for t in range(T_tr):
            s = cay[s, acts[:, t]]
            st[:, t] = s
        y = core(emb(acts))[0] if kind == "gru" else core(emb(acts))
        loss = F.cross_entropy(dec(y).reshape(-1, n_st), st.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for mult in (1, 4, 8):
            T_ev = T_tr * mult
            torch.manual_seed(3000 + T_ev)
            acts = torch.randint(0, n_act, (512, T_ev))
            s = torch.zeros(512, dtype=torch.long)
            for t in range(T_ev):
                s = cay[s, acts[:, t]]
            y = core(emb(acts))[0] if kind == "gru" else core(emb(acts))
            res[mult] = (dec(y[:, -1]).argmax(-1) == s).float().mean().item() * 100.0
    return sum(p.numel() for p in params), res


def run_coupled(kind: str, seed: int, steps: int = 800):
    torch.manual_seed(seed)
    cay, n_st, n_act = build_s4()
    d = 32
    inp = nn.Linear(3 + n_act, d)
    if kind == "gru":
        core = nn.GRU(d, d, batch_first=True)
    elif kind == "purehh":
        core = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
    elif kind == "lie_spin3":
        core = LieSpin3Layer(in_dim=d, n_heads=4, even_readout=True)
    else:
        core = HybridPureHHLieSpin3(in_dim=d, d_hh=16, n_spin_heads=2)
    dec_r = nn.Linear(d, 9)
    dec_s = nn.Linear(d, n_st)
    params = list(inp.parameters()) + list(core.parameters()) + list(dec_r.parameters()) + list(dec_s.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3)
    for _ in range(steps):
        B, T = 64, 8
        w, Rs = so3_batch(B, T)
        acts = torch.randint(0, n_act, (B, T))
        s = torch.zeros(B, dtype=torch.long)
        st = torch.zeros(B, T, dtype=torch.long)
        for t in range(T):
            s = cay[s, acts[:, t]]
            st[:, t] = s
        x = inp(torch.cat([w, F.one_hot(acts, n_act).float()], dim=-1))
        y = core(x)[0] if kind == "gru" else core(x)
        loss = F.mse_loss(dec_r(y), Rs.reshape(B, T, 9)) + 0.5 * F.cross_entropy(dec_s(y).reshape(-1, n_st), st.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    with torch.no_grad():
        for T_ev in (8, 32, 64):
            torch.manual_seed(4000 + T_ev)
            w, Rs = so3_batch(256, T_ev)
            acts = torch.randint(0, n_act, (256, T_ev))
            s = torch.zeros(256, dtype=torch.long)
            for t in range(T_ev):
                s = cay[s, acts[:, t]]
            x = inp(torch.cat([w, F.one_hot(acts, n_act).float()], dim=-1))
            y = core(x)[0] if kind == "gru" else core(x)
            res[T_ev] = (geodesic_deg(dec_r(y[:, -1]), Rs[:, -1]), (dec_s(y[:, -1]).argmax(-1) == s).float().mean().item() * 100.0)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    print("=== 1. Exact O(log T) Parallel Scan & O(1) Step Parity (CPU) ===", flush=True)
    check_scan_and_step_parity()

    print("\n=== 2. Continuous 3D SO(3) Orientation Integration (Geodesic deg, lower=better, 2 seeds) ===", flush=True)
    print(f"{'Model (trained T=8)':<26s} | {'Params':>6s} | {'1x (T=8)':>9s} | {'4x (T=32)':>10s} | {'8x (T=64)':>10s}", flush=True)
    print("-" * 72, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("purehh", "PureHH (O(d))"),
        ("lin_spin3", "Linear Spin(3) raw q"),
        ("lie_spin3", "Lie-Spin(3) Even R(q)"),
    ):
        rs = [run_so3(k, s) for s in (0, 1)]
        print(f"{lbl:<26s} | {rs[0][0]/1e3:4.1f}k | {sum(r[1][8] for r in rs)/2:7.2f}° | {sum(r[1][32] for r in rs)/2:8.2f}° | {sum(r[1][64] for r in rs)/2:8.2f}°", flush=True)

    for grp, stp, ch in (("Q8", 700, 12.5), ("S4", 700, 4.2), ("A5", 1200, 1.7)):
        print(f"\n=== 3. Non-Abelian Group {grp} (Accuracy %, chance={ch:.1f}%, 2 seeds) ===", flush=True)
        print(f"{'Model':<26s} | {'Params':>6s} | {'1x':>7s} | {'4x':>7s} | {'8x':>7s}", flush=True)
        print("-" * 64, flush=True)
        arms = [("gru", "GRU"), ("purehh", "PureHH (O(d))"), ("lie_spin3_raw", "Lie-Spin(3) raw q"), ("lie_spin3_even", "Lie-Spin(3) Even R(q)")]
        for k, lbl in arms:
            rs = [run_group(grp, k, s, steps=stp) for s in (0, 1)]
            print(f"{lbl:<26s} | {rs[0][0]/1e3:4.1f}k | {sum(r[1][1] for r in rs)/2:6.1f}% | {sum(r[1][4] for r in rs)/2:6.1f}% | {sum(r[1][8] for r in rs)/2:6.1f}%", flush=True)

    print("\n=== 4. ONE Model on Simultaneous Coupled SO(3) x S_4 (2 seeds) ===", flush=True)
    print(f"{'Model (1 model -> BOTH)':<28s} | {'Params':>6s} | {'4x SO(3) / S4':>16s} | {'8x SO(3) / S4':>16s}", flush=True)
    print("-" * 76, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("purehh", "PureHH (O(d))"),
        ("lie_spin3", "Lie-Spin(3) Even R(q)"),
        ("hybrid", "Hybrid PureHH || Lie-Spin(3)"),
    ):
        rc = [run_coupled(k, s) for s in (0, 1)]
        d32, a32 = sum(r[1][32][0] for r in rc) / 2, sum(r[1][32][1] for r in rc) / 2
        d64, a64 = sum(r[1][64][0] for r in rc) / 2, sum(r[1][64][1] for r in rc) / 2
        print(f"{lbl:<28s} | {rc[0][0]/1e3:4.1f}k | {d32:6.2f}° / {a32:5.1f}% | {d64:6.2f}° / {a64:5.1f}%", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

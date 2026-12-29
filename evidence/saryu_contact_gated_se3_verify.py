"""Local CPU Benchmark #60 (Gap 3): Hybrid Non-Smooth Contact/Slip/Jam Physics.

Models a 3D rigid body / robot end-effector moving under commanded twists (w_cmd, v_cmd)
through a HIDDEN 6-state non-abelian contact regime (S_3 contact state machine driven by
discrete tactile/wrench transition events — mode label is NEVER given as input!):
  - Mode 0, 1 (FREE):       full motion  (w_eff = 1.0 * w_cmd, v_eff = 1.0 * v_cmd)
  - Mode 2, 3 (SLIP):       slipping     (w_eff = 0.5 * w_cmd, v_eff = 0.25 * v_cmd)
  - Mode 4, 5 (JAM/STUCK):  hard contact (w_eff = 0.0,         v_eff = 0.0 — pose frozen!)

Compares (3 seeds, trained T=12 -> eval 1x T=12, 4x T=48, 8x T=96):
  1. GRU
  2. 2L Causal Transformer
  3. Dual-Quat SE(3) alone (smooth kinematics only — cannot track hidden contact mode!)
  4. Uncoupled PureHH || Dual-Quat SE(3) (parallel concat, NO mode-to-motion gating!)
  5. ContactGatedSE3Layer (PureHH tracks hidden contact mode -> gates/modulates Dual-Quat SE(3)
     Lie-algebra twists BEFORE exact O(log T) parallel scan! Both streams stay parallel-scannable!)
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from robotics.saryu_jepa.spinor_se3 import (
    DualQuatSE3Layer,
    SaryuHybridO3SE3Layer,
    dual_quat_scan_parallel,
    lie_exp_rotor,
    quat_mul,
)
from evidence.saryu_spinor_verify import axis_angle_to_rotmat, geodesic_deg
from evidence.saryu_spinor_se3_verify import CausalTransformerCore


# ======================== 1. S_3 Contact State Machine ========================
def build_s3():
    perms = list(itertools.permutations(range(3)))
    idx = {p: i for i, p in enumerate(perms)}
    # 3 tactile/wrench transition events: 0=no-op (identity), 1=swap(0,1), 2=swap(1,2)
    gens = [(0, 1, 2), (1, 0, 2), (0, 2, 1)]
    cay = torch.zeros(6, 3, dtype=torch.long)
    for i, p in enumerate(perms):
        for a, g in enumerate(gens):
            cay[i, a] = idx[tuple(p[g[k]] for k in range(3))]
    return cay  # [6, 3]


# Per-mode non-smooth compliance gains: (alpha_w, alpha_v)
# Modes 0,1 = FREE (1.0, 1.0); Modes 2,3 = SLIP (0.5, 0.25); Modes 4,5 = JAM (0.0, 0.0)
MODE_ALPHA_W = torch.tensor([1.0, 1.0, 0.5, 0.5, 0.0, 0.0])
MODE_ALPHA_V = torch.tensor([1.0, 1.0, 0.25, 0.25, 0.0, 0.0])


def make_contact_se3_batch(B: int, T: int, cay: torch.Tensor):
    """Generate hybrid non-smooth contact episodes:
      - Random commanded twists (w_cmd, v_cmd)
      - Sparse tactile transition events e_t in {0 (none, 70%), 1 (event A, 15%), 2 (event B, 15%)}
      - Hidden contact state s_t = cay[s_{t-1}, e_t] in {0..5}
      - Non-smooth effective physics: w_eff = alpha_w[s_t] * w_cmd, v_eff = alpha_v[s_t] * v_cmd
      - Exact SE(3) integration of (w_eff, v_eff)!
    """
    w_cmd = torch.randn(B, T, 3) * 0.5
    v_cmd = torch.randn(B, T, 3) * 0.4
    # Sparse events so modes persist for several steps (realistic stick/slip/jam segments!)
    u = torch.rand(B, T)
    ev = torch.zeros(B, T, dtype=torch.long)
    ev[u > 0.70] = 1
    ev[u > 0.85] = 2

    s = torch.zeros(B, dtype=torch.long)  # start in FREE (mode 0)
    st = torch.zeros(B, T, dtype=torch.long)
    for t in range(T):
        s = cay[s, ev[:, t]]
        st[:, t] = s

    aw = MODE_ALPHA_W[st].unsqueeze(-1)  # [B, T, 1]
    av = MODE_ALPHA_V[st].unsqueeze(-1)  # [B, T, 1]
    w_eff = w_cmd * aw
    v_eff = v_cmd * av

    R_step = axis_angle_to_rotmat(w_eff)
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    p = torch.zeros(B, 3)
    Rs, ps = [], []
    for t in range(T):
        R = torch.bmm(R, R_step[:, t])
        p = p + torch.bmm(R, v_eff[:, t].unsqueeze(-1)).squeeze(-1)
        Rs.append(R)
        ps.append(p)

    # Model observes ONLY commanded twists (w_cmd, v_cmd) + tactile event one-hot (3D) = 9D
    # Hidden contact mode st is NEVER given as input!
    x_raw = torch.cat([w_cmd, v_cmd, F.one_hot(ev, 3).float()], dim=-1)
    return x_raw, torch.stack(Rs, dim=1), torch.stack(ps, dim=1), st


# ======================== 2. ContactGatedSE3Layer (Gap 3 Primitive) ========================
class ContactGatedSE3Layer(nn.Module):
    """Hybrid Non-Smooth Contact Layer: PureHH (hidden contact mode) -> Compliance Gate -> Dual-Quat SE(3).

    1. `PureHH` tracks the hidden non-commutative discrete contact state machine (FREE / SLIP / JAM).
    2. A compact MLP maps the `PureHH` state `h_t` -> per-head compliance/slip gates `(gw_t, gv_t) in [0, 1]`
       that modulate the Lie-algebra twists `(w_t, v_t)` BEFORE exact `O(log T)` parallel Dual-Quat SE(3) scan!
    3. Both streams remain 100% parallel-scannable in training and O(1) at inference!
    """

    def __init__(self, in_dim: int = 32, d_hh: int = 16, n_se3_heads: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.d_hh = d_hh
        self.n_se3_heads = n_se3_heads
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_hh, n_heads=2, n_refl=2)
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_se3_heads)
        # Mode state h_t -> compliance gates (gw, gv) in (0, 1) per SE(3) head!
        self.gate_net = nn.Sequential(
            nn.Linear(d_hh, 24),
            nn.SiLU(),
            nn.Linear(24, 2 * n_se3_heads),
        )
        self.proj = nn.Linear(d_hh + in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        H = self.n_se3_heads
        # 1. Track hidden discrete contact mode via PureHH
        h_mode = self.hh(x_seq)  # [B, T, d_hh]
        gates = torch.sigmoid(self.gate_net(h_mode)).view(B, T, H, 2)
        gw = gates[..., 0:1]  # [B, T, H, 1]
        gv = gates[..., 1:2]  # [B, T, H, 1]

        # 2. Modulate SE(3) Lie-algebra twists by contact compliance gate BEFORE exact O(log T) scan!
        w = self.se3.w_proj(x_seq).view(B, T, H, 3) * gw
        v = self.se3.v_proj(x_seq).view(B, T, H, 3) * gv
        rr = lie_exp_rotor(w)
        v_pure = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
        rd = 0.5 * quat_mul(rr, v_pure)

        qr0, qd0 = self.se3.init_state(B, x_seq.device, x_seq.dtype)
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0, qd0)
        se3_feat = self.se3._readout(qr_seq, qd_seq)
        return self.proj(torch.cat([h_mode, se3_feat], dim=-1))


# ======================== 3. Benchmark Runner ========================
def run_contact(kind: str, cay: torch.Tensor, seed: int, steps: int = 900):
    torch.manual_seed(seed)
    d = 32
    inp = nn.Linear(9, d)
    if kind == "gru":
        core = nn.GRU(d, d, batch_first=True)
    elif kind == "tf2":
        core = CausalTransformerCore(d=d, n_heads=4, n_layers=2)
    elif kind == "se3_only":
        core = DualQuatSE3Layer(in_dim=d, n_heads=4)
    elif kind == "uncoupled":
        core = SaryuHybridO3SE3Layer(in_dim=d, d_hh=16, n_se3_heads=2)
    else:
        core = ContactGatedSE3Layer(in_dim=d, d_hh=16, n_se3_heads=2)

    dec_r = nn.Linear(d, 9)
    dec_p = nn.Linear(d, 3)
    dec_m = nn.Linear(d, 6)  # hidden contact mode readout
    params = (
        list(inp.parameters()) + list(core.parameters())
        + list(dec_r.parameters()) + list(dec_p.parameters()) + list(dec_m.parameters())
    )
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)

    for _ in range(steps):
        x_raw, Rs, ps, st = make_contact_se3_batch(64, 12, cay)
        y = core(inp(x_raw))[0] if kind == "gru" else core(inp(x_raw))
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
            y = core(inp(x_raw))[0] if kind == "gru" else core(inp(x_raw))
            p_rms = ps[:, -1].pow(2).mean().sqrt().item()
            deg = geodesic_deg(dec_r(y[:, -1]), Rs[:, -1])
            relp = (dec_p(y[:, -1]) - ps[:, -1]).pow(2).mean().sqrt().item() / p_rms
            acc_m = (dec_m(y[:, -1]).argmax(-1) == st[:, -1]).float().mean().item() * 100.0
            res[T_ev] = (deg, relp, acc_m)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    cay = build_s3()
    seeds = (0, 1, 2)
    print("=== #60 (Gap 3): Hybrid Non-Smooth Contact/Slip/Jam SE(3) Physics (3 seeds, T=12 -> 4x/8x) ===", flush=True)
    print(f"{'Model (trained T=12)':<28s} | {'Params':>6s} | {'1x (deg/relP | Mode)':>21s} | {'4x (deg/relP | Mode)':>21s} | {'8x (deg/relP | Mode)':>21s}", flush=True)
    print("-" * 108, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("tf2", "2L Causal Transformer"),
        ("se3_only", "Dual-Quat SE(3) alone"),
        ("uncoupled", "Uncoupled PureHH || SE(3)"),
        ("contact_se3", "ContactGatedSE3 (HH->SE3)"),
    ):
        rs = [run_contact(k, cay, s) for s in seeds]
        cols = []
        for T in (12, 48, 96):
            dm = sum(r[1][T][0] for r in rs) / 3
            pm = sum(r[1][T][1] for r in rs) / 3
            am = sum(r[1][T][2] for r in rs) / 3
            cols.append(f"{dm:5.1f}°/{pm:4.2f} | {am:5.1f}%")
        print(f"{lbl:<28s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>21s} | {cols[1]:>21s} | {cols[2]:>21s}", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

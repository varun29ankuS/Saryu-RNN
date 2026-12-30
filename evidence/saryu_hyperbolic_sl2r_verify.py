"""Falsifiable CPU Test (#65): Exact O(log T) Hyperbolic Spinor Layer SL(2, R) ~= Spin(2, 1)
for Hierarchical Language / Parse-Tree State Tracking (K < 0 negative curvature)!

Mathematical duality with #55-#63:
  - K > 0 (Spherical):  Spin(3) ~= SU(2)  -> 3D rotations SO(3)
  - K = 0 (Euclidean):  PureHH O(d)       -> finite discrete reflections (S_4, A_5)
  - K < 0 (Hyperbolic): Spin(2, 1) ~= SL(2, R) -> hyperbolic isometries SO+(2, 1) on H^2!
    Exact 2x2 real matrix multiplication (det == 1) is strictly associative -> EXACT O(log T)
    parallel prefix scan (`sl2r_scan_parallel`) & O(1) recurrent step() with ZERO exp_0/log_0
    tangent-space approximation! And PSL(2, Z) natively embeds infinite binary/ternary trees!

Falsifiable Language-Hierarchy Benchmark (3 seeds, trained T=8 -> eval 1x T=8, 4x T=32, 8x T=64):
  Task: Navigating a deep binary syntax/concept tree (actions: 0=PUSH_LEFT, 1=PUSH_RIGHT, 2=POP_PARENT;
  valid non-negative stack/tree paths). At every step, predict:
    (a) Exact current tree depth `d_t` (0..16), AND
    (b) Whether the current node is in the LEFT or RIGHT subtree of the root (long-range root-branch
        memory across deep nested push/pop excursions — core Dyck/parse-tree entailment!).
  Compares strictly compact (~3k-10k) models:
    1. GRU
    2. 2L Causal Transformer
    3. PureHH (O(d), K=0)
    4. Lie-Spin(3) (SU(2), K>0 — positive curvature falsifier!)
    5. Hyperbolic SL(2, R) Spinor (Spin(2, 1), K<0 — exact O(log T) parallel scan!)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from robotics.saryu_jepa.spinor_se3 import LieSpin3Layer
from evidence.saryu_spinor_se3_verify import CausalTransformerCore


# ======================== 1. Exact O(log T) SL(2, R) Hyperbolic Spinor Layer ========================
def sl2r_exp(v: torch.Tensor) -> torch.Tensor:
    """Exact closed-form Lie exponential map sl(2, R) -> SL(2, R) (det == 1 EXACTLY!).
    v: [..., 3] = (a, b, c) parameterizing traceless 2x2 matrix:
        X = [[ a,  b + c],
             [ b - c, -a]]
    Note det(X) = -a^2 - b^2 + c^2 = -Delta, where Delta = a^2 + b^2 - c^2:
      - Delta > 0 (hyperbolic boost): exp(X) = cosh(s) I + (sinh(s)/s) X,  s = sqrt(Delta)
      - Delta < 0 (elliptic rot):     exp(X) = cos(s) I  + (sin(s)/s) X,   s = sqrt(-Delta)
      - Delta = 0 (parabolic):        exp(X) = I + X
    Clamp ||v|| slightly so hyperbolic cosh stays fp32-safe over T=64 steps.
    """
    # Softly bound generator norm per step to prevent fp32 overflow over 64 steps (exp(64*0.5) ~ e^32)
    v = 0.65 * torch.tanh(v)
    a, b, c = v.unbind(-1)
    X = torch.stack([
        torch.stack([a, b + c], dim=-1),
        torch.stack([b - c, -a], dim=-1),
    ], dim=-2)  # [..., 2, 2]
    delta = a * a + b * b - c * c  # [...]
    s_pos = torch.sqrt(delta.clamp_min(1e-8))
    s_neg = torch.sqrt((-delta).clamp_min(1e-8))
    c0_pos = torch.cosh(s_pos)
    c1_pos = torch.where(s_pos > 1e-3, torch.sinh(s_pos) / s_pos, 1.0 + delta / 6.0)
    c0_neg = torch.cos(s_neg)
    c1_neg = torch.where(s_neg > 1e-3, torch.sin(s_neg) / s_neg, 1.0 + delta / 6.0)

    c0 = torch.where(delta >= 0, c0_pos, c0_neg).unsqueeze(-1).unsqueeze(-1)
    c1 = torch.where(delta >= 0, c1_pos, c1_neg).unsqueeze(-1).unsqueeze(-1)
    I = torch.eye(2, device=v.device, dtype=v.dtype).expand_as(X)
    return c0 * I + c1 * X


def sl2r_scan_parallel(M_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32-safe O(log T) Hillis-Steele parallel prefix product in SL(2, R): S_t = M_t @ ... @ M_1.
    Stores `(S_hat, log_s)` where `||S_hat||_F == 1` ALWAYS and `S_t = exp(log_s) * S_hat`!
    Eliminates `exp(2*T)` fp32 overflow completely while remaining strictly associative!
    """
    B, T, H, _, _ = M_all.shape
    fn = M_all.flatten(-2).norm(dim=-1).clamp_min(1e-8)  # [B, T, H]
    cur = M_all / fn.unsqueeze(-1).unsqueeze(-1)
    lsc = torch.log(fn)  # [B, T, H]
    offset = 1
    while offset < T:
        prod = torch.matmul(cur[:, offset:], cur[:, :-offset])
        pn = prod.flatten(-2).norm(dim=-1).clamp_min(1e-8)
        prod_hat = prod / pn.unsqueeze(-1).unsqueeze(-1)
        lsc_new = lsc[:, offset:] + lsc[:, :-offset] + torch.log(pn)
        cur = torch.cat([cur[:, :offset], prod_hat], dim=1)
        lsc = torch.cat([lsc[:, :offset], lsc_new], dim=1)
        offset <<= 1
    return cur, lsc


class HyperbolicSL2RLayer(nn.Module):
    """Multi-head Hyperbolic Spinor Layer SL(2, R) ~= Spin(2, 1) with fp32-safe exact O(log T) parallel scan.
    Maps `(S_hat, log_s)` to exact Poincare disk coordinates `||w|| < 1` AND exact hyperbolic
    radius `r = arcosh(0.5 * exp(2 * log_s))` (never overflows even at T=1000!).
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.v_proj = nn.Linear(in_dim, 3 * n_heads)
        nn.init.normal_(self.v_proj.weight, std=0.1)
        nn.init.zeros_(self.v_proj.bias)
        self.out_proj = nn.Linear(4 * n_heads, in_dim)

    @staticmethod
    def _sl2r_to_poincare_feat(S_hat: torch.Tensor, log_s: torch.Tensor) -> torch.Tensor:
        """Exact fp32-safe gauge-invariant map `(S_hat, log_s)` -> Poincare disk (u, v) + exact radius r!
        Since S = exp(log_s) * S_hat with ||S_hat||_F == 1 and det(S) == 1:
          f2 = ||S||_F^2 = exp(2 * log_s) >= 2
          denom = f2 + 2 = exp(2 * log_s) * (1 + 2 * exp(-2 * log_s))
          u = 2 * (a_h*b_h + c_h*d_h) / (1 + 2 * exp(-2 * log_s))   (NEVER overflows!)
          v = (a_h^2 + c_h^2 - b_h^2 - d_h^2) / (1 + 2 * exp(-2 * log_s))
          r = arcosh(0.5 * exp(2 * log_s)) = 2 * log_s + log(0.5 * (1 + sqrt(1 - 4 * exp(-4 * log_s))))
        """
        a, b = S_hat[..., 0, 0], S_hat[..., 0, 1]
        c, d = S_hat[..., 1, 0], S_hat[..., 1, 1]
        # Clamp log_s >= 0.5*log(2) since ||S||_F^2 >= 2 for det(S)=1
        ls = log_s.clamp_min(0.5 * math.log(2.0) + 1e-6)
        e_m2 = torch.exp(-2.0 * ls)  # in (0, 0.5]
        denom_hat = 1.0 + 2.0 * e_m2  # in [1, 2], zero overflow!
        u = 2.0 * (a * b + c * d) / denom_hat
        v = (a * a + c * c - b * b - d * d) / denom_hat
        # Exact smooth hyperbolic distance r = arcosh(0.5 * exp(2 * ls)) >= 0 (linear in tree depth!)
        rad_inner = (1.0 - 4.0 * e_m2 * e_m2).clamp_min(1e-8)
        r = 2.0 * ls + torch.log(0.5 * (1.0 + torch.sqrt(rad_inner)))
        return torch.stack([u, v, r * 0.1, torch.tanh(r * 0.2)], dim=-1)  # [..., H, 4]

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        v = self.v_proj(x_seq).view(B, T, self.n_heads, 3)
        M_all = sl2r_exp(v)
        S_hat, log_s = sl2r_scan_parallel(M_all)
        feat = self._sl2r_to_poincare_feat(S_hat, log_s)
        return self.out_proj(feat.reshape(B, T, -1))


# ======================== 2. Hierarchical Parse-Tree Navigation Task ========================
def make_tree_batch(B: int, T: int):
    """Random valid walks on an infinite binary syntax/concept tree:
      Actions: 0 = PUSH_LEFT, 1 = PUSH_RIGHT, 2 = POP_PARENT (only when depth > 0).
      Targets at every step t:
        - depth_t (float, exact tree depth in 0..T)
        - root_branch_t in {0 (at root), 1 (in LEFT subtree of root), 2 (in RIGHT subtree of root)}
          -> tests long-range hierarchical ancestor memory across deep push/pop excursions!
    """
    acts = torch.zeros(B, T, dtype=torch.long)
    depths = torch.zeros(B, T)
    branch = torch.zeros(B, T, dtype=torch.long)
    for b in range(B):
        stack = []
        for t in range(T):
            if len(stack) == 0:
                a = int(torch.randint(0, 2, (1,)).item())
            else:
                r = torch.rand(1).item()
                if r < 0.38:
                    a = 0
                elif r < 0.76:
                    a = 1
                else:
                    a = 2
            acts[b, t] = a
            if a in (0, 1):
                stack.append(a)
            elif stack:
                stack.pop()
            depths[b, t] = float(len(stack))
            branch[b, t] = 0 if len(stack) == 0 else (1 if stack[0] == 0 else 2)
    return acts, depths, branch


def run_tree(kind: str, seed: int, steps: int = 800):
    torch.manual_seed(seed)
    d = 24
    emb = nn.Embedding(3, d)
    if kind == "gru":
        core = nn.GRU(d, d, batch_first=True)
    elif kind == "tf2":
        core = CausalTransformerCore(d=d, n_heads=4, n_layers=2)
    elif kind == "purehh":
        core = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
    elif kind == "spin3":
        core = LieSpin3Layer(in_dim=d, n_heads=4, even_readout=True)
    else:
        core = HyperbolicSL2RLayer(in_dim=d, n_heads=4)

    dec_d = nn.Linear(d, 1)
    dec_b = nn.Linear(d, 3)
    params = list(emb.parameters()) + list(core.parameters()) + list(dec_d.parameters()) + list(dec_b.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3 if kind != "tf2" else 3e-3)

    for _ in range(steps):
        acts, depths, branch = make_tree_batch(64, 12)
        y = core(emb(acts))[0] if kind == "gru" else core(emb(acts))
        loss = F.mse_loss(dec_d(y).squeeze(-1), depths) + F.cross_entropy(dec_b(y).reshape(-1, 3), branch.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

    res = {}
    with torch.no_grad():
        for T_ev in (12, 48, 96):
            torch.manual_seed(6500 + T_ev)
            acts, depths, branch = make_tree_batch(256, T_ev)
            y = core(emb(acts))[0] if kind == "gru" else core(emb(acts))
            d_mae = (dec_d(y[:, -1]).squeeze(-1) - depths[:, -1]).abs().mean().item()
            b_acc = (dec_b(y[:, -1]).argmax(-1) == branch[:, -1]).float().mean().item() * 100.0
            res[T_ev] = (d_mae, b_acc)
    return sum(p.numel() for p in params), res


def main():
    t0 = time.time()
    # Quick fp32-safe O(log T) parity check for SL(2, R)
    torch.manual_seed(0)
    M = sl2r_exp(torch.randn(4, 64, 2, 3))
    S_hat_par, ls_par = sl2r_scan_parallel(M)
    s = torch.eye(2).view(1, 1, 2, 2).expand(4, 2, 2, 2).clone()
    ls = torch.zeros(4, 2)
    outs_h, outs_ls = [], []
    for t in range(64):
        s = torch.matmul(M[:, t], s)
        n = s.flatten(-2).norm(dim=-1).clamp_min(1e-8)
        s = s / n.unsqueeze(-1).unsqueeze(-1)
        ls = ls + torch.log(n)
        outs_h.append(s); outs_ls.append(ls)
    err_h = (S_hat_par - torch.stack(outs_h, dim=1)).abs().max().item()
    err_ls = (ls_par - torch.stack(outs_ls, dim=1)).abs().max().item()
    print(f"SL(2, R) fp32-safe O(log T) parallel scan parity (T=64): err_hat={err_h:.2e} | err_log_s={err_ls:.2e}", flush=True)

    seeds = (0, 1, 2)
    print("\n=== #65 HYPERBOLIC SL(2, R) SPINOR ON BINARY PARSE-TREE TRACKING (Depth MAE / Root-Branch Acc %, 3 seeds) ===", flush=True)
    print(f"{'Model (trained T=12)':<26s} | {'Params':>6s} | {'1x (T=12)':>16s} | {'4x (T=48)':>16s} | {'8x (T=96)':>16s}", flush=True)
    print("-" * 92, flush=True)
    for k, lbl in (
        ("gru", "GRU"),
        ("tf2", "2L Causal Transformer"),
        ("purehh", "PureHH (K=0, O(d))"),
        ("spin3", "Lie-Spin(3) (K>0, SU2)"),
        ("sl2r", "Hyperbolic SL(2,R) (K<0)"),
    ):
        rs = [run_tree(k, s) for s in seeds]
        cols = [
            f"{sum(r[1][T][0] for r in rs)/3:4.2f} / {sum(r[1][T][1] for r in rs)/3:5.1f}%"
            for T in (12, 48, 96)
        ]
        print(f"{lbl:<26s} | {rs[0][0]/1e3:4.1f}k | {cols[0]:>16s} | {cols[1]:>16s} | {cols[2]:>16s}", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s on CPU.", flush=True)


if __name__ == "__main__":
    main()

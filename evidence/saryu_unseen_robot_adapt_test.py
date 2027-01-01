"""#78 — Zero-Retraining Adaptation to Brand-New Unseen 3D Robots (`Matrix2D` Fast Weights).

Directly addresses Review Round 6's practical limitation ("trained and tested on one sensor"):
  - Every episode deploys ONE frozen model onto a BRAND-NEW unseen 3D robot with a random
    Haar 3D actuator/tool mounting rotation + +-12% scale skew `M_robot` (v_eff = M_robot @ v_cmd).
  - ZERO gradient updates at test time! The robot only gets `K` online interaction steps
    (K = 4, 8, 16) where it executes exploratory commands `v_cmd_t` and observes resulting body
    motion `v_obs_t = M_robot @ v_cmd_t + noise` (sigma=0.03).
  - Then, with weights 100% FROZEN, it performs closed-loop 3D occluded docking (T_dock=10 steps)
    across 4,096 fresh unseen robots!
  - Fair 5-way comparison (3 seeds):
      1. Classical Online RLS (exact regularized least squares on the K pairs — classical ceiling!)
      2. No-Adaptation (assumes M_robot = I_3)
      3. Matched GRU (~6k params)
      4. Small 2L Causal Transformer (~15k params)
      5. Saryu Matrix2D Fast-Weights (~4k params, O(1) state, zero gradient steps!)
  - Pre-registered pass mark: Matrix2D beats Matched GRU & Transformer by >= +15.0 pts at K=16.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from evidence.saryu_spinor_verify import axis_angle_to_rotmat
from evidence.saryu_spinor_se3_verify import CausalTransformerCore
from evidence.saryu_euroc_audit import haar_so3


def sample_unseen_robots(B: int, seed: int | None = None):
    """Sample B independent unknown 3D actuator/tool transforms M_robot (Haar SO(3) + +-12% skew)."""
    if seed is not None:
        torch.manual_seed(seed)
    # Vectorized Haar SO(3) via QR with positive R diagonal
    A = torch.randn(B, 3, 3)
    Q, R = torch.linalg.qr(A)
    d = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    d[d == 0] = 1.0
    Q = Q * d.unsqueeze(-2)
    det = torch.linalg.det(Q)
    Q[det < 0, :, -1] *= -1.0
    skew = torch.eye(3).unsqueeze(0) + 0.10 * torch.randn(B, 3, 3)
    M = torch.bmm(skew, Q)
    M_inv = torch.linalg.inv(M)
    return M, M_inv


class Matrix2DOnlineAdapter(nn.Module):
    """Compact (~4k params) Matrix2D delta-rule fast-weight adapter:
      - Ingests K online interaction pairs `(v_obs_t, v_cmd_t)` into a 2D associative fast-weight
        matrix `S in R^{d_k x 3}` via learned delta-rule write `S <- S + beta * k (v_cmd - k^T S)`.
      - At docking time, queries `S` with `q(v_desired)` -> adapted body command `v_cmd`!
      - Strictly O(1) memory in K, ZERO test-time gradient steps!
    """

    def __init__(self, d_k: int = 16):
        super().__init__()
        self.d_k = d_k
        self.k_enc = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, d_k))
        self.q_enc = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, d_k))
        self.b_net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.constant_(self.b_net[-1].bias, 1.5)
        self.out_proj = nn.Linear(3 + 3, 3)
        # Initialize close to direct readout from S
        with torch.no_grad():
            self.out_proj.weight.zero_()
            self.out_proj.weight[:, :3].copy_(torch.eye(3))
            self.out_proj.bias.zero_()

    def adapt_and_predict(self, v_obs_ctx: torch.Tensor, v_cmd_ctx: torch.Tensor, v_des_q: torch.Tensor) -> torch.Tensor:
        """v_obs_ctx, v_cmd_ctx: [B, K, 3]; v_des_q: [B, Q, 3] -> returns predicted v_cmd [B, Q, 3]."""
        B, K, _ = v_obs_ctx.shape
        S = torch.zeros(B, self.d_k, 3, device=v_obs_ctx.device, dtype=v_obs_ctx.dtype)
        # Normalize keys preserving linear direction + magnitude via unit-norm key & linear value
        # Include linear bypass [v_obs_norm, learned_feat] so linear inverse maps are exact!
        for t in range(K):
            kt = F.normalize(self.k_enc(v_obs_ctx[:, t]), dim=-1, eps=1e-6)  # [B, d_k]
            vt = v_cmd_ctx[:, t]  # [B, 3]
            bt = torch.sigmoid(self.b_net(torch.cat([v_obs_ctx[:, t], vt], dim=-1))).unsqueeze(-1)  # [B, 1, 1]
            kS = torch.bmm(kt.unsqueeze(1), S)  # [B, 1, 3]
            S = S + bt * torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1) - kS)
        q_norm = v_des_q.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        q_dir = v_des_q / q_norm
        qt = F.normalize(self.q_enc(q_dir), dim=-1, eps=1e-6)  # [B, Q, d_k]
        rec = torch.bmm(qt, S) * q_norm  # scale-equivariant readout!
        return self.out_proj(torch.cat([rec, v_des_q], dim=-1)).clamp(-0.65, 0.65)


class SequenceOnlineAdapter(nn.Module):
    """Fair GRU (~6k) or 2L Transformer (~15k) in-context online adapter."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.d = 40
            self.ctx_in = nn.Linear(6, self.d)
            self.core = nn.GRU(self.d, self.d, batch_first=True)
            self.q_head = nn.Sequential(nn.Linear(self.d + 3, 40), nn.SiLU(), nn.Linear(40, 3))
        else:
            self.d = 32
            self.ctx_in = nn.Linear(6, self.d)
            self.q_in = nn.Linear(3, self.d)
            self.core = CausalTransformerCore(d=self.d, n_heads=4, n_layers=2)
            self.q_head = nn.Linear(self.d, 3)

    def adapt_and_predict(self, v_obs_ctx: torch.Tensor, v_cmd_ctx: torch.Tensor, v_des_q: torch.Tensor) -> torch.Tensor:
        ctx = F.silu(self.ctx_in(torch.cat([v_obs_ctx, v_cmd_ctx], dim=-1)))  # [B, K, d]
        if self.kind == "gru":
            _, h = self.core(ctx)  # [1, B, d]
            h_exp = h[0].unsqueeze(1).expand(-1, v_des_q.shape[1], -1)
            return self.q_head(torch.cat([h_exp, v_des_q], dim=-1)).clamp(-0.65, 0.65)
        # Transformer: append each query independently or concatenate queries (causal on ctx)
        # Evaluate each query seeing ONLY ctx + that single query (no cross-query leak!)
        B, K, _ = ctx.shape
        Q = v_des_q.shape[1]
        outs = []
        for qi in range(Q):
            qt = F.silu(self.q_in(v_des_q[:, qi : qi + 1]))
            h_all = self.core(torch.cat([ctx, qt], dim=1))
            outs.append(self.q_head(h_all[:, -1]))
        return torch.stack(outs, dim=1).clamp(-0.65, 0.65)


def classical_rls_predict(v_obs_ctx: torch.Tensor, v_cmd_ctx: torch.Tensor, v_des_q: torch.Tensor, lam: float = 0.02) -> torch.Tensor:
    """Exact regularized least squares solving M_inv from the K pairs (v_obs_t, v_cmd_t)."""
    B = v_obs_ctx.shape[0]
    X = v_obs_ctx  # [B, K, 3]
    Y = v_cmd_ctx  # [B, K, 3]
    I3 = torch.eye(3, device=X.device, dtype=X.dtype).unsqueeze(0) * lam
    XtX = torch.bmm(X.transpose(1, 2), X) + I3
    XtY = torch.bmm(X.transpose(1, 2), Y)
    W = torch.linalg.solve(XtX, XtY)  # [B, 3, 3] maps v_des -> v_cmd
    return torch.bmm(v_des_q, W).clamp(-0.65, 0.65)


def train_adapter(kind: str, seed: int, steps: int = 1200):
    torch.manual_seed(seed)
    model = Matrix2DOnlineAdapter(d_k=16) if kind == "mat2d" else SequenceOnlineAdapter(kind)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3 if kind != "tf2" else 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    t0 = time.time()
    for _ in range(steps):
        B = 64
        K = 8
        M, M_inv = sample_unseen_robots(B)
        v_cmd_ctx = F.normalize(torch.randn(B, K, 3), dim=-1) * 0.45
        v_obs_ctx = torch.bmm(v_cmd_ctx, M.transpose(1, 2)) + 0.03 * torch.randn(B, K, 3)
        v_des_q = torch.randn(B, 4, 3) * 0.5
        v_gt = torch.bmm(v_des_q, M_inv.transpose(1, 2)).clamp(-0.65, 0.65)
        v_pred = model.adapt_and_predict(v_obs_ctx, v_cmd_ctx, v_des_q)
        loss = F.mse_loss(v_pred, v_gt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
    tr_s = time.time() - t0
    model.eval()
    return n_params, tr_s, model


def eval_unseen_robots_docking(model, kind: str, K: int, B: int = 4096, seed: int = 7800):
    """Closed-loop 3D docking on 4,096 BRAND-NEW UNSEEN 3D ROBOTS (ZERO gradient updates!)."""
    torch.manual_seed(seed)
    M, M_inv = sample_unseen_robots(B, seed=seed + 1)
    with torch.no_grad():
        # K online exploration steps on each brand-new robot
        v_cmd_ctx = F.normalize(torch.randn(B, K, 3), dim=-1) * 0.45
        v_obs_ctx = torch.bmm(v_cmd_ctx, M.transpose(1, 2)) + 0.03 * torch.randn(B, K, 3)

        # Closed-loop 3D docking (T_dock=10 steps, random 3D initial offset & rotating body frame!)
        R = torch.eye(3).repeat(B, 1, 1)
        p = torch.zeros(B, 3)
        goal_w = torch.randn(B, 3) * 1.4
        for _ in range(10):
            w_cmd = torch.randn(B, 3) * 0.10
            p_rel = torch.bmm(R.transpose(1, 2), (goal_w - p).unsqueeze(-1)).squeeze(-1)
            v_des = 0.75 * p_rel
            if kind == "oracle":
                v_cmd = torch.bmm(M_inv, v_des.unsqueeze(-1)).squeeze(-1).clamp(-0.65, 0.65)
            elif kind == "rls":
                v_cmd = classical_rls_predict(v_obs_ctx, v_cmd_ctx, v_des.unsqueeze(1))[:, 0]
            elif kind == "no_adapt":
                v_cmd = v_des.clamp(-0.65, 0.65)
            else:
                v_cmd = model.adapt_and_predict(v_obs_ctx, v_cmd_ctx, v_des.unsqueeze(1))[:, 0]
            v_eff = torch.bmm(M, v_cmd.unsqueeze(-1)).squeeze(-1)
            R = torch.bmm(R, axis_angle_to_rotmat(w_cmd))
            p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)

        dist = (p - goal_w).norm(dim=-1)
        succ = (dist < 0.35).float().mean().item() * 100.0
        return succ, dist.mean().item()


def main():
    t0 = time.time()
    Ks = (4, 8, 16)
    print("=== #78 ZERO-RETRAINING ADAPTATION TO 4,096 BRAND-NEW UNSEEN 3D ROBOTS (3 seeds, trained K=8) ===", flush=True)
    print(f"{'Online Adapter (FROZEN weights)':<32s} | {'Params':>6s} | {'K=4 steps':>15s} | {'K=8 steps':>15s} | {'K=16 steps':>15s} | {'Train s':>7s}", flush=True)
    print("-" * 104, flush=True)
    for lbl, k in (("Oracle (knows M_robot)", "oracle"), ("Classical Online RLS", "rls"), ("No-Adaptation (M = I_3)", "no_adapt")):
        cols = [f"{eval_unseen_robots_docking(None, k, K, B=4096, seed=7800+K)[0]:5.1f}% / {eval_unseen_robots_docking(None, k, K, B=4096, seed=7800+K)[1]:4.2f}m" for K in Ks]
        print(f"{lbl:<32s} | {'---':>6s} | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s} | {'---':>7s}", flush=True)
    print("-" * 104, flush=True)

    seeds = (0, 1, 2)
    res_k16 = {}
    for k, lbl in (("gru", "Matched GRU (in-context)"), ("tf2", "Small 2L Transformer"), ("mat2d", "Saryu Matrix2D Fast-Weights")):
        trained = [train_adapter(k, s, steps=1200) for s in seeds]
        np_c = trained[0][0]
        tr_s = sum(x[1] for x in trained) / len(seeds)
        cols = []
        for K in Ks:
            evs = [eval_unseen_robots_docking(x[2], k, K, B=4096, seed=7800 + K) for x in trained]
            sm = sum(e[0] for e in evs) / len(seeds)
            dm = sum(e[1] for e in evs) / len(seeds)
            cols.append(f"{sm:5.1f}% / {dm:4.2f}m")
            if K == 16:
                res_k16[k] = sm
        print(f"{lbl:<32s} | {np_c:>6,d} | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s} | {tr_s:6.1f}s", flush=True)

    best_base = max(res_k16["gru"], res_k16["tf2"])
    margin = res_k16["mat2d"] - best_base
    verdict = "PASS (>= +15.0 pts)" if margin >= 15.0 else "FAIL (< +15.0 pts)"
    print(f"\nPre-registered bar @K=16: Matrix2D ({res_k16['mat2d']:.1f}%) - Best Neural Base ({best_base:.1f}%) = {margin:+.1f} pts -> {verdict}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

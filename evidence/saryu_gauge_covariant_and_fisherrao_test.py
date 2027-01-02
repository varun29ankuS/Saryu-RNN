"""
#87 — Exploring Open Problems #3 & #4 on CPU:

  #87A — Gauge-Covariant Metric Memory (Unifying RightFrameGaugeConnection + PriorDampedMetricMatrix2D):
         A robot's sensor frame continuously rotates along an unseen SO(3) trajectory
         R_t = R_{t-1} exp(omega_t) while an unseen sheared GL(3) tool/motor map M acts on
         correlated commands u_t (rho=0.88). The sensor only observes rotated body-frame y_body = R_t^T (M u_t).
         Train at T=16, test at 1x (T=16), 4x (T=64), 8x (T=128) across 3 seeds (n=512).
         Compares:
           1. Uncoupled PriorDampedMetricMatrix2D (no gauge frame transport)
           2. Flat GRU (~20k params, sees u_t, y_body_t, omega_t)
           3. Unified GaugeCovariantMetricMemory (~200p: transports keys & queries via G_t in SO(3)
              into canonical frame before updating PriorDampedMetricMatrix2D!)

  #87B — Fixing #83D's Non-Stationary Streaming AURC via Scale-Invariant Uncertainty Proxies:
         Compares 4 zero-supervision scores on #83B's exact T=96 non-stationary 16D swap task (3 seeds):
           1. Unnormalized q^T P_t q                  (#83D baseline: AURC worse than random)
           2. Fisher-Rao Directional Leverage         q_hat^T P_t q_hat = (q^T P_t q) / ||q||^2
           3. Normalized Hat-Matrix Leverage          (q^T P_t q) / (lam + q^T P_t q)
           4. Relative-Error Uncertainty Ratio        sqrt(q^T P_t q) / (||u_hat|| + 0.1)
"""

import os
import sys
import math
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.metric_memory import PriorDampedMetricMatrix2D
from evidence.saryu_metric_matrix2d_nonstationary_benchmark import (
    sample_nonstationary_stream,
    StreamingPriorDampedMetric2D,
)


# ======================================================================================
# #87A: Gauge-Covariant Metric Memory (Unified SO(3) Gauge Connection + MetricMatrix2D)
# ======================================================================================

def sample_rotating_gl3_batch(B, T, rho=0.88, device="cpu"):
    """
    Each episode has:
      - Unseen sheared GL(3) tool matrix M (kappa in [2, 6])
      - Unseen continuous SO(3) sensor-frame rotation R_t = R_{t-1} exp(hat(omega_t))
      - Correlated commands u_t (AR(1) rho=0.88)
      - Observed body-frame measurement y_body_t = R_t^T (M u_t)
      - At final step T, query y_body_q in the current body frame R_T; target u* = M^{-1} (R_T y_body_q).
    """
    A1 = torch.randn(B, 3, 3, device=device); U, _ = torch.linalg.qr(A1)
    A2 = torch.randn(B, 3, 3, device=device); V, _ = torch.linalg.qr(A2)
    s_min = 0.5 + 0.3 * torch.rand(B, 1, device=device)
    kappa = 2.0 + 4.0 * torch.rand(B, 1, device=device)
    s_mid = s_min * (1.0 + (kappa - 1.0) * torch.rand(B, 1, device=device))
    s = torch.cat([s_min * kappa, s_mid, s_min], dim=-1)
    M = torch.bmm(U * s.unsqueeze(1), V.transpose(-1, -2))
    M_inv = torch.linalg.inv(M)

    omega = torch.randn(B, T, 3, device=device) * 0.35
    u = torch.zeros(B, T, 3, device=device)
    y_body = torch.zeros(B, T, 3, device=device)
    cur_u = torch.randn(B, 3, device=device)
    sn = math.sqrt(1.0 - rho * rho)
    R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()

    for t in range(T):
        wx, wy, wz = omega[:, t, 0], omega[:, t, 1], omega[:, t, 2]
        K = torch.zeros(B, 3, 3, device=device)
        K[:, 0, 1] = -wz; K[:, 1, 0] = wz
        K[:, 0, 2] = wy;  K[:, 2, 0] = -wy
        K[:, 1, 2] = -wx; K[:, 2, 1] = wx
        R = torch.bmm(R, torch.matrix_exp(K))

        cur_u = rho * cur_u + sn * torch.randn(B, 3, device=device)
        u[:, t] = cur_u
        y_world = torch.bmm(M, cur_u.unsqueeze(-1)).squeeze(-1)
        y_body[:, t] = torch.bmm(R.transpose(-1, -2), y_world.unsqueeze(-1)).squeeze(-1)

    yq_world = torch.randn(B, 3, device=device)
    yq_body = torch.bmm(R.transpose(-1, -2), yq_world.unsqueeze(-1)).squeeze(-1)
    u_tgt = torch.bmm(M_inv, yq_world.unsqueeze(-1)).squeeze(-1)
    return u, y_body, omega, yq_body, u_tgt


class UncoupledMetricMemory(nn.Module):
    """PriorDampedMetricMatrix2D without gauge transport (sees y_body and omega directly)."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.k_net = nn.Linear(6, d_k)
        self.q_net = nn.Linear(6, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=0.95, init_eps=0.1)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body):
        B, T, _ = u.shape
        k = self.k_net(torch.cat([y_body, omega], dim=-1))
        v = self.v_net(u)
        q_last = self.q_net(torch.cat([yq_body, omega[:, -1]], dim=-1))
        q_seq = q_last.unsqueeze(1).expand(B, T, -1)
        r, _, _ = self.mem(k, v, q_seq)
        return self.out(r[:, -1])


class FlatGRURotating(nn.Module):
    def __init__(self, d_hid=64):
        super().__init__()
        self.gru = nn.GRU(9, d_hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d_hid + 3, 48), nn.GELU(), nn.Linear(48, 3))

    def forward(self, u, y_body, omega, yq_body):
        h, _ = self.gru(torch.cat([u, y_body, omega], dim=-1))
        return self.head(torch.cat([h[:, -1], yq_body], dim=-1))


class GaugeCovariantMetricMemory(nn.Module):
    """
    UNIFIED Part I + Part II:
      1. Learned RightFrameGaugeConnection maps omega_t -> A(omega_t) in so(3),
         integrating G_t = G_{t-1} exp(A(omega_t)) in SO(3) via O(log T) parallel scan.
      2. Covariantly parallel-transports body-frame observations into the canonical frame:
         y_canon_t = G_t y_body_t,   yq_canon = G_T yq_body.
      3. Feeds canonical keys into PriorDampedMetricMatrix2D (exact O(log T) Redheffer scan!).
    """
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.conn_net = nn.Linear(3, 3, bias=False)  # 9p learned Lie-algebra connection!
        idx_i, idx_j = torch.triu_indices(3, 3, offset=1)
        self.register_buffer("idx_i", idx_i)
        self.register_buffer("idx_j", idx_j)
        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=0.98, init_eps=0.05)
        self.out = nn.Linear(d_v, 3)

    def _integrate_gauge(self, omega):
        B, T, _ = omega.shape
        c = self.conn_net(omega)
        A = torch.zeros(B, T, 3, 3, device=omega.device, dtype=omega.dtype)
        A[..., self.idx_i, self.idx_j] = c
        A[..., self.idx_j, self.idx_i] = -c
        G = torch.matrix_exp(A)
        # Associative O(log T) right-product prefix scan: G_cum[t] = G_1 @ ... @ G_t
        step = 1
        while step < T:
            prod = torch.matmul(G[:, :-step], G[:, step:])
            G = torch.cat([G[:, :step], prod], dim=1)
            step *= 2
        return G

    def forward(self, u, y_body, omega, yq_body):
        B, T, _ = u.shape
        G = self._integrate_gauge(omega)  # (B, T, 3, 3) in SO(3)
        y_canon = torch.matmul(G, y_body.unsqueeze(-1)).squeeze(-1)
        yq_canon = torch.bmm(G[:, -1], yq_body.unsqueeze(-1)).squeeze(-1)

        k = self.k_net(y_canon)
        v = self.v_net(u)
        q_last = self.q_net(yq_canon)
        q_seq = q_last.unsqueeze(1).expand(B, T, -1)
        r, _, _ = self.mem(k, v, q_seq)
        return self.out(r[:, -1])


def run_87a():
    print("=" * 98)
    print("#87A — GAUGE-COVARIANT METRIC MEMORY (Unified SO(3) Gauge + PriorDampedMetricMatrix2D)")
    print("       Joint rotating SO(3) sensor frame + unseen sheared GL(3) tool (rho=0.88, train T=16, 3 seeds)")
    print("=" * 98)
    specs = [
        ("Uncoupled PriorDampedMetric2D", lambda: UncoupledMetricMemory(12, 8)),
        ("Flat GRU (18k)", lambda: FlatGRURotating(64)),
        ("GaugeCovariantMetricMemory (Unified)", lambda: GaugeCovariantMetricMemory(12, 8)),
    ]
    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        res = {16: [], 64: [], 128: []}
        for s in (0, 1, 2):
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=6e-3)
            for _ in range(500):
                u, yb, om, yqb, ut = sample_rotating_gl3_batch(128, 16, rho=0.88)
                loss = F.mse_loss(m(u, yb, om, yqb), ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                for T in (16, 64, 128):
                    torch.manual_seed(8000 + T)
                    u, yb, om, yqb, ut = sample_rotating_gl3_batch(512, T, rho=0.88)
                    pred = m(u, yb, om, yqb)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    res[T].append(float((rel < 0.15).float().mean()) * 100.0)
        print(f"  {name:38s} ({n_p:5d}p) | 1x(T=16): {np.mean(res[16]):5.1f}+/-{np.std(res[16]):3.1f}% | "
              f"4x(T=64): {np.mean(res[64]):5.1f}+/-{np.std(res[64]):3.1f}% | "
              f"8x(T=128): {np.mean(res[128]):5.1f}+/-{np.std(res[128]):3.1f}%")


# ======================================================================================
# #87B: Scale-Invariant Fisher-Rao Directional Leverage vs Unnormalized q^T P_t q (AURC)
# ======================================================================================

def compute_aurc(ok, scores):
    order = np.argsort(scores)  # ascending uncertainty = most confident first
    err_sorted = 1.0 - ok[order]
    N = len(err_sorted)
    grid = np.linspace(0.01, 1.0, 100)
    risks = np.array([float(err_sorted[:max(1, int(round(g * N)))].mean()) for g in grid])
    aurc = float(np.sum(0.5 * (risks[:-1] + risks[1:]) * np.diff(grid)))
    cov20 = float((1.0 - err_sorted[:max(1, int(round(0.20 * N)))].mean()) * 100.0)
    cov50 = float((1.0 - err_sorted[:max(1, int(round(0.50 * N)))].mean()) * 100.0)
    cov100 = float((1.0 - err_sorted.mean()) * 100.0)
    return aurc, cov20, cov50, cov100


def run_87b():
    print("\n" + "=" * 98)
    print("#87B — FIXING #83D STREAMING AURC: SCALE-INVARIANT FISHER-RAO & RELATIVE UNCERTAINTY PROXIES")
    print("       Non-stationary 16D swap (T=96, post-warmup t=8..95, n=1,024, 3 seeds)")
    print("=" * 98)
    torch.manual_seed(777)
    W_enc = torch.randn(3, 16) * 0.9
    torch.manual_seed(9999)
    u_te, z_te, zq_te, ut_te = sample_nonstationary_stream(1024, 96, W_enc, swap_t=48, rho=0.88)

    score_names = [
        "1. Unnormalized q^T P_t q (#83D baseline)",
        "2. Fisher-Rao Directional q_hat^T P_t q_hat",
        "3. Normalized Hat Leverage (q^T P q)/(lam + q^T P q)",
        "4. Relative-Error Ratio sqrt(q^T P q)/(||u_hat||+0.1)",
    ]
    agg = {name: {"aurc": [], "rand": [], "c20": [], "c50": [], "c100": []} for name in score_names}

    for s in (0, 1, 2):
        torch.manual_seed(s)
        m = StreamingPriorDampedMetric2D(16, 12, 8, init_lam=0.88)
        opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
        for step in range(420):
            swap_t = 16 if (step % 2 == 1) else None
            u_b, z_b, zq_b, ut_b = sample_nonstationary_stream(64, 32, W_enc, swap_t=swap_t, rho=0.88)
            loss = F.mse_loss(m(u_b, z_b, zq_b), ut_b)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            q_lat = m.q_net(zq_te)
            pred, unc = m(u_te, z_te, zq_te, return_unc=True)
            rel = (pred - ut_te).norm(dim=-1) / ut_te.norm(dim=-1).clamp_min(1e-3)
            ok = (rel[:, 8:] < 0.25).float().reshape(-1).numpy()

            q_norm2 = (q_lat[:, 8:] ** 2).sum(dim=-1).clamp_min(1e-6).reshape(-1).numpy()
            u_norm = pred[:, 8:].norm(dim=-1).reshape(-1).numpy()
            raw_unc = unc[:, 8:].reshape(-1).numpy()
            lam_val = float(m.mem.lam.item())

            scores_list = [
                raw_unc,
                raw_unc / q_norm2,
                raw_unc / (lam_val + raw_unc),
                np.sqrt(np.maximum(raw_unc, 0.0)) / (u_norm + 0.1),
            ]
            rand_base = float((1.0 - ok).mean())
            for name, sc in zip(score_names, scores_list):
                aurc, c20, c50, c100 = compute_aurc(ok, sc)
                agg[name]["aurc"].append(aurc)
                agg[name]["rand"].append(rand_base)
                agg[name]["c20"].append(c20)
                agg[name]["c50"].append(c50)
                agg[name]["c100"].append(c100)

    for name in score_names:
        a = agg[name]
        da = np.mean(a["aurc"]) - np.mean(a["rand"])
        print(f"  {name:54s} | Acc@20/50/100%: {np.mean(a['c20']):4.1f}/{np.mean(a['c50']):4.1f}/{np.mean(a['c100']):4.1f}% | "
              f"AURC: {np.mean(a['aurc']):.4f} (vs rand {np.mean(a['rand']):.4f}, delta {da:+.4f})")


def main():
    t0 = time.perf_counter()
    run_87a()
    run_87b()
    print(f"\n#87 completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

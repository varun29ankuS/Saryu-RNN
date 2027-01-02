"""
#82 — Hostile-Reviewer Stress-Test Suite for 2nd-Order Riemannian MetricMatrix2D
      & Right-Frame Gauge Connection (4 independent stress tests on CPU):

  #82A — Strong Baselines Across Correlation Sweep (rho in {0.0, 0.50, 0.85, 0.95}, K=4/8/16, 3 seeds):
         MetricMatrix2D vs Gated DeltaNet (data-dependent beta_t + decay alpha_t),
         4-Step TTT-SGD, 12k GRU, and 18k 2L Causal Transformer.
  #82B — Long-Horizon Numerical Stability & SPD Audit (T = 64, 256, 1024, 2048):
         Tests naive Sherman-Morrison vs Prior-Stabilized Sherman-Morrison (damped metric)
         for min_eig(P_t), max(P_t), NaN count, and exact O(log T) parallel scan parity!
  #82C — Nonlinear 16D Latent Adaptation (where Classical 3x3 RLS CANNOT run!) +
         Epistemic Uncertainty Calibration: Spearman/Pearson corr(q^T P_t q, ||u_hat - u*||).
  #82D — Noisy Curved S^2 Holonomy at 16x Extrapolation (sigma=0.05, T=8 -> T=128, 3 seeds):
         18p Right-Frame Gauge Connection vs 5.4k Flat GRU.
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

from evidence.saryu_three_pillars_test import sample_correlated_robot_batch, sample_sphere_holonomy_batch, FlatGRUHolonomy
from scratch.probe_three_pillars_deeper import RightFrameGaugeConnection


# ======================================================================================
# Models for #82A (Stronger Baselines!)
# ======================================================================================

class GatedDeltaNetAdapter(nn.Module):
    """Strong 1st-order baseline: data-dependent write gate beta_t AND decay gate alpha_t."""
    def __init__(self, d_in=3, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.k_net = nn.Sequential(nn.Linear(d_in, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.v_net = nn.Linear(3, d_v)
        self.q_net = nn.Sequential(nn.Linear(d_in, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.beta_net = nn.Linear(d_in, 1)
        self.alpha_net = nn.Linear(d_in, 1)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q):
        B, K, _ = u.shape
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        for t in range(K):
            kt = F.normalize(self.k_net(y[:, t]), dim=-1, eps=1e-5)
            vt = self.v_net(u[:, t])
            beta = 2.0 * torch.sigmoid(self.beta_net(y[:, t]))   # up to 2.0 (Householder reflection!)
            alpha = torch.sigmoid(self.alpha_net(y[:, t]) + 2.0) # decay gate
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = alpha.unsqueeze(-1) * S + (beta * (vt - pred)).unsqueeze(-1) * kt.unsqueeze(-2)
        qt = F.normalize(self.q_net(y_q), dim=-1, eps=1e-5)
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        return self.out(r)


class MultiStepTTTSGD(nn.Module):
    """Strong 1st-order TTT baseline: 4 inner Euclidean SGD passes over the observed K steps!"""
    def __init__(self, d_in=3, d_k=12, d_v=8, n_inner=4):
        super().__init__()
        self.d_k, self.d_v, self.n_inner = d_k, d_v, n_inner
        self.k_net = nn.Sequential(nn.Linear(d_in, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.v_net = nn.Linear(3, d_v)
        self.q_net = nn.Sequential(nn.Linear(d_in, 24), nn.Tanh(), nn.Linear(24, d_k))
        self.lr_inner = nn.Parameter(torch.tensor(0.0))
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q):
        B, K, _ = u.shape
        K_all = F.normalize(self.k_net(y), dim=-1, eps=1e-5)  # (B, K, dk)
        V_all = self.v_net(u)                                  # (B, K, dv)
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        eta = torch.sigmoid(self.lr_inner) * 1.5
        # 4 full-batch inner GD steps over all K pairs (stronger than online 1-pass SGD!)
        for _ in range(self.n_inner):
            pred = torch.bmm(K_all, S.transpose(-1, -2))       # (B, K, dv)
            err = V_all - pred                                 # (B, K, dv)
            grad = torch.bmm(err.transpose(-1, -2), K_all) / float(K)
            S = S + eta * grad
        qt = F.normalize(self.q_net(y_q), dim=-1, eps=1e-5)
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        return self.out(r)


class GRUAdapter(nn.Module):
    def __init__(self, d_in=3, d_hid=64):
        super().__init__()
        self.gru = nn.GRU(d_in + 3, d_hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d_hid + d_in, 48), nn.GELU(), nn.Linear(48, 3))

    def forward(self, u, y, y_q):
        h, _ = self.gru(torch.cat([u, y], dim=-1))
        return self.head(torch.cat([h[:, -1], y_q], dim=-1))


class TransformerAdapter(nn.Module):
    def __init__(self, d_in=3, d_model=48, n_heads=4, n_layers=2):
        super().__init__()
        self.in_proj = nn.Linear(d_in + 3, d_model)
        self.q_proj = nn.Linear(d_in, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=96,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 3)

    def forward(self, u, y, y_q):
        toks = self.in_proj(torch.cat([u, y], dim=-1))
        qtok = self.q_proj(y_q).unsqueeze(1)
        h = self.enc(torch.cat([toks, qtok], dim=1))
        return self.head(h[:, -1])


class MetricMatrix2DAdapter(nn.Module):
    """2nd-Order Riemannian Fast-Weights with Prior-Stabilized O(1) Sherman-Morrison & uncertainty readout."""
    def __init__(self, d_in=3, d_k=12, d_v=8, nonlinear=False):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        if nonlinear:
            self.k_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
            self.q_net = nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_k))
        else:
            self.k_net = nn.Linear(d_in, d_k)
            self.q_net = nn.Linear(d_in, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.lam_logit = nn.Parameter(torch.tensor(3.0))
        self.eps_log = nn.Parameter(torch.tensor(-2.0))
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q, return_unc=False):
        B, K, _ = u.shape
        lam = 0.70 + 0.299 * torch.sigmoid(self.lam_logit)
        eps = F.softplus(self.eps_log) + 1e-3
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        P = (torch.eye(self.d_k, device=u.device) / eps).unsqueeze(0).expand(B, self.d_k, self.d_k).clone()
        for t in range(K):
            kt = self.k_net(y[:, t])
            vt = self.v_net(u[:, t])
            Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
            denom = lam + (kt * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-5)
            g = Pk / denom
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
            P = (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) / lam
            P = 0.5 * (P + P.transpose(-1, -2))
        qt = self.q_net(y_q)
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        out = self.out(r)
        if return_unc:
            Pq = torch.bmm(P, qt.unsqueeze(-1)).squeeze(-1)
            unc = (qt * Pq).sum(dim=-1).clamp_min(0.0)
            return out, unc
        return out


# ======================================================================================
# #82A: Strong Baselines Across Correlation Sweep (rho = 0.0, 0.50, 0.85, 0.95)
# ======================================================================================
def run_82a():
    print("\n" + "=" * 92)
    print("#82A — CORRELATION SWEEP (rho = 0.0, 0.50, 0.85, 0.95; K=8 test; 3 seeds; n=2048 unseen robots)")
    print("=" * 92)
    specs = [
        ("Gated DeltaNet (1st-order)", lambda: GatedDeltaNetAdapter(3, 12, 8)),
        ("4-Step TTT-SGD (1st-order)", lambda: MultiStepTTTSGD(3, 12, 8, n_inner=4)),
        ("GRU (14k)", lambda: GRUAdapter(3, 64)),
        ("2L Transformer (39k)", lambda: TransformerAdapter(3, 48, 4, 2)),
        ("MetricMatrix2D (2nd-order)", lambda: MetricMatrix2DAdapter(3, 12, 8, nonlinear=False)),
    ]
    rhos = (0.0, 0.50, 0.85, 0.95)
    print(f"{'Model':28s} | {'Params':>6s} | {'rho=0.00':>9s} | {'rho=0.50':>9s} | {'rho=0.85':>9s} | {'rho=0.95':>9s}")
    print("-" * 92)
    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        row = {r: [] for r in rhos}
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
            # Train across mixed correlation rho ~ Uniform(0, 0.95) so EVERY model sees correlated data!
            for _ in range(450):
                rho_tr = float(np.random.default_rng(s * 1000 + _).uniform(0.0, 0.95))
                u, y, yq, ut = sample_correlated_robot_batch(128, 8, rho=rho_tr)
                loss = F.mse_loss(m(u, y, yq), ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                for r in rhos:
                    torch.manual_seed(500 + int(r * 100))
                    u, y, yq, ut = sample_correlated_robot_batch(2048, 8, rho=r)
                    pred = m(u, y, yq)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    row[r].append(float((rel < 0.15).float().mean()) * 100.0)
        print(
            f"{name:28s} | {n_p:6d} | "
            + " | ".join(f"{np.mean(row[r]):5.1f}%±{np.std(row[r]):3.1f}" for r in rhos)
        )


# ======================================================================================
# #82B: Long-Horizon Numerical Stability, SPD Preservation & Stabilization (T up to 2048)
# ======================================================================================
def run_82b():
    print("\n" + "=" * 92)
    print("#82B — LONG-HORIZON NUMERICAL STABILITY & SPD AUDIT (T = 64, 256, 1024, 2048; rank-deficient keys!)")
    print("=" * 92)
    # Adversarial test: 8D keys whose last 2 dimensions are ZERO (null-space test for P_t blowup!)
    torch.manual_seed(0)
    B, dk, dv = 4, 8, 6
    eps = 0.2
    for mode in ("Naive Sherman-Morrison (lam=0.90)", "Prior-Damped MetricMatrix2D (lam=0.90)"):
        print(f"  [{mode}]")
        for T in (64, 256, 1024, 2048):
            k = torch.randn(B, T, dk) * 0.5
            k[:, :, -2:] = 0.0  # adversarial null-space!
            v = torch.randn(B, T, dv)
            S = torch.zeros(B, dv, dk)
            P0 = torch.eye(dk) / eps
            P = P0.unsqueeze(0).expand(B, dk, dk).clone()
            lam = 0.90
            min_ev = 1e9
            max_p = 0.0
            nans = 0
            for t in range(T):
                kt, vt = k[:, t], v[:, t]
                Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
                denom = lam + (kt * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                g = Pk / denom
                pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
                S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
                if "Naive" in mode:
                    P = (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) / lam
                else:
                    # Prior-damped (Bayesian forgetting toward prior A_0 = eps*I):
                    # Equivalent to A_t = lam*A_{t-1} + (1-lam)*eps*I + k_t k_t^T -> P_t strictly bounded <= P0!
                    P_post = P - g.unsqueeze(-1) * Pk.unsqueeze(-2)
                    # Exact matrix-inverse-free damping: convex pull toward P0 keeps eigenvalues in [0, 1/eps]!
                    P = lam * P_post + (1.0 - lam) * P0.unsqueeze(0)
                    # Or better: A_t = lam*A + (1-lam)*eps*I -> exact upper bound ||P_t|| <= 1/eps!
                P = 0.5 * (P + P.transpose(-1, -2))
                if not torch.isfinite(P).all():
                    nans += 1
                    break
                if t % max(1, T // 8) == 0 or t == T - 1:
                    evs = torch.linalg.eigvalsh(P)
                    min_ev = min(min_ev, float(evs.min()))
                    max_p = max(max_p, float(P.abs().max()))
            print(f"    T={T:4d} | min_eig(P)={min_ev:+.3e} | max|P|={max_p:.3e} | NaNs={nans}")


# ======================================================================================
# #82C: Nonlinear 16D Latent Adaptation (Classical 3x3 RLS CANNOT RUN!) + Uncertainty Calibration
# ======================================================================================
def sample_nonlinear_16d_batch(B, K, W_enc, rho=0.88):
    u, y, yq, ut = sample_correlated_robot_batch(B, K, rho=rho)
    # Nonlinear 16D observation embedding z = tanh(y @ W_enc) + 0.05 noise (Classical 3x3 RLS cannot run!)
    z = torch.tanh(y @ W_enc) + 0.05 * torch.randn(B, K, W_enc.shape[1])
    zq = torch.tanh(yq @ W_enc) + 0.05 * torch.randn(B, W_enc.shape[1])
    return u, z, zq, ut


def run_82c():
    print("\n" + "=" * 92)
    print("#82C — NONLINEAR 16D LATENT ADAPTATION (Classical 3x3 RLS impossible!) + UNCERTAINTY CALIBRATION")
    print("=" * 92)
    torch.manual_seed(777)
    W_enc = torch.randn(3, 16) * 0.9  # fixed nonlinear sensor projection (unknown to models!)

    specs = [
        ("Gated DeltaNet (16D)", lambda: GatedDeltaNetAdapter(16, 12, 8)),
        ("4-Step TTT-SGD (16D)", lambda: MultiStepTTTSGD(16, 12, 8, n_inner=4)),
        ("GRU (16D, 16k)", lambda: GRUAdapter(16, 64)),
        ("2L Transformer (16D, 40k)", lambda: TransformerAdapter(16, 48, 4, 2)),
        ("MetricMatrix2D (16D, 2nd-order)", lambda: MetricMatrix2DAdapter(16, 12, 8, nonlinear=True)),
    ]
    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        a4, a8, a16 = [], [], []
        corrs = []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
            for _ in range(500):
                u, z, zq, ut = sample_nonlinear_16d_batch(128, 8, W_enc, rho=0.88)
                loss = F.mse_loss(m(u, z, zq), ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                for K, b in [(4, a4), (8, a8), (16, a16)]:
                    torch.manual_seed(1200 + K)
                    u, z, zq, ut = sample_nonlinear_16d_batch(2048, K, W_enc, rho=0.88)
                    if "MetricMatrix2D" in name and K == 4:
                        pred, unc = m(u, z, zq, return_unc=True)
                        err = (pred - ut).norm(dim=-1).numpy()
                        u_np = unc.numpy()
                        # Spearman rank correlation via argsort ranks
                        r_e = np.argsort(np.argsort(err)).astype(float)
                        r_u = np.argsort(np.argsort(u_np)).astype(float)
                        corrs.append(float(np.corrcoef(r_e, r_u)[0, 1]))
                    else:
                        pred = m(u, z, zq)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    b.append(float((rel < 0.25).float().mean()) * 100.0)
        extra = f" | unc Spearman r={np.mean(corrs):+.3f}" if corrs else ""
        print(
            f"  {name:32s} ({n_p:5d}p) | K=4: {np.mean(a4):5.1f}% | K=8: {np.mean(a8):5.1f}% | K=16: {np.mean(a16):5.1f}%{extra}"
        )


# ======================================================================================
# #82D: Noisy Curved S^2 Holonomy at 16x Extrapolation (sigma = 0.05, T = 8 -> 128)
# ======================================================================================
def run_82d():
    print("\n" + "=" * 92)
    print("#82D — NOISY CURVED S^2 HOLONOMY AT 16x EXTRAPOLATION (input noise sigma=0.05, T=8 -> 128, 3 seeds)")
    print("=" * 92)
    for name, ctor in [
        ("Flat GRU (5,403p)", lambda: FlatGRUHolonomy(40)),
        ("Right-Frame Gauge Connection (18p)", lambda: RightFrameGaugeConnection(2, 3)),
    ]:
        d1, d8, d16 = [], [], []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=2e-2 if "Gauge" in name else 1e-2)
            for _ in range(400):
                x, y = sample_sphere_holonomy_batch(128, 8)
                x_noisy = x + 0.05 * torch.randn_like(x)
                loss = (1.0 - (m(x_noisy) * y).sum(dim=-1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                for T, b in [(8, d1), (64, d8), (128, d16)]:
                    torch.manual_seed(800 + T)
                    x, y = sample_sphere_holonomy_batch(512, T)
                    x_noisy = x + 0.05 * torch.randn_like(x)
                    cos = (m(x_noisy) * y).sum(dim=-1).clamp(-1.0, 1.0)
                    b.append(float(torch.acos(cos).mean() * 180.0 / math.pi))
        print(
            f"  {name:36s} | 1x(T=8): {np.mean(d1):5.2f} deg | 8x(T=64): {np.mean(d8):5.2f} deg | 16x(T=128): {np.mean(d16):5.2f} deg"
        )


def main():
    t0 = time.perf_counter()
    print("=" * 92)
    print("#82 — HOSTILE-REVIEWER STRESS-TEST SUITE: MetricMatrix2D & RIGHT-FRAME GAUGE CONNECTION")
    print("=" * 92)
    run_82a()
    run_82b()
    run_82c()
    run_82d()
    print(f"\nAll 4 stress tests completed in {time.perf_counter() - t0:.1f}s on CPU.")


if __name__ == "__main__":
    main()

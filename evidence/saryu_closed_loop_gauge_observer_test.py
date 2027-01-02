"""
#87D — Closed-Loop Lie-Group Observer + Gauge-Covariant Metric Memory (Gyro Noise & Bias Audit)

Tests the fundamental missing physics principle: TWO-WAY CLOSED-LOOP FEEDBACK at inference time!
  - Open-Loop GaugeCovariantMetricMemory (#87C): G_t -> (S_t, P_t) one-way only.
  - Closed-Loop ObserverGaugeMetricMemory (+2 learned params K_P, K_I):
      1. Forward PriorDampedMetricMatrix2D predicts canonical y_hat_world = F_{t-1} u_t
         with uncertainty u_t^T P_fwd u_t -> confidence weight w_t = 1 / (1 + u_t^T P_fwd u_t).
      2. Body-frame Lie-algebra rotational innovation (Mahony 2008 SO(3) observer):
           e_rot = normalize(y_body) x normalize(G_t^-^T y_hat_world) in so(3).
      3. Proportional-Integral (PI) Lie-algebra feedback closes the loop:
           G_t   = G_t^- exp([w_t * K_P * e_rot]_x)
           b_hat = b_hat - w_t * K_I * e_rot      (online gyro bias cancellation!)

Fair comparison (3 seeds, n=512, full per-seed mean +/- std):
  - Both Open-Loop and Closed-Loop trained identically (T=16, light gyro noise sigma=0.03 + light bias 0.03).
  - Evaluated on:
      1. Clean 1x (T=16) / 4x (T=64)
      2. Unseen White Gyro Noise (sigma=0.05) 1x / 4x
      3. Unseen Constant Gyro Bias (|b_i| <= 0.08 rad/step -> ~290 deg drift over T=64!) 1x / 4x
      4. Combined Noise (0.05) + Bias (0.08) 1x / 4x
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


def hat_so3(w):
    """Map (..., 3) angular velocity vector to (..., 3, 3) skew-symmetric matrix in so(3)."""
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = torch.zeros_like(wx)
    row0 = torch.stack([z, -wz, wy], dim=-1)
    row1 = torch.stack([wz, z, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, z], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def sample_rotating_gl3_bias(B, T, rho=0.88, gyro_noise=0.0, bias_mag=0.0, device="cpu"):
    A1 = torch.randn(B, 3, 3, device=device); U, _ = torch.linalg.qr(A1)
    A2 = torch.randn(B, 3, 3, device=device); V, _ = torch.linalg.qr(A2)
    s_min = 0.5 + 0.3 * torch.rand(B, 1, device=device)
    kappa = 2.0 + 4.0 * torch.rand(B, 1, device=device)
    s_mid = s_min * (1.0 + (kappa - 1.0) * torch.rand(B, 1, device=device))
    s = torch.cat([s_min * kappa, s_mid, s_min], dim=-1)
    M = torch.bmm(U * s.unsqueeze(1), V.transpose(-1, -2))
    M_inv = torch.linalg.inv(M)

    omega_true = torch.randn(B, T, 3, device=device) * 0.35
    bias = (2.0 * torch.rand(B, 1, 3, device=device) - 1.0) * bias_mag if bias_mag > 0 else 0.0
    noise = gyro_noise * torch.randn_like(omega_true) if gyro_noise > 0 else 0.0
    omega_obs = omega_true + bias + noise

    u = torch.zeros(B, T, 3, device=device)
    y_body = torch.zeros(B, T, 3, device=device)
    R_true = torch.zeros(B, T, 3, 3, device=device)
    cur_u = torch.randn(B, 3, device=device)
    sn = math.sqrt(1.0 - rho * rho)
    R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()

    for t in range(T):
        R = torch.bmm(R, torch.matrix_exp(hat_so3(omega_true[:, t])))
        R_true[:, t] = R
        cur_u = rho * cur_u + sn * torch.randn(B, 3, device=device)
        u[:, t] = cur_u
        y_world = torch.bmm(M, cur_u.unsqueeze(-1)).squeeze(-1)
        y_body[:, t] = torch.bmm(R.transpose(-1, -2), y_world.unsqueeze(-1)).squeeze(-1)

    yq_world = torch.randn(B, 3, device=device)
    yq_body = torch.bmm(R.transpose(-1, -2), yq_world.unsqueeze(-1)).squeeze(-1)
    u_tgt = torch.bmm(M_inv, yq_world.unsqueeze(-1)).squeeze(-1)
    return u, y_body, omega_obs, yq_body, u_tgt, R_true


class ExactFrameReference(nn.Module):
    """Exact-frame reference (receives noise-free R_true directly; NOT a noisy-gyro baseline)."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=0.98, init_eps=0.05)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body, R_true):
        B, T, _ = u.shape
        y_canon = torch.matmul(R_true, y_body.unsqueeze(-1)).squeeze(-1)
        yq_canon = torch.bmm(R_true[:, -1], yq_body.unsqueeze(-1)).squeeze(-1)
        k = self.k_net(y_canon); v = self.v_net(u)
        q_seq = self.q_net(yq_canon).unsqueeze(1).expand(B, T, -1)
        r, _, _ = self.mem(k, v, q_seq)
        return self.out(r[:, -1])


class OpenLoopGaugeMetric(nn.Module):
    """Open-loop GaugeCovariantMetricMemory (#87C): one-way G_t -> (S_t, P_t), no feedback."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.conn_net = nn.Linear(3, 3, bias=False)
        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=0.98, init_eps=0.05)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body, R_true=None):
        B, T, _ = u.shape
        G = torch.matrix_exp(hat_so3(self.conn_net(omega)))
        step = 1
        while step < T:
            G = torch.cat([G[:, :step], torch.matmul(G[:, :-step], G[:, step:])], dim=1)
            step *= 2
        y_canon = torch.matmul(G, y_body.unsqueeze(-1)).squeeze(-1)
        yq_canon = torch.bmm(G[:, -1], yq_body.unsqueeze(-1)).squeeze(-1)
        k = self.k_net(y_canon); v = self.v_net(u)
        q_seq = self.q_net(yq_canon).unsqueeze(1).expand(B, T, -1)
        r, _, _ = self.mem(k, v, q_seq)
        return self.out(r[:, -1])


class ClosedLoopObserverGaugeMetric(nn.Module):
    """
    TWO-WAY CLOSED-LOOP OBSERVER ON SO(3) + PriorDampedMetricMatrix2D (+2 learned gains K_P, K_I):
      - Integrates G_t^- = G_{t-1} exp(hat(conn(omega_t) - b_hat_{t-1}))
      - Uses an internal zero-param 3x3 forward PriorDampedMetric update (F_t, P_fwd_t) predicting
        y_hat_world = F_{t-1} u_t and exact uncertainty u_t^T P_fwd_{t-1} u_t.
      - Computes uncertainty-gated Mahony Lie-algebra torque e_rot = normalize(y_body) x normalize(G_t^-^T y_hat_world)
      - Feeds e_rot BACK into G_t (proportional correction K_P) and b_hat (integral bias cancellation K_I)!
      - Then feeds corrected canonical y_canon = G_t y_body into PriorDampedMetricMatrix2D!
    """
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.conn_net = nn.Linear(3, 3, bias=False)
        # Initialize conn_net near identity so SO(3) feedback sign starts aligned
        nn.init.eye_(self.conn_net.weight)
        self.kp_raw = nn.Parameter(torch.tensor(0.0))   # softplus -> ~0.69
        self.ki_raw = nn.Parameter(torch.tensor(-1.5))  # softplus -> ~0.20

        self.k_net = nn.Linear(3, d_k)
        self.q_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.mem = PriorDampedMetricMatrix2D(d_k=d_k, d_v=d_v, init_lam=0.98, init_eps=0.05)
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y_body, omega, yq_body, R_true=None):
        B, T, _ = u.shape
        device, dtype = u.device, u.dtype
        kp = F.softplus(self.kp_raw).clamp_max(1.5)
        ki = F.softplus(self.ki_raw).clamp_max(0.8)

        G = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, 3, 3).clone()
        b_hat = torch.zeros(B, 3, device=device, dtype=dtype)

        # Internal zero-learned-param 3x3 forward metric memory (u -> y_world) for closed-loop torque feedback
        lam_f = 0.96
        P0_f = (torch.eye(3, device=device, dtype=dtype) * 20.0).unsqueeze(0)
        P_f = P0_f.expand(B, 3, 3).clone()
        F_mat = torch.zeros(B, 3, 3, device=device, dtype=dtype)

        w_raw = self.conn_net(omega)  # (B, T, 3)
        y_canons = []

        for t in range(T):
            ut = u[:, t]
            ybt = y_body[:, t]

            # 1. Predict frame using bias-corrected gyro
            G_pred = torch.bmm(G, torch.matrix_exp(hat_so3(w_raw[:, t] - b_hat)))

            # 2. Top-down prediction from forward metric memory + uncertainty gate
            y_hat_w = torch.bmm(F_mat, ut.unsqueeze(-1)).squeeze(-1)
            Pu = torch.bmm(P_f, ut.unsqueeze(-1)).squeeze(-1)
            uPu = (ut * Pu).sum(dim=-1, keepdim=True).clamp_min(0.0)
            # Confidence weight: ~0 during initial tool identification, -> 1 once tool is known!
            y_hat_norm = y_hat_w.norm(dim=-1, keepdim=True)
            conf = (1.0 / (1.0 + uPu)) * (y_hat_norm > 0.15).to(dtype)

            # 3. Lie-algebra cross-product rotational innovation in body frame
            y_hat_b = torch.bmm(G_pred.transpose(-1, -2), y_hat_w.unsqueeze(-1)).squeeze(-1)
            e_rot = torch.linalg.cross(
                F.normalize(ybt, dim=-1, eps=1e-5),
                F.normalize(y_hat_b, dim=-1, eps=1e-5),
                dim=-1,
            )

            # 4. Closed-loop PI correction on SO(3) + gyro bias integrator!
            G = torch.bmm(G_pred, torch.matrix_exp(hat_so3(conf * kp * e_rot)))
            b_hat = b_hat - conf * ki * e_rot

            # 5. Canonicalize observation with corrected frame & update forward model (F_mat, P_f)
            yc = torch.bmm(G, ybt.unsqueeze(-1)).squeeze(-1)
            y_canons.append(yc)

            g_f = Pu / (lam_f + uPu)
            F_mat = F_mat + (yc - y_hat_w).unsqueeze(-1) * g_f.unsqueeze(-2)
            P_f = lam_f * (P_f - g_f.unsqueeze(-1) * Pu.unsqueeze(-2)) + (1.0 - lam_f) * P0_f
            P_f = 0.5 * (P_f + P_f.transpose(-1, -2))

        y_canon_seq = torch.stack(y_canons, dim=1)
        yq_canon = torch.bmm(G, yq_body.unsqueeze(-1)).squeeze(-1)

        k = self.k_net(y_canon_seq); v = self.v_net(u)
        q_seq = self.q_net(yq_canon).unsqueeze(1).expand(B, T, -1)
        r, _, _ = self.mem(k, v, q_seq)
        return self.out(r[:, -1])


def fmt_seeds(vals):
    return f"{np.mean(vals):5.1f}+/-{np.std(vals):4.1f}% {[round(x,1) for x in vals]}"


def main():
    t0 = time.perf_counter()
    print("=" * 106)
    print("#87D — CLOSED-LOOP SO(3) OBSERVER vs OPEN-LOOP GAUGE-COVARIANT METRIC MEMORY (Gyro Noise & Bias Audit)")
    print("       3 seeds, n=512, trained T=16 (light noise=0.03, light bias=0.03); full per-seed mean +/- std")
    print("=" * 106)

    specs = [
        ("Exact-Frame Reference (noise-free R_t)", lambda: ExactFrameReference(12, 8), True),
        ("Open-Loop GaugeCovariantMetric (166p)", lambda: OpenLoopGaugeMetric(12, 8), False),
        ("Closed-Loop ObserverGaugeMetric (168p)", lambda: ClosedLoopObserverGaugeMetric(12, 8), False),
    ]

    eval_cfgs = [
        ("Clean 1x (T=16)", 16, 0.0, 0.0),
        ("Clean 4x (T=64)", 64, 0.0, 0.0),
        ("Noise 0.05 1x (T=16)", 16, 0.05, 0.0),
        ("Noise 0.05 4x (T=64)", 64, 0.05, 0.0),
        ("Bias 0.08 1x (T=16)", 16, 0.0, 0.08),
        ("Bias 0.08 4x (T=64)", 64, 0.0, 0.08),
        ("Noise+Bias 4x (T=64)", 64, 0.05, 0.08),
    ]

    for name, ctor, needs_R in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        results = {cfg[0]: [] for cfg in eval_cfgs}
        kps, kis = [], []
        for s in (0, 1, 2):
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=6e-3)
            for _ in range(450):
                u, yb, om, yqb, ut, Rt = sample_rotating_gl3_bias(128, 16, rho=0.88, gyro_noise=0.03, bias_mag=0.03)
                pred = m(u, yb, om, yqb, Rt) if needs_R else m(u, yb, om, yqb)
                loss = F.mse_loss(pred, ut)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if hasattr(m, "kp_raw"):
                kps.append(float(F.softplus(m.kp_raw).clamp_max(1.5)))
                kis.append(float(F.softplus(m.ki_raw).clamp_max(0.8)))
            m.eval()
            with torch.no_grad():
                for tag, T, gn, bm in eval_cfgs:
                    torch.manual_seed(9500 + T + int(gn * 1000) + int(bm * 10000))
                    u, yb, om, yqb, ut, Rt = sample_rotating_gl3_bias(512, T, rho=0.88, gyro_noise=gn, bias_mag=bm)
                    pred = m(u, yb, om, yqb, Rt) if needs_R else m(u, yb, om, yqb)
                    rel = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    results[tag].append(float((rel < 0.15).float().mean()) * 100.0)

        print(f"\n--- {name} ({n_p}p) ---")
        if kps:
            print(f"  Learned PI gains: K_P = {np.mean(kps):.3f} +/- {np.std(kps):.3f} | K_I = {np.mean(kis):.3f} +/- {np.std(kis):.3f}")
        for tag, _, _, _ in eval_cfgs:
            print(f"  {tag:24s}: {fmt_seeds(results[tag])}")

    print(f"\n#87D completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

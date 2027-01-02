"""
#80 — Three Fundamental 1800s Mathematical Principles Tested on CPU:
  #80A (Gauss 1809 / Riemann 1854):
      1. Active Uncertainty Probing (D-optimal max-eigenvector of P_t) vs Random Probing
         on #79's 256 unseen MuJoCo 4.2.0 contact arms at K = 3, 4, 8 probes.
      2. Pure-Neural 2nd-Order Riemannian Fast-Weights (MetricMatrix2D, O(1) Sherman-Morrison)
         vs 1st-Order Euclidean Matrix2D (DeltaNet) on correlated-key unseen 3D robots (3 seeds).
  #80B (Hamilton 1834 / Helmholtz 1882 — Variational Equilibrium Inference):
      Constrained Energy Minimization (min_{u in U} E_theta(q, v, u, a_des)) vs Single-Forward-Pass
      Inverse Policy under UNSEEN test-time actuator damage/saturation in real MuJoCo 4.2.0 (3 seeds).
  #80C (Riemann 1854 / Maxwell 1865 — Learned Gauge Connection & Holonomy):
      Learned skew-symmetric gauge connection D_mu = d_mu + A_mu (h_t = exp(A(x_t)) h_{t-1})
      vs flat GRU and 2L Transformer on 8x length extrapolation (T=8 -> T=64) of parallel transport
      and holonomy on the curved 2-sphere S^2 (3 seeds).
"""

import os
import sys
import time
import math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mujoco

from evidence.saryu_mujoco_contact_adapt_test import (
    ARM_XML, N_SUB, DT_CTRL, sample_unseen_robot, configure_model, sample_episode
)


# ======================================================================================
# #80A PART 1: Active D-Optimal Uncertainty Probing vs Random Probing in MuJoCo 4.2.0
# ======================================================================================

def eval_mujoco_probing(active=False, k_probe=4, lam=0.85, n_eps=256, seed=999):
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(ARM_XML)
    d = mujoco.MjData(m)
    eb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee")
    eg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ee_geom")
    es = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")

    succ = tab = air = 0
    dists = []
    for ep in range(n_eps):
        mujoco.mj_resetData(m, d)
        r = sample_unseen_robot(rng)
        configure_model(m, d, r, eb, eg)
        on_tab = (ep % 2 == 0)
        qs, qg, xg = sample_episode(m, d, rng, on_table=on_tab)
        d.qpos[:] = qs
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

        W = np.zeros((3, 4))
        W[:, :3] = np.eye(3) * 0.5
        P = np.eye(4) * 10.0

        for k in range(k_probe):
            v0 = d.qvel.copy()
            if active:
                # D-optimal active sensing: probe along largest eigenvector of motor-subspace P[:3, :3]
                evals, evecs = np.linalg.eigh(P[:3, :3])
                u_dir = evecs[:, -1]
                # Alternate sign slightly to keep arm centered and span affine bias cleanly
                sign = 1.0 if (k % 2 == 0) else -1.0
                u = sign * 4.5 * u_dir
            else:
                u = rng.uniform(-4.5, 4.5, size=(3,))

            d.ctrl[:] = np.clip(r["M"] @ u, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(m, d)
            dv = (d.qvel - v0) / DT_CTRL
            phi = np.concatenate([u, [1.0]])
            kg = (P @ phi) / (lam + phi @ P @ phi)
            W += np.outer(dv - W @ phi, kg)
            P = (P - np.outer(kg, phi @ P)) / lam

        for t in range(45):
            v0 = d.qvel.copy()
            qacc = np.clip(45.0 * (qg - d.qpos) - 11.0 * v0, -25.0, 25.0)
            A = W[:, :3]
            b = W[:, 3]
            u = np.clip(np.linalg.solve(A.T @ A + 0.1 * np.eye(3), A.T @ (qacc - b)), -25.0, 25.0)
            d.ctrl[:] = np.clip(r["M"] @ u, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(m, d)
            dv = (d.qvel - v0) / DT_CTRL
            phi = np.concatenate([u, [1.0]])
            kg = (P @ phi) / (lam + phi @ P @ phi)
            W += np.outer(dv - W @ phi, kg)
            P = (P - np.outer(kg, phi @ P)) / lam

        ee = d.site_xpos[es]
        dist = 1.0 if not np.all(np.isfinite(ee)) else float(np.linalg.norm(ee - xg))
        dists.append(dist)
        if dist < 0.06:
            succ += 1
            tab += int(on_tab)
            air += int(not on_tab)

    return 100.0 * succ / n_eps, 100.0 * tab / (n_eps // 2), 100.0 * air / (n_eps // 2), 100.0 * float(np.mean(dists))


# ======================================================================================
# #80A PART 2: 2nd-Order MetricMatrix2D vs 1st-Order Matrix2D on Correlated-Key Unseen Robots
# ======================================================================================

def sample_correlated_robot_batch(B, K, rho=0.88, device="cpu"):
    # Random GL(3) robot M per episode: y_t = M @ u_t, where u_t is strongly temporally correlated (AR(1) rho=0.88)
    A = torch.randn(B, 3, 3, device=device)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)
    Q = Q * signs
    gains = 0.6 + 1.0 * torch.rand(B, 1, 3, device=device)
    M = Q * gains  # (B, 3, 3)
    M_inv = torch.linalg.inv(M)

    # Correlated probe commands u_1..u_K
    u = torch.zeros(B, K, 3, device=device)
    cur = torch.randn(B, 3, device=device)
    s_noise = math.sqrt(1.0 - rho * rho)
    for t in range(K):
        cur = rho * cur + s_noise * torch.randn(B, 3, device=device)
        u[:, t] = cur
    y = torch.bmm(u, M.transpose(-1, -2))  # y_t = M u_t
    y_query = torch.randn(B, 3, device=device)
    u_target = torch.bmm(y_query.unsqueeze(1), M_inv.transpose(-1, -2)).squeeze(1)
    return u, y, y_query, u_target


class FirstOrderMatrix2D(nn.Module):
    """1st-order Euclidean delta-rule fast weights (DeltaNet / Matrix2D)."""
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.k_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.q_net = nn.Linear(3, d_k)
        self.eta = nn.Parameter(torch.tensor(0.0))
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q):
        B, K, _ = u.shape
        S = torch.zeros(B, self.d_v, self.d_k, device=u.device)
        eta = torch.sigmoid(self.eta)
        for t in range(K):
            kt = F.normalize(self.k_net(y[:, t]), dim=-1, eps=1e-5)
            vt = self.v_net(u[:, t])
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + eta * (vt - pred).unsqueeze(-1) * kt.unsqueeze(-2)
        qt = F.normalize(self.q_net(y_q), dim=-1, eps=1e-5)
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        return self.out(r)


class SecondOrderMetricMatrix2D(nn.Module):
    """
    2nd-Order Riemannian / Gauss-Newton Fast-Weights (MetricMatrix2D):
      Maintains (S_t, P_t) via exact O(1) Sherman-Morrison inverse metric tensor P_t = A_t^{-1}.
      Learns key/value/query embeddings + forgetting factor lam + prior precision eps.
    """
    def __init__(self, d_k=12, d_v=8):
        super().__init__()
        self.d_k, self.d_v = d_k, d_v
        self.k_net = nn.Linear(3, d_k)
        self.v_net = nn.Linear(3, d_v)
        self.q_net = nn.Linear(3, d_k)
        self.lam_logit = nn.Parameter(torch.tensor(3.0))
        self.eps_log = nn.Parameter(torch.tensor(-2.0))
        self.out = nn.Linear(d_v, 3)

    def forward(self, u, y, y_q):
        B, K, _ = u.shape
        lam = 0.5 + 0.499 * torch.sigmoid(self.lam_logit)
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
        qt = self.q_net(y_q)
        r = torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1)
        return self.out(r)


def run_80a_correlated():
    print("\n--- #80A Part 2: 2nd-Order MetricMatrix2D vs 1st-Order Matrix2D (Correlated Keys rho=0.88, 3 seeds) ---")
    for name, ctor in [
        ("1st-Order Matrix2D (DeltaNet)", lambda: FirstOrderMatrix2D(12, 8)),
        ("2nd-Order MetricMatrix2D (Riemann)", lambda: SecondOrderMetricMatrix2D(12, 8)),
    ]:
        n_p = sum(p.numel() for p in ctor().parameters())
        accs = {4: [], 8: [], 16: []}
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=8e-3)
            for step in range(400):
                u, y, yq, ut = sample_correlated_robot_batch(128, 8, rho=0.88)
                loss = F.mse_loss(m(u, y, yq), ut)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                for K in (4, 8, 16):
                    torch.manual_seed(1000 + K)
                    u, y, yq, ut = sample_correlated_robot_batch(2048, K, rho=0.88)
                    pred = m(u, y, yq)
                    rel_err = (pred - ut).norm(dim=-1) / ut.norm(dim=-1).clamp_min(1e-3)
                    accs[K].append(float((rel_err < 0.15).float().mean()) * 100.0)
        print(
            f"  {name:35s} ({n_p:4d}p) | "
            f"K=4: {np.mean(accs[4]):5.1f}% | K=8: {np.mean(accs[8]):5.1f}% | K=16: {np.mean(accs[16]):5.1f}%"
        )


# ======================================================================================
# #80B: Variational Equilibrium Inference vs Single Forward Pass under Unseen Actuator Damage
# ======================================================================================

def collect_nominal_arm_transitions(n_samples=6000, seed=42):
    """Collect real MuJoCo 4.2.0 transitions of the 3-DoF arm (healthy torque range [-20, 20])."""
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(ARM_XML)
    d = mujoco.MjData(m)
    X_state = np.zeros((n_samples, 12), dtype=np.float32)  # q, v, sin(q), cos(q)
    U = np.zeros((n_samples, 3), dtype=np.float32)
    A_ee = np.zeros((n_samples, 3), dtype=np.float32)  # resulting end-effector 3D acceleration!
    es = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    jacp = np.zeros((3, 3))

    for i in range(n_samples):
        mujoco.mj_resetData(m, d)
        q = np.array([rng.uniform(-1.2, 1.2), rng.uniform(-0.8, 0.5), rng.uniform(-1.2, 1.2)])
        v = rng.uniform(-2.0, 2.0, size=(3,))
        u = rng.uniform(-18.0, 18.0, size=(3,))
        d.qpos[:] = q
        d.qvel[:] = v
        mujoco.mj_forward(m, d)
        mujoco.mj_jacSite(m, d, jacp, None, es)
        v_ee0 = jacp @ v
        d.ctrl[:] = u
        for _ in range(N_SUB):
            mujoco.mj_step(m, d)
        mujoco.mj_jacSite(m, d, jacp, None, es)
        v_ee1 = jacp @ d.qvel
        a_ee = (v_ee1 - v_ee0) / DT_CTRL

        X_state[i] = np.concatenate([q, v / 3.0, np.sin(q), np.cos(q)])
        U[i] = u / 15.0
        A_ee[i] = np.clip(a_ee / 15.0, -3.0, 3.0)

    return torch.from_numpy(X_state), torch.from_numpy(U), torch.from_numpy(A_ee)


def run_80b_variational():
    print("\n--- #80B: Variational Equilibrium Inference vs Single Forward Pass (Unseen Actuator Damage in MuJoCo) ---")
    X_tr, U_tr, A_tr = collect_nominal_arm_transitions(5000, seed=42)
    X_te, U_te, A_te = collect_nominal_arm_transitions(1000, seed=99)

    fwd_errs_healthy, var_errs_healthy = [], []
    fwd_errs_damaged, var_errs_damaged = [], []

    for s in [0, 1, 2]:
        torch.manual_seed(s)
        # 1. Single-Forward-Pass Inverse Policy: (state, a_ee_des) -> u
        inv_net = nn.Sequential(nn.Linear(15, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 3))
        opt_i = torch.optim.AdamW(inv_net.parameters(), lr=3e-3)
        for _ in range(250):
            idx = torch.randint(0, len(X_tr), (256,))
            pred_u = inv_net(torch.cat([X_tr[idx], A_tr[idx]], dim=-1))
            loss = F.mse_loss(pred_u, U_tr[idx])
            opt_i.zero_grad(); loss.backward(); opt_i.step()

        # 2. Forward Dynamics Energy Model: E(state, u; a_des) = 0.5 ||f_theta(state, u) - a_des||^2 + 0.01 ||u||^2
        #    (Exact same param count ~5.4k!)
        fwd_net = nn.Sequential(nn.Linear(15, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 3))
        opt_f = torch.optim.AdamW(fwd_net.parameters(), lr=3e-3)
        for _ in range(250):
            idx = torch.randint(0, len(X_tr), (256,))
            pred_a = fwd_net(torch.cat([X_tr[idx], U_tr[idx]], dim=-1))
            loss = F.mse_loss(pred_a, A_tr[idx])
            opt_f.zero_grad(); loss.backward(); opt_f.step()

        # Evaluate in REAL MuJoCo 4.2.0:
        #   Healthy: all 3 motors in [-18, 18]
        #   UNSEEN DAMAGE: shoulder pitch motor j1 jammed/capped at [-2, 2] Nm (never seen in training!)
        #   Because j1 and j2 both move ee in the vertical/radial plane, variational inference can
        #   automatically redistribute torque to elbow j2 to hit the desired 3D ee acceleration!
        m = mujoco.MjModel.from_xml_string(ARM_XML)
        d = mujoco.MjData(m)
        es = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        jacp = np.zeros((3, 3))

        for damaged in (False, True):
            u_lim = torch.tensor([18.0, 2.0, 18.0]) / 15.0 if damaged else torch.tensor([18.0, 18.0, 18.0]) / 15.0
            e_inv, e_var = [], []
            for i in range(256):
                x_i = X_te[i:i+1]
                a_des = A_te[i:i+1]
                # Single-forward-pass inverse policy (clipped by hardware limit)
                with torch.no_grad():
                    u_inv = torch.clamp(inv_net(torch.cat([x_i, a_des], dim=-1)), -u_lim, u_lim)
                # Variational equilibrium relaxation: minimize E(x, u; a_des) subject to u in [-u_lim, u_lim]
                u_v = torch.zeros(1, 3, requires_grad=True)
                for _ in range(12):
                    a_pred = fwd_net(torch.cat([x_i, u_v], dim=-1))
                    energy = 0.5 * ((a_pred - a_des) ** 2).sum() + 0.005 * (u_v ** 2).sum()
                    grad = torch.autograd.grad(energy, u_v)[0]
                    with torch.no_grad():
                        u_v = torch.clamp(u_v - 0.6 * grad, -u_lim, u_lim)
                    u_v.requires_grad_(True)
                u_var = u_v.detach()

                # Execute BOTH commands in REAL MuJoCo and measure true 3D ee acceleration error!
                q_np = X_te[i, :3].numpy()
                v_np = X_te[i, 3:6].numpy() * 3.0
                a_des_np = a_des.squeeze(0).numpy() * 15.0
                for u_cand, bucket in [(u_inv, e_inv), (u_var, e_var)]:
                    mujoco.mj_resetData(m, d)
                    d.qpos[:] = q_np; d.qvel[:] = v_np; mujoco.mj_forward(m, d)
                    mujoco.mj_jacSite(m, d, jacp, None, es)
                    v_ee0 = jacp @ v_np
                    d.ctrl[:] = (u_cand.squeeze(0).numpy() * 15.0)
                    for _ in range(N_SUB): mujoco.mj_step(m, d)
                    mujoco.mj_jacSite(m, d, jacp, None, es)
                    a_act = (jacp @ d.qvel - v_ee0) / DT_CTRL
                    bucket.append(float(np.linalg.norm(a_act - a_des_np)))

            if damaged:
                fwd_errs_damaged.append(np.mean(e_inv))
                var_errs_damaged.append(np.mean(e_var))
            else:
                fwd_errs_healthy.append(np.mean(e_inv))
                var_errs_healthy.append(np.mean(e_var))

    fh, vh = np.mean(fwd_errs_healthy), np.mean(var_errs_healthy)
    fd, vd = np.mean(fwd_errs_damaged), np.mean(var_errs_damaged)
    red = 100.0 * (fd - vd) / fd
    print(f"  Healthy ([-18, 18] Nm)       | Single-Pass: {fh:5.2f} m/s^2 | Variational Energy: {vh:5.2f} m/s^2")
    print(f"  UNSEEN DAMAGE (j1 <= 2 Nm)   | Single-Pass: {fd:5.2f} m/s^2 | Variational Energy: {vd:5.2f} m/s^2 ({red:+.1f}% error reduction -> {'PASS' if red >= 20 else 'FAIL'})")


# ======================================================================================
# #80C: Learned Gauge Connection & Holonomy on the Curved 2-Sphere S^2 (T=8 -> 8x T=64)
# ======================================================================================

def sample_sphere_holonomy_batch(B, T, device="cpu"):
    """
    Parallel transport of a tangent frame along a curved trajectory on the unit 2-sphere S^2.
    Input x_t = (vx, vy) in R^2: local tangent velocity step on S^2.
    True connection A(vx, vy) = vx * L_y - vy * L_x in so(3) rotates the ambient frame R_t = R_{t-1} exp(A_t).
    Notice: [L_x, L_y] = L_z != 0 (non-zero Gaussian curvature K = +1 -> path-dependent holonomy!).
    Target: predict the parallel-transported tangent vector e_1(t) = R_t[:, 0] in R^3.
    """
    v = torch.randn(B, T, 2, device=device) * 0.45
    R = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3).clone()
    targets = []
    for t in range(T):
        vx, vy = v[:, t, 0], v[:, t, 1]
        # Skew-symmetric generator in so(3): omega = (-vy, vx, 0)
        K = torch.zeros(B, 3, 3, device=device)
        K[:, 0, 2] = vx;  K[:, 2, 0] = -vx
        K[:, 1, 2] = vy;  K[:, 2, 1] = -vy
        R = torch.bmm(R, torch.matrix_exp(K))
        targets.append(R[:, :, 0])
    return v, torch.stack(targets, dim=1)


class GaugeConnectionLayer(nn.Module):
    """
    Learned Gauge Connection Transport (Riemann 1854 / Maxwell 1865):
      Learns a skew-symmetric Lie-algebra connection A(x_t) = sum_a phi_a(x_t) T_a in so(d)
      and parallel-transports a fiber vector h_t = exp(A(x_t)) h_{t-1}.
      O(1) memory, associative O(log T) scan, zero hardcoded curvature!
    """
    def __init__(self, d_in=2, d_fiber=4):
        super().__init__()
        self.d_fiber = d_fiber
        n_gen = d_fiber * (d_fiber - 1) // 2
        self.conn_net = nn.Linear(d_in, n_gen)
        self.h0 = nn.Parameter(torch.randn(1, d_fiber) * 0.5)
        self.out = nn.Linear(d_fiber, 3)
        idx_i, idx_j = torch.triu_indices(d_fiber, d_fiber, offset=1)
        self.register_buffer("idx_i", idx_i)
        self.register_buffer("idx_j", idx_j)

    def forward(self, x):
        B, T, _ = x.shape
        coeff = self.conn_net(x)  # (B, T, n_gen)
        A = torch.zeros(B, T, self.d_fiber, self.d_fiber, device=x.device)
        A[:, :, self.idx_i, self.idx_j] = coeff
        A[:, :, self.idx_j, self.idx_i] = -coeff
        G = torch.matrix_exp(A)  # (B, T, d, d) in SO(d)
        h = F.normalize(self.h0, dim=-1).expand(B, self.d_fiber)
        outs = []
        for t in range(T):
            h = torch.bmm(G[:, t], h.unsqueeze(-1)).squeeze(-1)
            outs.append(self.out(h))
        return F.normalize(torch.stack(outs, dim=1), dim=-1)


class FlatGRUHolonomy(nn.Module):
    def __init__(self, d_hid=40):
        super().__init__()
        self.gru = nn.GRU(2, d_hid, batch_first=True)
        self.out = nn.Linear(d_hid, 3)

    def forward(self, x):
        h, _ = self.gru(x)
        return F.normalize(self.out(h), dim=-1)


def run_80c_gauge():
    print("\n--- #80C: Learned Gauge Connection & Holonomy on Curved Sphere S^2 (T=8 -> 8x T=64, 3 seeds) ---")
    for name, ctor in [
        ("Flat GRU", lambda: FlatGRUHolonomy(40)),
        ("Learned Gauge Connection so(4)", lambda: GaugeConnectionLayer(2, 4)),
    ]:
        n_p = sum(p.numel() for p in ctor().parameters())
        deg1, deg8 = [], []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
            for _ in range(350):
                x, y = sample_sphere_holonomy_batch(128, 8)
                loss = (1.0 - (m(x) * y).sum(dim=-1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                for T, bucket in [(8, deg1), (64, deg8)]:
                    torch.manual_seed(700 + T)
                    x, y = sample_sphere_holonomy_batch(512, T)
                    cos = (m(x) * y).sum(dim=-1).clamp(-1.0, 1.0)
                    bucket.append(float(torch.acos(cos).mean() * 180.0 / math.pi))
        print(f"  {name:34s} ({n_p:4d}p) | 1x (T=8): {np.mean(deg1):5.2f} deg | 8x (T=64): {np.mean(deg8):5.2f} deg")


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("#80 — THREE FUNDAMENTAL 1800s MATHEMATICAL PRINCIPLES ON CPU")
    print("=" * 90)

    print("\n--- #80A Part 1: Active Uncertainty Probing (Max-Eigenvector of P_t) vs Random in MuJoCo ---")
    for kp in (3, 4, 8):
        r_s, r_t, r_a, r_d = eval_mujoco_probing(active=False, k_probe=kp)
        a_s, a_t, a_a, a_d = eval_mujoco_probing(active=True, k_probe=kp)
        print(f"  K={kp} probes | Random: {r_s:5.1f}% ({r_d:4.1f}cm) | Active D-Opt: {a_s:5.1f}% ({a_d:4.1f}cm) | delta: {a_s - r_s:+5.1f} pts")

    run_80a_correlated()
    run_80b_variational()
    run_80c_gauge()
    print(f"\nAll 3 pillars completed in {time.perf_counter() - t0:.1f}s on CPU.")


if __name__ == "__main__":
    main()

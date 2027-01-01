"""
#79B — Hybrid Physics (Classical Affine RLS) + Tiny Neural Residual in Real MuJoCo 4.2.0
       Comparing Standard GRU, CliffordNet (u*v = u.v + u^v, arXiv:2601.06793),
       Saryu Settled (Tiny GRU + Matrix2D), and Saryu-Clifford.

Motivation from #79:
  In #79, pure-neural Saryu (7.2k) beat GRU (0.3%) and 2L Transformer (0.0%) decisively
  (16.8% vs 0.3%/0.0%), but lost to Classical Linear RLS (34.0%) because exact 3x3 matrix
  inversion in GL(3) beats latent Hebbian inversion. Conversely, Classical Affine RLS ([u, 1])
  hits 42.6% (53.9% table, 31.2% air) vs Oracle 83.6% (68.0% table, 99.2% air) because RLS
  cannot model nonlinear state-dependent gravity g(q,m), inertia H(q,m), Coriolis, or Coulomb
  contact friction.

Geometric Decomposition (#79B):
  Every model shares the exact same Classical Affine RLS ([u, 1]) front-end:
      dv_obs ~ A_est @ u + b_est
  The neural residual module operates strictly in the CANONICAL JOINT FRAME (invariant to the
  unseen GL(3) motor wiring M!) and predicts virtual acceleration compensation dq_res in R^3:
      u_cmd = (A_est^T A_est + lam I)^-1 A_est^T (qacc_des - b_est + dq_res)
  At dq_res = 0, every model reduces exactly to Classical Affine RLS (42.6%).

Pre-registered bars (Live Closed-Loop MuJoCo 4.2.0, 256 unseen robots, 3 seeds, zero test grads):
  Bar 1: Best Hybrid (RLS + Neural Residual) beats Classical Affine RLS (42.6%) by >= +20 pts (>= 62.6%).
  Bar 2: Direct apples-to-apples comparison of matched ~5.5k-param residual architectures:
         Standard GRU vs CliffordNet (u.v + u^v, No-FFN) vs Saryu (GRU+Mat2D) vs Saryu-Clifford.
"""

import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mujoco

from evidence.saryu_mujoco_contact_adapt_test import (
    ARM_XML,
    N_SUB,
    DT_CTRL,
    A_SCALE,
    sample_unseen_robot,
    configure_model,
    sample_episode,
)


def rls_step(W, P, u, dv, lam=0.95):
    phi = np.concatenate([u, [1.0]])
    err = dv - W @ phi
    kg = (P @ phi) / (lam + phi @ P @ phi)
    W_new = W + np.outer(err, kg)
    P_new = (P - np.outer(kg, phi @ P)) / lam
    return W_new, P_new, err


def rls_invert(W, rhs, ridge=0.1):
    A = W[:, :3]
    return np.linalg.solve(A.T @ A + ridge * np.eye(3), A.T @ rhs)


def build_res_trans_feat(q_prev, v_prev, dv_obs, rls_err, b_est, contact_flag, ee_z):
    # Canonical joint-frame transition features (dim = 20), invariant to unseen motor wiring M!
    return np.concatenate([
        q_prev,
        v_prev / 5.0,
        np.sin(q_prev),
        np.cos(q_prev),
        np.clip(dv_obs / A_SCALE, -3.0, 3.0),
        np.clip(rls_err / A_SCALE, -3.0, 3.0),
        [float(contact_flag), float(ee_z)],
    ]).astype(np.float32)


def build_res_query_feat(q_now, v_now, qacc_des, b_est, contact_flag, ee_z):
    # Canonical joint-frame query features (dim = 20)
    return np.concatenate([
        q_now,
        v_now / 5.0,
        np.sin(q_now),
        np.cos(q_now),
        np.clip(qacc_des / A_SCALE, -3.0, 3.0),
        np.clip(b_est / A_SCALE, -3.0, 3.0),
        [float(contact_flag), float(ee_z)],
    ]).astype(np.float32)


def collect_rls_residual_dataset(n_eps=1536, seq_len=28, k_probe=8, seed=101):
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(ARM_XML)
    data = mujoco.MjData(model)
    ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee")
    ee_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ee_geom")
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    M_full = np.zeros((3, 3))

    X_trans = np.zeros((n_eps, seq_len, 20), dtype=np.float32)
    X_query = np.zeros((n_eps, seq_len, 20), dtype=np.float32)
    Y_res = np.zeros((n_eps, seq_len, 3), dtype=np.float32)
    Mask = np.zeros((n_eps, seq_len), dtype=np.float32)

    for ep in range(n_eps):
        mujoco.mj_resetData(model, data)
        robot = sample_unseen_robot(rng)
        configure_model(model, data, robot, ee_body_id, ee_geom_id)
        on_table = (ep % 2 == 0)
        q_start, q_goal, _ = sample_episode(model, data, rng, on_table=on_table)
        data.qpos[:] = q_start
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        W = np.zeros((3, 4))
        W[:, :3] = np.eye(3) * 0.5
        P = np.eye(4) * 10.0

        q_prev = data.qpos.copy()
        v_prev = data.qvel.copy()
        dv_prev = np.zeros(3)
        rls_err_prev = np.zeros(3)
        con_prev = 1.0 if data.ncon > 0 else 0.0
        eez_prev = float(data.site_xpos[ee_site_id][2])

        for t in range(seq_len):
            X_trans[ep, t] = build_res_trans_feat(q_prev, v_prev, dv_prev, rls_err_prev, W[:, 3], con_prev, eez_prev)

            q_now = data.qpos.copy()
            v_now = data.qvel.copy()
            con_now = 1.0 if data.ncon > 0 else 0.0
            eez_now = float(data.site_xpos[ee_site_id][2])
            qacc_des = np.clip(45.0 * (q_goal - q_now) - 11.0 * v_now, -25.0, 25.0)

            mujoco.mj_fullM(model, data, M_full)
            tau_oracle = M_full @ qacc_des + data.qfrc_bias + model.dof_damping * v_now
            u_oracle = np.clip(robot["M_inv"] @ tau_oracle, -25.0, 25.0)

            # Target canonical joint-frame residual: A_est @ u_oracle - (qacc_des - b_est)
            A_est = W[:, :3]
            b_est = W[:, 3]
            dq_res_target = np.clip((A_est @ u_oracle) - (qacc_des - b_est), -35.0, 35.0)

            X_query[ep, t] = build_res_query_feat(q_now, v_now, qacc_des, b_est, con_now, eez_now)
            Y_res[ep, t] = (dq_res_target / A_SCALE).astype(np.float32)

            if t < k_probe:
                u_exec = rng.uniform(-4.5, 4.5, size=(3,))
                Mask[ep, t] = 0.0
            else:
                # Mix oracle + affine-RLS rollout so residual network sees realistic RLS trajectories!
                u_rls = np.clip(rls_invert(W, qacc_des - b_est), -25.0, 25.0)
                alpha = 0.7 if (ep % 3 != 0) else 0.35
                u_exec = np.clip(alpha * u_oracle + (1.0 - alpha) * u_rls + rng.normal(0.0, 1.0, size=(3,)), -25.0, 25.0)
                Mask[ep, t] = 1.0

            data.ctrl[:] = np.clip(robot["M"] @ u_exec, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(model, data)

            dv_prev = (data.qvel - v_now) / DT_CTRL
            W, P, rls_err_prev = rls_step(W, P, u_exec, dv_prev)
            q_prev, v_prev = q_now, v_now
            con_prev = 1.0 if data.ncon > 0 else 0.0
            eez_prev = float(data.site_xpos[ee_site_id][2])

    return (
        torch.from_numpy(X_trans),
        torch.from_numpy(X_query),
        torch.from_numpy(Y_res),
        torch.from_numpy(Mask),
    )


# ---------------------------------------------------------------------------
# CliffordNet Sparse Rolled Geometric Product Layer (arXiv:2601.06793)
#   uv = (u . v) + (u ^ v)  via O(d) shifted inner + wedge interaction, NO FFN!
# ---------------------------------------------------------------------------

class CliffordGeoBlock(nn.Module):
    """
    CliffordNet-style No-FFN geometric interaction block:
      Given u = W_u(x), v = W_v(x) in R^d:
        - Symmetric inner product channel:  u * v  (coherence)
        - Antisymmetric wedge product channel (rolled by shifts s in shifts):
              u * roll(v, s) - roll(u, s) * v      (bivector orientation / cross-coupling)
      Projected back with a single linear map + LayerNorm (zero MLP/FFN!).
    """
    def __init__(self, d_in, d_out, shifts=(1, 2)):
        super().__init__()
        self.shifts = shifts
        self.norm = nn.LayerNorm(d_in)
        self.proj_u = nn.Linear(d_in, d_out)
        self.proj_v = nn.Linear(d_in, d_out)
        self.out_proj = nn.Linear(d_out * (1 + len(shifts)), d_out)

    def forward(self, x):
        h = self.norm(x)
        u = self.proj_u(h)
        v = self.proj_v(h)
        # Symmetric inner product (elementwise coherence)
        feats = [u * v]
        # Antisymmetric exterior wedge product across rolled shifts
        for s in self.shifts:
            wedge = u * torch.roll(v, shifts=s, dims=-1) - torch.roll(u, shifts=s, dims=-1) * v
            feats.append(wedge)
        return self.out_proj(torch.cat(feats, dim=-1))


# ---------------------------------------------------------------------------
# 4 Matched (~5.5k param) Residual Models on Top of Exact Affine RLS
# ---------------------------------------------------------------------------

class ResidualGRU(nn.Module):
    """Standard GRU + MLP residual baseline (~5.8k params)."""
    def __init__(self, d_trans=20, d_query=20, d_hid=32):
        super().__init__()
        self.gru = nn.GRU(d_trans, d_hid, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(d_hid + d_query, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def init_state(self, B=1):
        return torch.zeros(1, B, self.gru.hidden_size)

    def step(self, xt, xq, state):
        out, state = self.gru(xt.unsqueeze(1), state)
        return self.head(torch.cat([out.squeeze(1), xq], dim=-1)), state

    def forward(self, x_trans, x_query):
        h, _ = self.gru(x_trans)
        return self.head(torch.cat([h, x_query], dim=-1))


class ResidualCliffordGRU(nn.Module):
    """CliffordNet (No-FFN Geometric Product u.v + u^v) + GRU (~5.8k params)."""
    def __init__(self, d_trans=20, d_query=20, d_hid=24):
        super().__init__()
        self.gru = nn.GRU(d_trans, d_hid, batch_first=True)
        self.cliff = CliffordGeoBlock(d_hid + d_query, 24, shifts=(1, 2))
        self.out = nn.Linear(24, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def init_state(self, B=1):
        return torch.zeros(1, B, self.gru.hidden_size)

    def step(self, xt, xq, state):
        out, state = self.gru(xt.unsqueeze(1), state)
        z = self.cliff(torch.cat([out.squeeze(1), xq], dim=-1))
        return self.out(z), state

    def forward(self, x_trans, x_query):
        h, _ = self.gru(x_trans)
        z = self.cliff(torch.cat([h, x_query], dim=-1))
        return self.out(z)


class ResidualSaryu(nn.Module):
    """Settled Saryu Stack: Tiny GRU + Matrix2D Fast-Weights (~5.8k params, O(1) memory)."""
    def __init__(self, d_trans=20, d_query=20, d_k=10, d_v=8, d_gru=22):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.d_gru = d_gru
        self.k_net = nn.Sequential(nn.Linear(d_trans, 20), nn.Tanh(), nn.Linear(20, d_k))
        self.v_net = nn.Linear(d_trans, d_v)
        self.q_net = nn.Sequential(nn.Linear(d_query, 20), nn.Tanh(), nn.Linear(20, d_k))
        self.eta_net = nn.Linear(d_trans, 1)
        self.decay_logit = nn.Parameter(torch.tensor(3.5))
        self.gru = nn.GRUCell(d_trans + d_v, d_gru)
        self.head = nn.Sequential(
            nn.Linear(d_v + d_gru + d_query, 28),
            nn.GELU(),
            nn.Linear(28, 3),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def init_state(self, B=1):
        return (torch.zeros(B, self.d_v, self.d_k), torch.zeros(B, self.d_gru))

    def step(self, xt, xq, state):
        S, h = state
        has_obs = (xt[:, 12:18].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        k = F.normalize(self.k_net(xt), dim=-1, eps=1e-5)
        v = self.v_net(xt)
        eta = torch.sigmoid(self.eta_net(xt)) * has_obs
        decay = torch.sigmoid(self.decay_logit)
        pred_v = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
        err = (v - pred_v) * has_obs
        eff_decay = 1.0 - has_obs * (1.0 - decay)
        S = eff_decay.unsqueeze(-1) * S + (eta * err).unsqueeze(-1) * k.unsqueeze(-2)
        h = self.gru(torch.cat([xt, err], dim=-1), h)
        q = F.normalize(self.q_net(xq), dim=-1, eps=1e-5)
        r = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1)
        return self.head(torch.cat([r, h, xq], dim=-1)), (S, h)

    def forward(self, x_trans, x_query):
        B, T, _ = x_trans.shape
        S, h = self.init_state(B)
        S, h = S.to(x_trans.device), h.to(x_trans.device)
        outs = []
        for t in range(T):
            u, (S, h) = self.step(x_trans[:, t], x_query[:, t], (S, h))
            outs.append(u)
        return torch.stack(outs, dim=1)


class ResidualSaryuClifford(nn.Module):
    """Saryu-Clifford: Tiny GRU + Matrix2D Fast-Weights + CliffordNet GeoBlock (~6.0k params)."""
    def __init__(self, d_trans=20, d_query=20, d_k=10, d_v=8, d_gru=18):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.d_gru = d_gru
        self.k_net = nn.Sequential(nn.Linear(d_trans, 16), nn.Tanh(), nn.Linear(16, d_k))
        self.v_net = nn.Linear(d_trans, d_v)
        self.q_net = nn.Sequential(nn.Linear(d_query, 16), nn.Tanh(), nn.Linear(16, d_k))
        self.eta_net = nn.Linear(d_trans, 1)
        self.decay_logit = nn.Parameter(torch.tensor(3.5))
        self.gru = nn.GRUCell(d_trans + d_v, d_gru)
        self.cliff = CliffordGeoBlock(d_v + d_gru + d_query, 20, shifts=(1, 2))
        self.out = nn.Linear(20, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def init_state(self, B=1):
        return (torch.zeros(B, self.d_v, self.d_k), torch.zeros(B, self.d_gru))

    def step(self, xt, xq, state):
        S, h = state
        has_obs = (xt[:, 12:18].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        k = F.normalize(self.k_net(xt), dim=-1, eps=1e-5)
        v = self.v_net(xt)
        eta = torch.sigmoid(self.eta_net(xt)) * has_obs
        decay = torch.sigmoid(self.decay_logit)
        pred_v = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
        err = (v - pred_v) * has_obs
        eff_decay = 1.0 - has_obs * (1.0 - decay)
        S = eff_decay.unsqueeze(-1) * S + (eta * err).unsqueeze(-1) * k.unsqueeze(-2)
        h = self.gru(torch.cat([xt, err], dim=-1), h)
        q = F.normalize(self.q_net(xq), dim=-1, eps=1e-5)
        r = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1)
        z = self.cliff(torch.cat([r, h, xq], dim=-1))
        return self.out(z), (S, h)

    def forward(self, x_trans, x_query):
        B, T, _ = x_trans.shape
        S, h = self.init_state(B)
        S, h = S.to(x_trans.device), h.to(x_trans.device)
        outs = []
        for t in range(T):
            u, (S, h) = self.step(x_trans[:, t], x_query[:, t], (S, h))
            outs.append(u)
        return torch.stack(outs, dim=1)


# ---------------------------------------------------------------------------
# Train & Live Closed-Loop MuJoCo Evaluation
# ---------------------------------------------------------------------------

def train_model(model, train_data, val_data, epochs=28, batch_size=64, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    X_tr, Q_tr, Y_tr, M_tr = train_data
    X_va, Q_va, Y_va, M_va = val_data
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = X_tr.shape[0]
    best_val = 1e9
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            pred = model(X_tr[idx], Q_tr[idx])
            m = M_tr[idx].unsqueeze(-1)
            loss = (((pred - Y_tr[idx]) ** 2) * m).sum() / m.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(X_va, Q_va)
            vm = M_va.unsqueeze(-1)
            vloss = float((((vp - Y_va) ** 2) * vm).sum() / vm.sum().clamp_min(1.0))
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return best_val, time.perf_counter() - t0


def eval_hybrid_mujoco(res_model=None, n_eps=256, k_probe=8, n_ctrl=45, seed=999):
    rng = np.random.default_rng(seed)
    model_mj = mujoco.MjModel.from_xml_string(ARM_XML)
    data = mujoco.MjData(model_mj)
    ee_body_id = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "ee")
    ee_geom_id = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_GEOM, "ee_geom")
    ee_site_id = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_SITE, "ee_site")

    if res_model is not None:
        res_model.eval()

    succ = succ_tab = succ_air = 0
    dists = []

    for ep in range(n_eps):
        mujoco.mj_resetData(model_mj, data)
        robot = sample_unseen_robot(rng)
        configure_model(model_mj, data, robot, ee_body_id, ee_geom_id)
        on_table = (ep % 2 == 0)
        q_start, q_goal, x_goal = sample_episode(model_mj, data, rng, on_table=on_table)
        data.qpos[:] = q_start
        data.qvel[:] = 0.0
        mujoco.mj_forward(model_mj, data)

        W = np.zeros((3, 4))
        W[:, :3] = np.eye(3) * 0.5
        P = np.eye(4) * 10.0
        state = res_model.init_state(B=1) if res_model is not None else None

        q_prev = data.qpos.copy()
        v_prev = data.qvel.copy()
        dv_prev = np.zeros(3)
        rls_err_prev = np.zeros(3)
        con_prev = 1.0 if data.ncon > 0 else 0.0
        eez_prev = float(data.site_xpos[ee_site_id][2])

        # Probe phase
        for k in range(k_probe):
            q_now = data.qpos.copy()
            v_now = data.qvel.copy()
            con_now = 1.0 if data.ncon > 0 else 0.0
            eez_now = float(data.site_xpos[ee_site_id][2])
            if res_model is not None:
                xt = torch.from_numpy(build_res_trans_feat(q_prev, v_prev, dv_prev, rls_err_prev, W[:, 3], con_prev, eez_prev)).unsqueeze(0)
                xq = torch.from_numpy(build_res_query_feat(q_now, v_now, np.zeros(3), W[:, 3], con_now, eez_now)).unsqueeze(0)
                with torch.no_grad():
                    _, state = res_model.step(xt, xq, state)

            u_cmd = rng.uniform(-4.5, 4.5, size=(3,))
            data.ctrl[:] = np.clip(robot["M"] @ u_cmd, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(model_mj, data)
            dv_prev = (data.qvel - v_now) / DT_CTRL
            W, P, rls_err_prev = rls_step(W, P, u_cmd, dv_prev)
            q_prev, v_prev = q_now, v_now
            con_prev = 1.0 if data.ncon > 0 else 0.0
            eez_prev = float(data.site_xpos[ee_site_id][2])

        # Closed-loop control phase
        for t in range(n_ctrl):
            q_now = data.qpos.copy()
            v_now = data.qvel.copy()
            con_now = 1.0 if data.ncon > 0 else 0.0
            eez_now = float(data.site_xpos[ee_site_id][2])
            qacc_des = np.clip(45.0 * (q_goal - q_now) - 11.0 * v_now, -25.0, 25.0)

            dq_res = np.zeros(3)
            if res_model is not None:
                xt = torch.from_numpy(build_res_trans_feat(q_prev, v_prev, dv_prev, rls_err_prev, W[:, 3], con_prev, eez_prev)).unsqueeze(0)
                xq = torch.from_numpy(build_res_query_feat(q_now, v_now, qacc_des, W[:, 3], con_now, eez_now)).unsqueeze(0)
                with torch.no_grad():
                    dq_norm, state = res_model.step(xt, xq, state)
                dq_res = np.clip(dq_norm.squeeze(0).numpy() * A_SCALE, -35.0, 35.0)

            rhs = qacc_des - W[:, 3] + dq_res
            u_cmd = rls_invert(W, rhs, ridge=0.1)
            if not np.all(np.isfinite(u_cmd)):
                u_cmd = np.zeros(3)
            u_cmd = np.clip(u_cmd, -25.0, 25.0)

            data.ctrl[:] = np.clip(robot["M"] @ u_cmd, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(model_mj, data)

            dv_prev = (data.qvel - v_now) / DT_CTRL
            W, P, rls_err_prev = rls_step(W, P, u_cmd, dv_prev)
            q_prev, v_prev = q_now, v_now
            con_prev = 1.0 if data.ncon > 0 else 0.0
            eez_prev = float(data.site_xpos[ee_site_id][2])

        ee_pos = data.site_xpos[ee_site_id]
        dist = 1.0 if not np.all(np.isfinite(ee_pos)) else float(np.linalg.norm(ee_pos - x_goal))
        dists.append(dist)
        if dist < 0.06:
            succ += 1
            if on_table:
                succ_tab += 1
            else:
                succ_air += 1

    return {
        "succ": 100.0 * succ / n_eps,
        "tab": 100.0 * succ_tab / (n_eps // 2),
        "air": 100.0 * succ_air / (n_eps // 2),
        "mean_cm": 100.0 * float(np.mean(dists)),
        "med_cm": 100.0 * float(np.median(dists)),
    }


def main():
    print("=" * 92)
    print("#79B — HYBRID AFFINE RLS + TINY NEURAL RESIDUAL (STANDARD GRU vs CLIFFORDNET vs SARYU)")
    print("=" * 92)
    t_all = time.perf_counter()

    base = eval_hybrid_mujoco(res_model=None, n_eps=256, k_probe=8, seed=999)
    print(
        f"\n[Baseline] Classical Affine RLS ([u, 1], 0p) | succ(<6cm): {base['succ']:5.1f}% "
        f"(tab {base['tab']:5.1f}%, air {base['air']:5.1f}%) | mean: {base['mean_cm']:5.1f}cm | med: {base['med_cm']:5.1f}cm"
    )

    print("\n[Stage 1] Collecting Real MuJoCo Canonical-Frame RLS-Residual Dataset (Train=1536, Val=256)...")
    t0 = time.perf_counter()
    train_data = collect_rls_residual_dataset(1536, seq_len=28, k_probe=8, seed=101)
    val_data = collect_rls_residual_dataset(256, seq_len=28, k_probe=8, seed=202)
    print(f"  Dataset collected in {time.perf_counter() - t0:.1f}s")

    specs = [
        ("RLS + Standard GRU", lambda: ResidualGRU(d_hid=32)),
        ("RLS + CliffordNet-GRU", lambda: ResidualCliffordGRU(d_hid=24)),
        ("RLS + Saryu (GRU+Mat2D)", lambda: ResidualSaryu(d_k=10, d_v=8, d_gru=22)),
        ("RLS + Saryu-Clifford", lambda: ResidualSaryuClifford(d_k=10, d_v=8, d_gru=18)),
    ]

    print("\n[Stage 2] Training (3 seeds) & Live Closed-Loop MuJoCo Eval (256 Unseen Robots, Zero Test Grads)")
    summary = {}
    for name, ctor in specs:
        n_params = sum(p.numel() for p in ctor().parameters())
        seed_res, vlosses, ttimes = [], [], []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            vloss, t_tr = train_model(m, train_data, val_data, epochs=28, batch_size=64, lr=3e-3, seed=s)
            res = eval_hybrid_mujoco(res_model=m, n_eps=256, k_probe=8, seed=999)
            seed_res.append(res)
            vlosses.append(vloss)
            ttimes.append(t_tr)
            print(
                f"  {name:24s} [s={s}] | val_mse={vloss:.4f} | tr={t_tr:4.1f}s | "
                f"succ={res['succ']:5.1f}% (tab {res['tab']:5.1f}%, air {res['air']:5.1f}%) | mean={res['mean_cm']:5.1f}cm"
            )
        summary[name] = (
            n_params,
            float(np.mean([r["succ"] for r in seed_res])),
            float(np.std([r["succ"] for r in seed_res])),
            float(np.mean([r["tab"] for r in seed_res])),
            float(np.mean([r["air"] for r in seed_res])),
            float(np.mean([r["mean_cm"] for r in seed_res])),
            float(np.mean(vlosses)),
            float(np.mean(ttimes)),
        )

    print("\n" + "=" * 92)
    print("SUMMARY TABLE (#79B — Live Closed-Loop MuJoCo 4.2.0, 256 Unseen Robots, 3 Seeds)")
    print("=" * 92)
    print(f"{'Model':26s} | {'Params':>6s} | {'Succ(<6cm)':>13s} | {'Table':>6s} | {'Air':>6s} | {'MeanDist':>8s} | {'ValMSE':>6s} | {'Train':>5s}")
    print("-" * 92)
    print(f"{'Oracle (reference, #79)':26s} | {'0':>6s} | {'83.6%':>13s} | {'68.0%':>6s} | {'99.2%':>6s} | {'2.9cm':>8s} | {'  -':>6s} | {'0.0s':>5s}")
    print(f"{'Classical Affine RLS':26s} | {'0':>6s} | {base['succ']:12.1f}% | {base['tab']:5.1f}% | {base['air']:5.1f}% | {base['mean_cm']:6.1f}cm | {'  -':>6s} | {'0.0s':>5s}")
    for name, (np_, ms, ss, mt, ma, mc, vl, tt) in summary.items():
        print(f"{name:26s} | {np_:6d} | {ms:5.1f}% +/-{ss:4.1f}% | {mt:5.1f}% | {ma:5.1f}% | {mc:6.1f}cm | {vl:6.4f} | {tt:4.1f}s")

    best_name = max(summary.keys(), key=lambda k: summary[k][1])
    best_succ = summary[best_name][1]
    print("-" * 92)
    print(f"Pre-registered Bar 1 (Best Hybrid >= Affine RLS + 20 pts): {best_succ:.1f}% ({best_name}) vs {base['succ']+20:.1f}% -> {'PASS' if best_succ >= base['succ']+20 else 'FAIL'}")
    print(f"CliffordNet vs Standard GRU delta : {summary['RLS + CliffordNet-GRU'][1] - summary['RLS + Standard GRU'][1]:+.1f} pts")
    print(f"Saryu-Clifford vs Saryu delta     : {summary['RLS + Saryu-Clifford'][1] - summary['RLS + Saryu (GRU+Mat2D)'][1]:+.1f} pts")
    print(f"Total runtime: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()

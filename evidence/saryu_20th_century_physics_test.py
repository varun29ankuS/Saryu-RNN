"""
#81 — Two 20th-Century Physics Principles Tested on CPU:
  #81A (Kenneth Wilson 1971 — Renormalization Group Two-Scale Separation):
      Diagonal multi-scale forgetting Lambda = diag(lam_slow, lam_slow, lam_slow, lam_fast)
      separating permanent motor wiring A_slow (lam_slow ~ 0.97) from fast local gravity/Coulomb
      contact bias b_fast (lam_fast ~ 0.55) on #79's exact 256 unseen MuJoCo 4.2.0 contact arms
      (both Random and Active D-Optimal probing at K = 4 and K = 8).
  #81B (John von Neumann 1932 — Density-Matrix Multi-Modal Belief State rho_t in PSD(d), tr(rho)=1):
      Unitary transport rho^- = U(u_t) rho U(u_t)^T + Luders/Kraus measurement collapse
      rho = M(o_t) rho^- M(o_t)^T / tr(...) vs Unimodal Filter, Flat GRU, and 2L Transformer
      on Multi-Modal Symmetric Disambiguation (T=16 -> 4x T=64 extrapolation, 3 seeds).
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
import mujoco

from evidence.saryu_mujoco_contact_adapt_test import (
    ARM_XML, N_SUB, DT_CTRL, sample_unseen_robot, configure_model, sample_episode
)


def wilson_ci(p_hat, n, z=1.96):
    d = 1.0 + z * z / n
    c = (p_hat + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n) / d
    return 100.0 * (c - h), 100.0 * (c + h)


# ======================================================================================
# #81A: Wilson Renormalization Group Two-Scale RLS (A_slow + b_fast) in Real MuJoCo 4.2.0
# ======================================================================================

def eval_rg_rls_mujoco(lam_slow=0.97, lam_fast=0.55, active=True, k_probe=4, ridge=0.1, n_eps=256, seed=999):
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(ARM_XML)
    d = mujoco.MjData(m)
    eb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ee")
    eg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ee_geom")
    es = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")

    # Symmetric SPD two-scale inverse square-root forgetting matrix Lambda^{-1/2}
    inv_sqrt_lam = np.array([
        1.0 / math.sqrt(lam_slow),
        1.0 / math.sqrt(lam_slow),
        1.0 / math.sqrt(lam_slow),
        1.0 / math.sqrt(lam_fast),
    ])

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
                _, evecs = np.linalg.eigh(P[:3, :3])
                u_dir = evecs[:, -1]
                u = (1.0 if (k % 2 == 0) else -1.0) * 4.5 * u_dir
            else:
                u = rng.uniform(-4.5, 4.5, size=(3,))

            d.ctrl[:] = np.clip(r["M"] @ u, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(m, d)
            dv = (d.qvel - v0) / DT_CTRL
            phi = np.concatenate([u, [1.0]])
            # Exact two-scale RG-RLS update: preserves SPD covariance across fast & slow channels
            kg = (P @ phi) / (1.0 + phi @ P @ phi)
            W += np.outer(dv - W @ phi, kg)
            P = P - np.outer(kg, phi @ P)
            P = (P * inv_sqrt_lam[:, None]) * inv_sqrt_lam[None, :]
            P = 0.5 * (P + P.T)

        for t in range(45):
            v0 = d.qvel.copy()
            qacc = np.clip(45.0 * (qg - d.qpos) - 11.0 * v0, -25.0, 25.0)
            A = W[:, :3]
            b = W[:, 3]
            u = np.clip(np.linalg.solve(A.T @ A + ridge * np.eye(3), A.T @ (qacc - b)), -25.0, 25.0)
            d.ctrl[:] = np.clip(r["M"] @ u, -40.0, 40.0)
            for _ in range(N_SUB):
                mujoco.mj_step(m, d)
            dv = (d.qvel - v0) / DT_CTRL
            phi = np.concatenate([u, [1.0]])
            kg = (P @ phi) / (1.0 + phi @ P @ phi)
            W += np.outer(dv - W @ phi, kg)
            P = P - np.outer(kg, phi @ P)
            P = (P * inv_sqrt_lam[:, None]) * inv_sqrt_lam[None, :]
            P = 0.5 * (P + P.T)

        ee = d.site_xpos[es]
        dist = 1.0 if not np.all(np.isfinite(ee)) else float(np.linalg.norm(ee - xg))
        dists.append(dist)
        if dist < 0.06:
            succ += 1
            tab += int(on_tab)
            air += int(not on_tab)

    return 100.0 * succ / n_eps, 100.0 * tab / (n_eps // 2), 100.0 * air / (n_eps // 2), 100.0 * float(np.mean(dists))


# ======================================================================================
# #81B: von Neumann Density-Matrix Multi-Modal Belief State (T=16 -> 4x T=64)
# ======================================================================================

def sample_multimodal_batch(B, T, device="cpu"):
    """
    Symmetric 4-state dihedral/cyclic multi-modal localization & disambiguation:
      - True hidden state s_0 in {0, 1, 2, 3} (uniformly unknown at t=0!).
      - At every step t, an action a_t in {0: stay, 1: +1 mod 4, 2: -1 mod 4, 3: flip (3-s)}
        evolves the hidden state (non-abelian dihedral group D_4!).
      - Observations o_t are AMBIGUOUS subset clues (with noisy distractor steps):
          * Most steps emit o_t = 0 (uninformative / empty corridor).
          * Early clue (at t ~ 1..3): reveals parity s_t mod 2 in {0, 1} -> leaves a 2-MODAL
            SUPERPOSITION (e.g., {0, 2} or {1, 3}) that must be transported through T steps of
            non-abelian D_4 motion!
          * Late clue (at t = T-2): reveals half-space (s_t >= 2) -> collapses the transported
            2-modal superposition to the EXACT single state s_{T-1}!
      - Target at t = T-1: predict exact final state s_{T-1} in {0, 1, 2, 3}.
      - Note: Any unimodal estimator that commits to 1 state at t=2 has ceiling 50.0%!
    """
    s = torch.randint(0, 4, (B,), device=device)
    actions = torch.randint(0, 4, (B, T), device=device)
    obs = torch.zeros(B, T, dtype=torch.long, device=device)  # 0=none, 1=even, 2=odd, 3=low(0,1), 4=high(2,3)
    clue1_t = torch.randint(1, min(4, T - 2), (B,), device=device)
    clue2_t = torch.full((B,), T - 2, dtype=torch.long, device=device)

    for t in range(T):
        # Emit clue BEFORE action at clue times
        is_c1 = (clue1_t == t)
        is_c2 = (clue2_t == t)
        obs[:, t] = torch.where(is_c1, torch.where((s % 2) == 0, 1, 2), obs[:, t])
        obs[:, t] = torch.where(is_c2, torch.where(s < 2, 3, 4), obs[:, t])

        # Apply non-abelian D_4 action
        a = actions[:, t]
        s_next = s.clone()
        s_next = torch.where(a == 1, (s + 1) % 4, s_next)
        s_next = torch.where(a == 2, (s - 1) % 4, s_next)
        s_next = torch.where(a == 3, 3 - s, s_next)
        s = s_next

    # Input: one-hot action (4) + one-hot obs (5) = dim 9
    x = torch.cat([F.one_hot(actions, 4).float(), F.one_hot(obs, 5).float()], dim=-1)
    return x, s


class DensityMatrixSSM(nn.Module):
    """
    von Neumann (1932) Density-Matrix State-Space Layer (~1.1k params, O(1) memory):
      - State: rho_t in PSD(d) with tr(rho_t) = 1 (initialized to maximally mixed I/d).
      - Unitary motion transport: rho^- = U(a_t) rho_{t-1} U(a_t)^T, U = exp(skew(A(a_t))) in SO(d).
      - Luders/Kraus measurement collapse: rho_t = M(o_t) rho^- M(o_t)^T / tr(...)
      - Reads out diag(rho_t) + upper triangle + von Neumann purity tr(rho^2).
    """
    def __init__(self, d_act=4, d_obs=5, d=6):
        super().__init__()
        self.d = d
        n_gen = d * (d - 1) // 2
        self.u_gen = nn.Linear(d_act, n_gen, bias=False)
        # Positive diagonal + low-rank Kraus measurement operator M(o_t) = diag(softplus(w)) + low-rank
        self.m_diag = nn.Linear(d_obs, d)
        self.m_rank = nn.Linear(d_obs, d * 2)
        idx_i, idx_j = torch.triu_indices(d, d, offset=1)
        self.register_buffer("idx_i", idx_i)
        self.register_buffer("idx_j", idx_j)
        self.head = nn.Sequential(
            nn.Linear(d * d + 1, 24),
            nn.GELU(),
            nn.Linear(24, 4),
        )

    def forward(self, x):
        B, T, _ = x.shape
        d = self.d
        a_oh = x[:, :, :4]
        o_oh = x[:, :, 4:]

        # Build unitary operators U(a_t) in SO(d) in parallel
        coeff = self.u_gen(a_oh)
        A = torch.zeros(B, T, d, d, device=x.device)
        A[:, :, self.idx_i, self.idx_j] = coeff
        A[:, :, self.idx_j, self.idx_i] = -coeff
        U_all = torch.matrix_exp(A)  # (B, T, d, d)

        # Build Kraus measurement operators M(o_t)
        md = F.softplus(self.m_diag(o_oh)) + 0.05  # (B, T, d)
        mr = self.m_rank(o_oh).view(B, T, d, 2) * 0.2
        M_all = torch.diag_embed(md) + torch.matmul(mr, mr.transpose(-1, -2))  # symmetric PSD!

        # Start in maximally mixed density matrix rho_0 = I / d (exact ignorance!)
        rho = (torch.eye(d, device=x.device) / float(d)).unsqueeze(0).expand(B, d, d).clone()

        for t in range(T):
            # 1. Measurement collapse (clue arrives before action)
            Mt = M_all[:, t]
            rho = torch.bmm(torch.bmm(Mt, rho), Mt.transpose(-1, -2))
            tr = torch.diagonal(rho, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
            rho = rho / tr
            # 2. Unitary D_4 motion transport
            Ut = U_all[:, t]
            rho = torch.bmm(torch.bmm(Ut, rho), Ut.transpose(-1, -2))
            rho = 0.5 * (rho + rho.transpose(-1, -2))

        purity = torch.diagonal(torch.bmm(rho, rho), dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
        feat = torch.cat([rho.reshape(B, d * d), purity], dim=-1)
        return self.head(feat)


class FlatGRUMultimodal(nn.Module):
    def __init__(self, d_in=9, d_hid=36):
        super().__init__()
        self.gru = nn.GRU(d_in, d_hid, batch_first=True)
        self.head = nn.Linear(d_hid, 4)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h[:, -1])


class TransformerMultimodal(nn.Module):
    def __init__(self, d_in=9, d_model=32, n_heads=4, n_layers=2, max_len=128):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=64,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 4)

    def forward(self, x):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.proj(x) + self.pos(pos)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.enc(h, mask=mask)
        return self.head(h[:, -1])


def run_81b_density_matrix():
    print("\n--- #81B: von Neumann Density Matrix rho_t in PSD(6) vs GRU & 2L Transformer ---")
    print("    (Non-Abelian D_4 Multi-Modal Disambiguation: trained T=16, tested 1x T=16 & 4x T=64, 3 seeds)")
    print("    (Unimodal point-estimate ceiling = 50.0%; chance = 25.0%)")

    specs = [
        ("Flat GRU", lambda: FlatGRUMultimodal(9, 36)),
        ("2L Causal Transformer", lambda: TransformerMultimodal(9, 32, 4, 2)),
        ("von Neumann DensityMatrixSSM (d=6)", lambda: DensityMatrixSSM(4, 5, 6)),
    ]

    for name, ctor in specs:
        n_p = sum(p.numel() for p in ctor().parameters())
        a1, a4 = [], []
        t0 = time.perf_counter()
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            m = ctor()
            opt = torch.optim.AdamW(m.parameters(), lr=8e-3)
            for _ in range(450):
                x, y = sample_multimodal_batch(128, 16)
                loss = F.cross_entropy(m(x), y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                for T, bucket in [(16, a1), (64, a4)]:
                    torch.manual_seed(900 + T)
                    x, y = sample_multimodal_batch(2048, T)
                    acc = float((m(x).argmax(dim=-1) == y).float().mean()) * 100.0
                    bucket.append(acc)
        dt = (time.perf_counter() - t0) / 3.0
        print(
            f"  {name:36s} ({n_p:5d}p, {dt:4.1f}s/s) | "
            f"1x (T=16): {np.mean(a1):5.1f}% +/-{np.std(a1):4.1f}% | "
            f"4x (T=64): {np.mean(a4):5.1f}% +/-{np.std(a4):4.1f}%"
        )


def main():
    t0 = time.perf_counter()
    print("=" * 92)
    print("#81 — 20TH-CENTURY PHYSICS TESTS ON CPU: WILSON RG (#81A) & VON NEUMANN DENSITY MATRIX (#81B)")
    print("=" * 92)

    print("\n--- #81A: Wilson Renormalization Group Two-Scale RLS (A_slow + b_fast) in MuJoCo 4.2.0 ---")
    print("    (n=256 fixed unseen 3-DoF contact arms, seed=999; Single-scale refs: 59.8% rand K=8, 65.2% act K=4)")
    configs = [
        ("Single-Scale (0.85/0.85) Rand K=4", 0.85, 0.85, False, 4),
        ("Single-Scale (0.85/0.85) Act  K=4", 0.85, 0.85, True, 4),
        ("RG Two-Scale (0.97/0.55) Rand K=4", 0.97, 0.55, False, 4),
        ("RG Two-Scale (0.97/0.55) Act  K=4", 0.97, 0.55, True, 4),
        ("RG Two-Scale (0.98/0.65) Act  K=4", 0.98, 0.65, True, 4),
        ("Single-Scale (0.85/0.85) Rand K=8", 0.85, 0.85, False, 8),
        ("RG Two-Scale (0.97/0.55) Rand K=8", 0.97, 0.55, False, 8),
        ("RG Two-Scale (0.97/0.55) Act  K=8", 0.97, 0.55, True, 8),
        ("RG Two-Scale (0.98/0.65) Act  K=8", 0.98, 0.65, True, 8),
    ]
    for label, ls, lf, act, kp in configs:
        s, tb, ar, md = eval_rg_rls_mujoco(ls, lf, act, kp)
        lo, hi = wilson_ci(s / 100.0, 256)
        print(f"  {label:35s} | succ: {s:5.1f}% [{lo:4.1f}, {hi:4.1f}] (tab {tb:5.1f}%, air {ar:5.1f}%) | mean: {md:4.1f}cm")

    run_81b_density_matrix()
    print(f"\nCompleted #81A + #81B in {time.perf_counter() - t0:.1f}s on CPU.")


if __name__ == "__main__":
    main()

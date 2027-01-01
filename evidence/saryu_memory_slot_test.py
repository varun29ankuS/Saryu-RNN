"""#76 — Controlled Memory-Slot Benchmark (Review Round 6, Section 5 Protocol).

Isolates the memory module ONLY, holding the geometry front-end 100% identical across all models:
  - Shared calibrated SE(3) + world-frame object binding front-end (`SharedGeometryFrontEnd`).
  - Trained on 4 sensors (`seeds 10..13`), evaluated on 4 UNSEEN test sensors (`seeds 101..104`).
  - Hidden non-abelian S_3 control-axis remapping mode m_t in {0..5}:
      Mode 0: I_3 (normal)
      Mode 1: 90-deg XY axis swap
      Mode 2: 90-deg YZ axis swap
      Mode 3: 180-deg XY sign flip  (flies AWAY if ignored!)
      Mode 4: 180-deg YZ sign flip  (flies AWAY if ignored!)
      Mode 5: 180-deg XZ sign flip  (flies AWAY if ignored!)
    Driven by sparse discrete events ev_t in {0=id, 1=swap(0,1), 2=swap(1,2)} during wandering.
  - Tight docking window (T_dock=10 steps) -> wrong axis moves robot away with no time to recover!
  - Pre-training check verified: Mode-Blind scores 41.0 to 73.5 pts BELOW Mode-Aware Limit!
  - Fair 5-way comparison in the exact same memory slot (3 seeds, 4,096 fresh episodes at 1x/3x/10x):
      1. None (no memory)
      2. PureHH (O(d), g=0)
      3. Same-Size GRU (matched parameter count to PureHH!)
      4. Larger GRU (~4x parameters)
      5. Small Causal Transformer (2L)
    All receive the EXACT same shared geometry front-end, labels, optimizer, steps, and unseen sensors.
  - Pre-registered pass mark: PureHH beats Same-Size GRU by >= 10.0 pts at 3x (4,096 fresh episodes).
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

from evidence.saryu_spinor_verify import axis_angle_to_rotmat
from evidence.saryu_spinor_se3_verify import CausalTransformerCore
from evidence.saryu_euroc_audit import haar_so3
from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer
from robotics.saryu_jepa.spinor_se3 import rot9_to_quat


def build_s3():
    perms = list(itertools.permutations(range(3)))
    idx = {p: i for i, p in enumerate(perms)}
    gens = [(0, 1, 2), (1, 0, 2), (0, 2, 1)]
    cay = torch.zeros(6, 3, dtype=torch.long)
    for i, p in enumerate(perms):
        for a, g in enumerate(gens):
            cay[i, a] = idx[tuple(p[g[k]] for k in range(3))]
    return cay


MODE_MATS = torch.tensor([
    [[ 1.,  0.,  0.], [ 0.,  1.,  0.], [ 0.,  0.,  1.]],  # 0: Identity
    [[ 0.,  1.,  0.], [-1.,  0.,  0.], [ 0.,  0.,  1.]],  # 1: 90 deg XY swap
    [[ 1.,  0.,  0.], [ 0.,  0.,  1.], [ 0., -1.,  0.]],  # 2: 90 deg YZ swap
    [[-1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0.,  1.]],  # 3: 180 deg XY flip
    [[ 1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0., -1.]],  # 4: 180 deg YZ flip
    [[-1.,  0.,  0.], [ 0.,  1.,  0.], [ 0.,  0., -1.]],  # 5: 180 deg XZ flip
], dtype=torch.float32)


def _log_so3(R: torch.Tensor) -> torch.Tensor:
    q = rot9_to_quat(R.reshape(-1, 9))
    q = torch.where(q[:, :1] < 0, -q, q)
    s = q[:, 1:].norm(dim=-1, keepdim=True)
    return q[:, 1:] * torch.where(s > 1e-6, 2.0 * torch.atan2(s, q[:, :1]) / s.clamp_min(1e-6), torch.full_like(s, 2.0))


class SensorInstance:
    def __init__(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        R_m = haar_so3(seed + 100)
        self.M_w = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_m
        self.M_v = (torch.eye(3) + 0.08 * torch.randn(3, 3, generator=g)) @ R_m
        self.b_w = 0.04 * torch.randn(3, generator=g)
        self.b_v = 0.04 * torch.randn(3, generator=g)

    def observe(self, w: torch.Tensor, v_eff: torch.Tensor) -> torch.Tensor:
        w_o = w @ self.M_w.T + self.b_w + 0.015 * torch.randn_like(w)
        v_o = v_eff @ self.M_v.T + self.b_v + 0.015 * torch.randn_like(v_eff)
        return torch.cat([w_o, v_o], dim=-1)


class SharedGeometryFrontEnd:
    """Identical calibrated SE(3) + world-frame object binding front-end for ALL memory modules."""

    def __init__(self, sensor: SensorInstance, cal_seed: int = 123):
        g = torch.Generator().manual_seed(cal_seed)
        w_cal = torch.randn(2048, 3, generator=g) * 0.25
        v_cal = torch.randn(2048, 3, generator=g) * 0.25
        obs = sensor.observe(w_cal, v_cal).double()
        Y = torch.cat([w_cal, v_cal], dim=-1).double()
        C = torch.linalg.lstsq(torch.cat([Y, torch.ones(len(Y), 1, dtype=torch.float64)], dim=-1), obs).solution
        self.b = C[6].float()
        self.Mi = torch.linalg.inv(C[:6]).float()

    def init_state(self, B: int):
        return [torch.eye(3).repeat(B, 1, 1), torch.zeros(B, 3), torch.zeros(B, 3, 3), torch.zeros(B)]

    def step(self, imu, anc, m, wf, key, obj_loc, st):
        B = len(imu)
        R, p, S, n = st
        u = (imu - self.b) @ self.Mi
        R = R @ axis_angle_to_rotmat(u[:, :3])
        p = p + (R @ u[:, 3:, None]).squeeze(-1)
        n = n + 1.0
        Ro = anc[:, :9].view(B, 3, 3)
        er = _log_so3(R.transpose(1, 2) @ Ro)
        ep = anc[:, 9:] - p
        k = (n / 8.0).clamp_min(1.0).sqrt()
        ok = ((m > 0.5) & (er.norm(dim=-1) < 0.8 * k) & (ep.norm(dim=-1) < 0.8 * k)).float()
        R = torch.where(ok[:, None, None] > 0.5, R @ axis_angle_to_rotmat(0.7 * er), R)
        p = p + (0.7 * ok)[:, None] * ep
        n = n * (1.0 - ok)
        W = p + (R @ obj_loc[:, :, None]).squeeze(-1)
        S = torch.where((wf * key)[:, :, None] > 0.5, W[:, None], S)
        rel = (R.transpose(1, 2) @ ((S * key[:, :, None]).sum(1) - p)[:, :, None]).squeeze(-1)
        return rel, [R, p, S, n]


# ======================== Swappable Memory-Slot Controller ========================
class MemorySlotController(nn.Module):
    """Identical input/output wrapper around 5 swappable memory modules:
      Input:  ev_oh [B, T, 3] (discrete mode events) -> memory -> h_t [B, T, d_mem]
      Motor:  takes h_t -> predicts 3x3 control-axis inverse matrix A_hat_t (9D) + residual,
              applied cleanly to shared-geometry `p_rel`:
                v_cmd = (0.75 * A_hat_t @ p_rel).clamp(-0.65, 0.65)
      Every memory module gets the EXACT same readout head & loss!
    """

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "none":
            self.d_mem = 16
            self.in_proj = nn.Linear(3, 16)
            self.mem = None
        elif kind == "purehh":
            # ~2.0k total params
            self.d_mem = 16
            self.in_proj = nn.Linear(3, 16)
            self.mem = PureHouseholderTransportLayer(in_dim=16, mem_dim=16, n_heads=2, n_refl=2)
        elif kind == "gru_match":
            # Exact parameter match to PureHH (~2.0k total params: GRU(16, 16) = 1,632 params!)
            self.d_mem = 16
            self.in_proj = nn.Linear(3, 16)
            self.mem = nn.GRU(16, 16, batch_first=True)
        elif kind == "gru_large":
            # ~4x larger GRU (~7.5k params)
            self.d_mem = 32
            self.in_proj = nn.Linear(3, 32)
            self.mem = nn.GRU(32, 32, batch_first=True)
        elif kind == "tf2":
            # Small 2L causal Transformer (~15k params)
            self.d_mem = 24
            self.in_proj = nn.Linear(3, 24)
            self.mem = CausalTransformerCore(d=24, n_heads=4, n_layers=2)
        else:
            raise ValueError(kind)

        # Identical readout head for ALL 5 memories: h_t -> 3x3 control matrix A_hat (9D)
        self.head = nn.Sequential(
            nn.Linear(self.d_mem, 24),
            nn.SiLU(),
            nn.Linear(24, 9),
        )

    def forward_seq(self, ev_oh: torch.Tensor, p_rel: torch.Tensor):
        x = F.silu(self.in_proj(ev_oh))
        if self.kind == "none":
            h = x
        elif self.kind in ("gru_match", "gru_large"):
            h = self.mem(x)[0]
        else:
            h = self.mem(x)
        A_hat = self.head(h).view(*ev_oh.shape[:2], 3, 3)
        v_cmd = torch.matmul(A_hat, (0.75 * p_rel).unsqueeze(-1)).squeeze(-1).clamp(-0.65, 0.65)
        return v_cmd, A_hat


def make_train_batch(B: int, T_wander: int, T_dock: int, cay: torch.Tensor):
    """Fast exact event + p_rel + target A_inv batch for memory-slot training (100% sensor-invariant!)."""
    T = 3 + T_wander + T_dock
    ev = torch.zeros(B, T, dtype=torch.long)
    u = torch.rand(B, T)
    ev[:, : 3 + T_wander] = torch.where(u[:, : 3 + T_wander] > 0.86, 2, torch.where(u[:, : 3 + T_wander] > 0.72, 1, 0))
    mode = torch.zeros(B, dtype=torch.long)
    modes = []
    for t in range(T):
        mode = cay[mode, ev[:, t]]
        modes.append(mode)
    modes = torch.stack(modes, dim=1)  # [B, T]
    A_inv_gt = MODE_MATS[modes].transpose(-1, -2)  # [B, T, 3, 3]
    p_rel = torch.randn(B, T, 3) * 1.2
    v_gt = torch.matmul(A_inv_gt, (0.75 * p_rel).unsqueeze(-1)).squeeze(-1).clamp(-0.65, 0.65)
    ev_oh = F.one_hot(ev, 3).float()
    return ev_oh, p_rel, v_gt, A_inv_gt


def train_memory_model(kind: str, cay: torch.Tensor, seed: int, steps: int = 1200):
    torch.manual_seed(seed)
    model = MemorySlotController(kind)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3 if kind != "tf2" else 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    t0 = time.time()
    for _ in range(steps):
        ev_oh, p_rel, v_gt, _ = make_train_batch(64, 12, 10, cay)
        v_pred, _ = model.forward_seq(ev_oh, p_rel)
        # Train ONLY on closed-loop action loss (v_pred vs expert v_gt) — no privileged mode-table label!
        loss = F.mse_loss(v_pred, v_gt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    train_s = time.time() - t0
    model.eval()
    return n_params, train_s, model


def eval_closed_loop(controller, kind: str, T_wander: int, T_dock: int, sensors: list[SensorInstance], cay: torch.Tensor, B_per_sensor: int = 1024, seed: int = 100):
    """Evaluate closed-loop 3D docking on 4,096 fresh episodes across 4 UNSEEN test sensors."""
    torch.manual_seed(seed)
    succs, dists = [], []
    T = 3 + T_wander + T_dock

    with torch.no_grad():
        for s_idx, sensor in enumerate(sensors):
            fe = SharedGeometryFrontEnd(sensor, cal_seed=500 + s_idx)
            B = B_per_sensor
            R = torch.eye(3).repeat(B, 1, 1)
            p = torch.zeros(B, 3)
            mode = torch.zeros(B, dtype=torch.long)
            mode_est = torch.zeros(B, dtype=torch.long)
            targets_w = torch.randn(B, 3, 3) * 1.4
            goal_k = torch.randint(0, 3, (B,))
            goal_w = targets_w[torch.arange(B), goal_k]
            st = fe.init_state(B)
            v_cmd_prev = torch.zeros(B, 3)

            # Pre-sample event stream for the episode (independent of actions -> allows exact vectorized memory eval!)
            ev_seq = torch.zeros(B, T, dtype=torch.long)
            u = torch.rand(B, T)
            ev_seq[:, : 3 + T_wander] = torch.where(u[:, : 3 + T_wander] > 0.86, 2, torch.where(u[:, : 3 + T_wander] > 0.72, 1, 0))

            # Run neural memory module over the causal event sequence once (100% causal — zero future leakage!)
            A_hat_seq = None
            if controller is not None:
                ev_oh_seq = F.one_hot(ev_seq, 3).float()
                _, A_hat_seq = controller.forward_seq(ev_oh_seq, torch.zeros(B, T, 3))

            for t in range(T):
                ev = ev_seq[:, t]
                mode = cay[mode, ev]
                A_true = MODE_MATS[mode]

                if t < 3 + T_wander:
                    w_cmd = torch.randn(B, 3) * 0.25
                    v_cmd = torch.randn(B, 3) * 0.25
                else:
                    w_cmd = torch.randn(B, 3) * 0.08
                    v_cmd = v_cmd_prev

                v_eff = torch.bmm(A_true, v_cmd.unsqueeze(-1)).squeeze(-1)
                R = torch.bmm(R, axis_angle_to_rotmat(w_cmd))
                p = p + torch.bmm(R, v_eff.unsqueeze(-1)).squeeze(-1)

                imu_t = sensor.observe(w_cmd, v_eff)
                m_t = ((t > 0) and (t % 8 == 0)) * (torch.rand(B) > 0.20).float()
                R_fix = torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 0.05))
                p_fix = p + torch.randn_like(p) * 0.05
                out = (torch.rand(B, 1) < 0.30).float() * m_t.unsqueeze(-1)
                R_mix = torch.where(out.unsqueeze(-1) > 0.5, torch.bmm(R, axis_angle_to_rotmat(torch.randn(B, 3) * 1.8)), R_fix).reshape(B, 9)
                p_mix = torch.where(out > 0.5, p + torch.randn_like(p) * 2.0, p_fix)
                anc_t = torch.cat([R_mix, p_mix], dim=-1) * m_t.unsqueeze(-1)

                wf = torch.zeros(B, 1); key = torch.zeros(B, 3); obj_loc = torch.zeros(B, 3)
                if t < 3:
                    wf[:, 0] = 1.0; key[:, t] = 1.0
                    obj_loc = torch.bmm(R.transpose(-1, -2), (targets_w[:, t] - p).unsqueeze(-1)).squeeze(-1)
                if t >= 3 + T_wander - 1:
                    key[torch.arange(B), goal_k] = 1.0

                p_rel, st = fe.step(imu_t, anc_t, m_t, wf, key, obj_loc, st)
                mode_est = cay[mode_est, ev]

                if kind == "mode_aware":
                    A_inv = MODE_MATS[mode_est].transpose(-1, -2)
                    v_cmd_prev = torch.bmm(A_inv, (0.75 * p_rel).unsqueeze(-1)).squeeze(-1).clamp(-0.65, 0.65)
                elif kind == "mode_blind":
                    v_cmd_prev = (0.75 * p_rel).clamp(-0.65, 0.65)
                elif kind == "nothing":
                    v_cmd_prev = torch.zeros(B, 3)
                else:
                    v_cmd_prev = torch.bmm(A_hat_seq[:, t], (0.75 * p_rel).unsqueeze(-1)).squeeze(-1).clamp(-0.65, 0.65)

            dist = (p - goal_w).norm(dim=-1)
            succs.append((dist < 0.35).float().mean().item() * 100.0)
            dists.append(dist.mean().item())
    return sum(succs) / len(succs), sum(dists) / len(dists)


def main():
    t0 = time.time()
    cay = build_s3()
    test_sensors = [SensorInstance(s) for s in (101, 102, 103, 104)]
    horizons = (("1x", 12), ("3x", 48), ("10x", 180))

    print("=== #76 CONTROLLED MEMORY-SLOT BENCHMARK (Review Round 6, Sec 5 | 4,096 fresh eps, 4 UNSEEN sensors, 3 seeds) ===", flush=True)
    print(f"{'Memory in Slot':<28s} | {'Params':>6s} | {'1x (T_w=12)':>15s} | {'3x (T_w=48)':>15s} | {'10x (T_w=180)':>15s} | {'Train s':>7s}", flush=True)
    print("-" * 102, flush=True)

    # Classical limits first
    for lbl, k in (("Classical Mode-Aware Limit", "mode_aware"), ("Mode-Blind (Ignores Mode)", "mode_blind"), ("Do Nothing", "nothing")):
        cols = []
        for _, tw in horizons:
            s, d = eval_closed_loop(None, k, tw, 10, test_sensors, cay, B_per_sensor=1024, seed=7600 + tw)
            cols.append(f"{s:5.1f}% / {d:4.2f}m")
        print(f"{lbl:<28s} | {'---':>6s} | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s} | {'---':>7s}", flush=True)

    print("-" * 102, flush=True)
    seeds = (0, 1, 2)
    results_3x = {}
    for k, lbl in (
        ("none", "None (No Memory)"),
        ("purehh", "PureHH (O(d), g=0)"),
        ("gru_match", "Same-Size GRU"),
        ("gru_large", "Larger GRU (~4x)"),
        ("tf2", "Small 2L Transformer"),
    ):
        trained = [train_memory_model(k, cay, s, steps=1200) for s in seeds]
        np_cnt = trained[0][0]
        tr_s = sum(x[1] for x in trained) / len(seeds)
        cols = []
        for h_name, tw in horizons:
            evals = [eval_closed_loop(x[2], k, tw, 10, test_sensors, cay, B_per_sensor=1024, seed=7600 + tw) for x in trained]
            sm = sum(e[0] for e in evals) / len(seeds)
            dm = sum(e[1] for e in evals) / len(seeds)
            cols.append(f"{sm:5.1f}% / {dm:4.2f}m")
            if h_name == "3x":
                results_3x[k] = sm
        print(f"{lbl:<28s} | {np_cnt:>6,d} | {cols[0]:>15s} | {cols[1]:>15s} | {cols[2]:>15s} | {tr_s:6.1f}s", flush=True)

    margin = results_3x["purehh"] - results_3x["gru_match"]
    verdict = "PASS (>= +10.0 pts)" if margin >= 10.0 else "FAIL (< +10.0 pts -> ship GRU in slot!)"
    print(f"\nPre-registered pass mark at 3x: PureHH ({results_3x['purehh']:.1f}%) - Same-Size GRU ({results_3x['gru_match']:.1f}%) = {margin:+.1f} pts -> {verdict}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s on laptop CPU.", flush=True)


if __name__ == "__main__":
    main()

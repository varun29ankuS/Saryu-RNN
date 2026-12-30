"""Exact Lie-Spin(3) & Dual-Quaternion SE(3) Spinor Transport Layers for Saryu.

Provides drop-in O(1)-memory geometric state-space primitives with:
  - Exact O(log T) associative parallel prefix scans for training (`quat_scan_parallel`, `dual_quat_scan_parallel`)
  - Exact O(1) recurrent `step()` for real-time edge inference (`forward() == step()` to <1e-5)
  - Double-cover gauge-invariant readouts:
      * Spin(3) -> SO(3): quadratic even map `quat_to_even_rot9(q)` (invariant to q -> -q)
      * Dual-Quat SE(3) -> (SO(3), R^3): `(R(q_r), p = 2 Im(q_d (x) q_r*))` (invariant to (q_r, q_d) -> (-q_r, -q_d))
  - Optional learned closed-loop pose fusion (`ClosedLoopDualQuatSE3Layer`) for sparse visual/landmark
    corrections on top of continuous IMU/proprioceptive dead-reckoning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer


# ======================== 1. Quaternion & Dual-Quaternion Primitives ========================
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton quaternion product a (x) b for [..., 4] (w, x, y, z). Strictly norm-preserving."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate q* = (w, -x, -y, -z)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def lie_exp_rotor(v: torch.Tensor) -> torch.Tensor:
    """Exact Lie exponential map so(3) -> Spin(3): v [..., 3] -> (cos||v||, v_hat * sin||v||)."""
    theta = v.norm(dim=-1, keepdim=True)
    sinc = torch.where(theta > 1e-4, torch.sin(theta) / theta.clamp_min(1e-4), 1.0 - theta.pow(2) / 6.0)
    return torch.cat([torch.cos(theta), v * sinc], dim=-1)


def quat_to_even_rot9(q: torch.Tensor) -> torch.Tensor:
    """Exact quadratic even map Spin(3) -> SO(3), strictly invariant to q -> -q double cover."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
    ], dim=-1)


def quat_scan_parallel(r_all: torch.Tensor, q0: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele O(log T) parallel prefix product: q_t = r_t (x) ... (x) r_1 (x) q0."""
    B, T, H, _ = r_all.shape
    cur = r_all
    offset = 1
    while offset < T:
        cur = torch.cat([cur[:, :offset], quat_mul(cur[:, offset:], cur[:, :-offset])], dim=1)
        offset <<= 1
    return quat_mul(cur, q0.unsqueeze(1).expand(B, T, H, 4))


def dual_quat_mul(
    ar: torch.Tensor, ad: torch.Tensor, br: torch.Tensor, bd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact associative dual-quaternion product: (ar + e ad)(br + e bd) = ar*br + e(ar*bd + ad*br)."""
    return quat_mul(ar, br), quat_mul(ar, bd) + quat_mul(ad, br)


def dual_quat_scan_parallel(
    rr_all: torch.Tensor, rd_all: torch.Tensor, qr0: torch.Tensor, qd0: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) Hillis-Steele parallel prefix product for body-frame SE(3) kinematics:
    q_t = q_{t-1} (x) r_t  =>  q_t = q0 (x) r_1 (x) ... (x) r_t.
    """
    B, T, H, _ = rr_all.shape
    cr, cd = rr_all, rd_all
    offset = 1
    while offset < T:
        pr, pd = dual_quat_mul(cr[:, :-offset], cd[:, :-offset], cr[:, offset:], cd[:, offset:])
        cr = torch.cat([cr[:, :offset], pr], dim=1)
        cd = torch.cat([cd[:, :offset], pd], dim=1)
        offset <<= 1
    qr0_e = qr0.unsqueeze(1).expand(B, T, H, 4)
    qd0_e = qd0.unsqueeze(1).expand(B, T, H, 4)
    return dual_quat_mul(qr0_e, qd0_e, cr, cd)


def pose_to_dual_quat(qr: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert unit rotation quaternion qr [..., 4] and world translation p [..., 3] to dual quaternion (qr, qd)."""
    p_pure = torch.cat([torch.zeros_like(p[..., :1]), p], dim=-1)
    qd = 0.5 * quat_mul(p_pure, qr)
    return qr, qd


def dual_quat_to_pose(qr: torch.Tensor, qd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Double-cover gauge-invariant readout: (qr, qd) -> (R9 [..., 9], p3 [..., 3])."""
    R9 = quat_to_even_rot9(qr)
    p3 = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]
    return R9, p3


# ======================== 2. Production Spinor & SE(3) Layers ========================
class LieSpin3Layer(nn.Module):
    """Exact Lie-exp Spin(3) layer with O(log T) parallel scan & O(1) recurrent step()."""

    def __init__(self, in_dim: int, n_heads: int = 4, even_readout: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.n_heads = n_heads
        self.even_readout = even_readout
        self.v_proj = nn.Linear(in_dim, 3 * n_heads)
        nn.init.normal_(self.v_proj.weight, std=0.05)
        nn.init.zeros_(self.v_proj.bias)
        q0 = torch.zeros(n_heads, 4)
        q0[:, 0] = 1.0
        self.q0 = nn.Parameter(q0)
        out_in = (9 if even_readout else 4) * n_heads
        self.out_proj = nn.Linear(out_in, in_dim)

    def init_state(self, batch_size: int) -> torch.Tensor:
        return F.normalize(self.q0, dim=-1, eps=1e-6).unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        v = self.v_proj(x_seq).view(B, T, self.n_heads, 3)
        r_all = lie_exp_rotor(v)
        q_seq = quat_scan_parallel(r_all, self.init_state(B))
        feat = quat_to_even_rot9(q_seq) if self.even_readout else q_seq
        return self.out_proj(feat.reshape(B, T, -1))

    def step(self, x_t: torch.Tensor, q_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_t.shape[0]
        v = self.v_proj(x_t).view(B, self.n_heads, 3)
        q_next = quat_mul(lie_exp_rotor(v), q_prev)
        feat = quat_to_even_rot9(q_next) if self.even_readout else q_next
        return self.out_proj(feat.reshape(B, -1)), q_next


class DualQuatSE3Layer(nn.Module):
    """Exact SE(3) Dual-Quaternion Spinor Layer (8D/head: q_r in Spin(3), q_d in R^4).
    - Exact O(log T) associative parallel scan in `forward()`
    - Exact O(1) recurrent `step()` at inference (`forward() == step()` to <1e-5)
    - Double-cover gauge-invariant readout: `(R(q_r), p = 2 Im(q_d q_r*))`
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.n_heads = n_heads
        self.w_proj = nn.Linear(in_dim, 3 * n_heads)
        self.v_proj = nn.Linear(in_dim, 3 * n_heads)
        nn.init.normal_(self.w_proj.weight, std=0.05)
        nn.init.zeros_(self.w_proj.bias)
        nn.init.normal_(self.v_proj.weight, std=0.05)
        nn.init.zeros_(self.v_proj.bias)
        self.out_proj = nn.Linear(12 * n_heads, in_dim)

    def _step_dual_rotor(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape[:-1]
        w = self.w_proj(x).view(*shape, self.n_heads, 3)
        v = self.v_proj(x).view(*shape, self.n_heads, 3)
        rr = lie_exp_rotor(w)
        v_pure = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
        rd = 0.5 * quat_mul(rr, v_pure)
        return rr, rd

    def _readout(self, qr: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        R9, p3 = dual_quat_to_pose(qr, qd)
        feat = torch.cat([R9, p3], dim=-1)
        return self.out_proj(feat.reshape(*qr.shape[:-2], -1))

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qr0 = torch.zeros(batch_size, self.n_heads, 4, device=device, dtype=dtype)
        qr0[..., 0] = 1.0
        qd0 = torch.zeros(batch_size, self.n_heads, 4, device=device, dtype=dtype)
        return qr0, qd0

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B = x_seq.shape[0]
        rr, rd = self._step_dual_rotor(x_seq)
        qr0, qd0 = self.init_state(B, x_seq.device, x_seq.dtype)
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0, qd0)
        return self._readout(qr_seq, qd_seq)

    def step(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        qr_prev, qd_prev = state
        rr, rd = self._step_dual_rotor(x_t)
        qr_next, qd_next = dual_quat_mul(qr_prev, qd_prev, rr, rd)
        return self._readout(qr_next, qd_next), (qr_next, qd_next)


class ClosedLoopDualQuatSE3Layer(nn.Module):
    """Neural VIO / SE(3) Filter: Dual-Quaternion dead-reckoning + learned sparse landmark fusion gate.

    At every step t:
      1. Predict:  (qr_pred, qd_pred) = (qr_{t-1}, qd_{t-1}) (x) r_t(x_t)
      2. Optional sparse correction when `anchor_mask[:, t] > 0`:
         - Learns a per-head Kalman-like fusion gain `gamma_t in (0, 1)` from `(x_t, innovation)`.
         - Performs double-cover hemisphere-aligned NLERP on Spin(3) for orientation and linear
           fusion on R^3 for world position, then converts back to exact unit dual quaternion!
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.n_heads = n_heads
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_heads)
        # Map anchor observation feature -> per-head anchor rotation (4D quat) & world position (3D)
        self.anchor_q_proj = nn.Linear(in_dim, 4 * n_heads)
        self.anchor_p_proj = nn.Linear(in_dim, 3 * n_heads)
        # Learned Kalman-like fusion gains (separate for rotation and translation)
        self.gain_r = nn.Parameter(torch.zeros(n_heads, 1))
        self.gain_p = nn.Parameter(torch.zeros(n_heads, 1))

    def init_state(self, batch_size: int, device=None, dtype=None):
        return self.se3.init_state(batch_size, device=device, dtype=dtype)

    def _fuse(
        self,
        qr_pred: torch.Tensor,
        qd_pred: torch.Tensor,
        anchor_feat: torch.Tensor,
        mask_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # mask_t: [B, 1, 1] in {0, 1}
        B = qr_pred.shape[0]
        q_obs = F.normalize(self.anchor_q_proj(anchor_feat).view(B, self.n_heads, 4), dim=-1, eps=1e-6)
        p_obs = self.anchor_p_proj(anchor_feat).view(B, self.n_heads, 3)

        # Hemisphere align q_obs to qr_pred so NLERP takes shortest geodesic on Spin(3)
        dot = (qr_pred * q_obs).sum(dim=-1, keepdim=True)
        q_obs_aligned = torch.where(dot < 0, -q_obs, q_obs)

        gr = torch.sigmoid(self.gain_r).unsqueeze(0) * mask_t  # [B, H, 1]
        gp = torch.sigmoid(self.gain_p).unsqueeze(0) * mask_t  # [B, H, 1]

        qr_fused = F.normalize((1.0 - gr) * qr_pred + gr * q_obs_aligned, dim=-1, eps=1e-6)
        p_pred = 2.0 * quat_mul(qd_pred, quat_conj(qr_pred))[..., 1:]
        p_fused = (1.0 - gp) * p_pred + gp * p_obs
        return pose_to_dual_quat(qr_fused, p_fused)

    def step(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        anchor_feat: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        qr_prev, qd_prev = state
        rr, rd = self.se3._step_dual_rotor(x_t)
        qr_next, qd_next = dual_quat_mul(qr_prev, qd_prev, rr, rd)
        if anchor_feat is not None and anchor_mask is not None:
            mask_t = anchor_mask.view(-1, 1, 1)
            qr_next, qd_next = self._fuse(qr_next, qd_next, anchor_feat, mask_t)
        return self.se3._readout(qr_next, qd_next), (qr_next, qd_next)

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor_seq: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if anchor_seq is None or anchor_mask is None:
            return self.se3(x_seq)
        B, T, _ = x_seq.shape
        rr, rd = self.se3._step_dual_rotor(x_seq)
        qr, qd = self.init_state(B, x_seq.device, x_seq.dtype)
        outs = []
        for t in range(T):
            qr, qd = dual_quat_mul(qr, qd, rr[:, t], rd[:, t])
            m = anchor_mask[:, t].view(B, 1, 1)
            qr, qd = self._fuse(qr, qd, anchor_seq[:, t], m)
            outs.append(self.se3._readout(qr, qd))
        return torch.stack(outs, dim=1)


class SaryuHybridO3SE3Layer(nn.Module):
    """Unified O(d) Reflections (PureHH) || SE(3) Dual-Quaternion Spinor Layer."""

    def __init__(self, in_dim: int = 32, d_hh: int = 16, n_se3_heads: int = 2):
        super().__init__()
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_hh, n_heads=2, n_refl=2)
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_se3_heads)
        self.proj = nn.Linear(d_hh + in_dim, in_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.hh(x_seq), self.se3(x_seq)], dim=-1))


class KalmanDualQuatSE3Layer(nn.Module):
    """Differentiable Neural EKF on SE(3): per-head uncertainty P_t + innovation-gated Kalman gain.

    - Blind step: uncertainty grows (P_r += q_proc_r, P_p += q_proc_p).
    - Landmark step: computes geometric innovation (rotation chord distance + Euclidean pos residual),
      predicts observation noise R_obs = softplus(MLP(innov, P)), applies K = P / (P + R_obs), and
      updates P <- (1 - K) * P. Automatically trusts good fixes after blackouts & rejects outliers.
    """

    def __init__(self, in_dim: int = 32, n_heads: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.n_heads = n_heads
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_heads)
        self.anchor_q_proj = nn.Linear(in_dim, 4 * n_heads)
        self.anchor_p_proj = nn.Linear(in_dim, 3 * n_heads)
        self.log_q_r = nn.Parameter(torch.full((n_heads, 1), -2.5))
        self.log_q_p = nn.Parameter(torch.full((n_heads, 1), -2.5))
        self.r_net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.r_net[-1].bias)

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qr0, qd0 = self.se3.init_state(batch_size, device=device, dtype=dtype)
        pr0 = torch.full((batch_size, self.n_heads, 1), 0.05, device=device, dtype=dtype)
        pp0 = torch.full((batch_size, self.n_heads, 1), 0.05, device=device, dtype=dtype)
        return qr0, qd0, pr0, pp0

    def _kalman_step(
        self,
        qr: torch.Tensor,
        qd: torch.Tensor,
        pr: torch.Tensor,
        pp: torch.Tensor,
        rr_t: torch.Tensor,
        rd_t: torch.Tensor,
        anchor_t: torch.Tensor,
        mask_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = qr.shape[0]
        q_proc_r = F.softplus(self.log_q_r).unsqueeze(0)
        q_proc_p = F.softplus(self.log_q_p).unsqueeze(0)

        qr, qd = dual_quat_mul(qr, qd, rr_t, rd_t)
        pr = pr + q_proc_r
        pp = pp + q_proc_p

        q_obs = F.normalize(self.anchor_q_proj(anchor_t).view(B, self.n_heads, 4), dim=-1, eps=1e-6)
        p_obs = self.anchor_p_proj(anchor_t).view(B, self.n_heads, 3)

        dot = (qr * q_obs).sum(dim=-1, keepdim=True)
        q_obs_a = torch.where(dot < 0, -q_obs, q_obs)
        p_pred = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]

        innov_r = 1.0 - dot.abs().clamp(0.0, 1.0)
        innov_p = (p_obs - p_pred).norm(dim=-1, keepdim=True)
        r_raw = self.r_net(torch.cat([innov_r, innov_p, pr.clamp_max(5.0), pp.clamp_max(5.0)], dim=-1))
        R_r = F.softplus(r_raw[..., 0:1]) + 1e-4
        R_p = F.softplus(r_raw[..., 1:2]) + 1e-4

        Kr = (pr / (pr + R_r)) * mask_t
        Kp = (pp / (pp + R_p)) * mask_t

        qr = F.normalize((1.0 - Kr) * qr + Kr * q_obs_a, dim=-1, eps=1e-6)
        p_fused = (1.0 - Kp) * p_pred + Kp * p_obs
        qr, qd = pose_to_dual_quat(qr, p_fused)
        return qr, qd, (1.0 - Kr) * pr, (1.0 - Kp) * pp

    def step(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        anchor_t: torch.Tensor,
        mask_t: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        rr_t, rd_t = self.se3._step_dual_rotor(x_t)
        qr, qd, pr, pp = self._kalman_step(*state, rr_t, rd_t, anchor_t, mask_t.view(-1, 1, 1))
        return self.se3._readout(qr, qd), (qr, qd, pr, pp)

    def forward(
        self, x_seq: torch.Tensor, anchor_seq: torch.Tensor, anchor_mask: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x_seq.shape
        rr, rd = self.se3._step_dual_rotor(x_seq)
        qr, qd, pr, pp = self.init_state(B, x_seq.device, x_seq.dtype)
        outs = []
        for t in range(T):
            qr, qd, pr, pp = self._kalman_step(
                qr, qd, pr, pp, rr[:, t], rd[:, t], anchor_seq[:, t], anchor_mask[:, t].view(B, 1, 1)
            )
            outs.append(self.se3._readout(qr, qd))
        return torch.stack(outs, dim=1)


class ObjectCentricSE3Matrix2D(nn.Module):
    """Object-Centric 3D Scene Memory binding Dual-Quat SE(3) ego-pose to Matrix2D associative storage.

    - Tracks ego-pose T_ego(t) via exact O(log T) parallel Dual-Quat SE(3) scan (or O(1) step()).
    - Lifts local ego-frame object observations into WORLD frame (T_world = T_ego o T_local) and
      writes them into Matrix2D (d_k x 12) keyed by object key.
    - On query, recalls world pose from Matrix2D and transforms back into the robot's CURRENT ego
      frame via exact SE(3) inverse (T_rel = T_ego^{-1} o T_world).
    """

    def __init__(self, in_dim: int = 32, d_k: int = 8):
        super().__init__()
        self.in_dim = in_dim
        self.d_k = d_k
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=2)
        self.obj_q_proj = nn.Linear(in_dim, 4)
        self.obj_p_proj = nn.Linear(in_dim, 3)
        self.k_proj = nn.Linear(in_dim, d_k)
        self.q_proj = nn.Linear(in_dim, d_k)
        self.b_proj = nn.Linear(in_dim, 1)
        self.out_proj = nn.Linear(12 + in_dim, in_dim)

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qr0, qd0 = self.se3.init_state(batch_size, device=device, dtype=dtype)
        S0 = torch.zeros(batch_size, self.d_k, 12, device=device, dtype=dtype)
        return qr0, qd0, S0

    def step(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B = x_t.shape[0]
        qr_prev, qd_prev, S_prev = state
        ego_feat, (qr, qd) = self.se3.step(x_t, (qr_prev, qd_prev))

        eq_r, eq_d = qr[:, 0], qd[:, 0]
        R_ego = quat_to_even_rot9(eq_r).view(B, 3, 3)
        p_ego = 2.0 * quat_mul(eq_d, quat_conj(eq_r))[..., 1:]

        oq = F.normalize(self.obj_q_proj(x_t), dim=-1, eps=1e-6)
        R_loc = quat_to_even_rot9(oq).view(B, 3, 3)
        p_loc = self.obj_p_proj(x_t)
        R_world = torch.bmm(R_ego, R_loc).reshape(B, 9)
        p_world = p_ego + torch.bmm(R_ego, p_loc.unsqueeze(-1)).squeeze(-1)
        vt = torch.cat([R_world, p_world], dim=-1)

        kt = F.normalize(self.k_proj(x_t), dim=-1, eps=1e-6)
        qt = F.normalize(self.q_proj(x_t), dim=-1, eps=1e-6)
        bt = torch.sigmoid(self.b_proj(x_t)).unsqueeze(-1)
        kS = torch.bmm(kt.unsqueeze(1), S_prev)
        S_next = S_prev + bt * torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1) - kS)
        rec = torch.bmm(qt.unsqueeze(1), S_next).squeeze(1)

        R_rec = rec[..., :9].view(B, 3, 3)
        p_rec = rec[..., 9:]
        R_ego_T = R_ego.transpose(-1, -2)
        R_rel = torch.bmm(R_ego_T, R_rec).reshape(B, 9)
        p_rel = torch.bmm(R_ego_T, (p_rec - p_ego).unsqueeze(-1)).squeeze(-1)
        rel_pose = torch.cat([R_rel, p_rel], dim=-1)
        return self.out_proj(torch.cat([rel_pose, ego_feat], dim=-1)), (qr, qd, S_next)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        rr, rd = self.se3._step_dual_rotor(x_seq)
        qr0, qd0 = self.se3.init_state(B, x_seq.device, x_seq.dtype)
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0, qd0)
        ego_feat = self.se3._readout(qr_seq, qd_seq)

        eq_r, eq_d = qr_seq[:, :, 0], qd_seq[:, :, 0]
        R_ego = quat_to_even_rot9(eq_r).view(B, T, 3, 3)
        p_ego = 2.0 * quat_mul(eq_d, quat_conj(eq_r))[..., 1:]

        oq = F.normalize(self.obj_q_proj(x_seq), dim=-1, eps=1e-6)
        R_loc = quat_to_even_rot9(oq).view(B, T, 3, 3)
        p_loc = self.obj_p_proj(x_seq)
        R_world = torch.matmul(R_ego, R_loc).reshape(B, T, 9)
        p_world = p_ego + torch.matmul(R_ego, p_loc.unsqueeze(-1)).squeeze(-1)
        val_world = torch.cat([R_world, p_world], dim=-1)

        k = F.normalize(self.k_proj(x_seq), dim=-1, eps=1e-6)
        q = F.normalize(self.q_proj(x_seq), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.b_proj(x_seq))
        S = torch.zeros(B, self.d_k, 12, device=x_seq.device, dtype=x_seq.dtype)
        recalls = []
        for t in range(T):
            kt = k[:, t]
            vt = val_world[:, t]
            bt = beta[:, t].unsqueeze(-1)
            kS = torch.bmm(kt.unsqueeze(1), S)
            S = S + bt * torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1) - kS)
            recalls.append(torch.bmm(q[:, t].unsqueeze(1), S).squeeze(1))
        rec_world = torch.stack(recalls, dim=1)

        R_rec = rec_world[..., :9].view(B, T, 3, 3)
        p_rec = rec_world[..., 9:]
        R_ego_T = R_ego.transpose(-1, -2)
        R_rel = torch.matmul(R_ego_T, R_rec).reshape(B, T, 9)
        p_rel = torch.matmul(R_ego_T, (p_rec - p_ego).unsqueeze(-1)).squeeze(-1)
        return self.out_proj(torch.cat([R_rel, p_rel, ego_feat], dim=-1))


class ContactGatedSE3Layer(nn.Module):
    """Hybrid Non-Smooth Contact Layer: PureHH (hidden contact mode) -> Compliance Gate -> Dual-Quat SE(3).

    - `PureHH` tracks the hidden non-commutative discrete contact state machine (FREE / SLIP / JAM).
    - A compact MLP maps `h_mode` -> per-head compliance/slip gates `(gw, gv) in (0, 1)` that modulate
      the Lie-algebra twists `(w, v)` BEFORE exact `O(log T)` parallel Dual-Quat SE(3) scan.
    - Both stages stay parallel-scannable in training and exact O(1) `step()` at inference (<1e-5 parity).
    """

    def __init__(self, in_dim: int = 32, d_hh: int = 16, n_se3_heads: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.d_hh = d_hh
        self.n_se3_heads = n_se3_heads
        self.hh = PureHouseholderTransportLayer(in_dim=in_dim, mem_dim=d_hh, n_heads=2, n_refl=2)
        self.se3 = DualQuatSE3Layer(in_dim=in_dim, n_heads=n_se3_heads)
        self.gate_net = nn.Sequential(
            nn.Linear(d_hh, 24),
            nn.SiLU(),
            nn.Linear(24, 2 * n_se3_heads),
        )
        self.proj = nn.Linear(d_hh + in_dim, in_dim)

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = device if device is not None else self.proj.weight.device
        h0 = self.hh.init_state(batch_size, dev)
        qr0, qd0 = self.se3.init_state(batch_size, device=dev, dtype=dtype)
        return h0, qr0, qd0

    def step(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B = x_t.shape[0]
        H = self.n_se3_heads
        h_prev, qr_prev, qd_prev = state
        h_mode, h_next = self.hh.step(x_t, h_prev)
        gates = torch.sigmoid(self.gate_net(h_mode)).view(B, H, 2)
        w = self.se3.w_proj(x_t).view(B, H, 3) * gates[..., 0:1]
        v = self.se3.v_proj(x_t).view(B, H, 3) * gates[..., 1:2]
        rr = lie_exp_rotor(w)
        v_pure = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
        rd = 0.5 * quat_mul(rr, v_pure)
        qr_next, qd_next = dual_quat_mul(qr_prev, qd_prev, rr, rd)
        se3_feat = self.se3._readout(qr_next, qd_next)
        return self.proj(torch.cat([h_mode, se3_feat], dim=-1)), (h_next, qr_next, qd_next)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        H = self.n_se3_heads
        h_mode = self.hh(x_seq)
        gates = torch.sigmoid(self.gate_net(h_mode)).view(B, T, H, 2)
        w = self.se3.w_proj(x_seq).view(B, T, H, 3) * gates[..., 0:1]
        v = self.se3.v_proj(x_seq).view(B, T, H, 3) * gates[..., 1:2]
        rr = lie_exp_rotor(w)
        v_pure = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
        rd = 0.5 * quat_mul(rr, v_pure)
        qr0, qd0 = self.se3.init_state(B, x_seq.device, x_seq.dtype)
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0, qd0)
        se3_feat = self.se3._readout(qr_seq, qd_seq)
        return self.proj(torch.cat([h_mode, se3_feat], dim=-1))


def rot9_to_quat(R9: torch.Tensor) -> torch.Tensor:
    """Exact 4-branch Shepperd extraction: flattened 3x3 SO(3) matrix [..., 9] -> unit quaternion [..., 4]."""
    R = R9.reshape(-1, 3, 3)
    q0 = torch.stack([
        1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2],
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], dim=-1)
    q1 = torch.stack([
        R[:, 2, 1] - R[:, 1, 2],
        1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2],
        R[:, 0, 1] + R[:, 1, 0],
        R[:, 0, 2] + R[:, 2, 0],
    ], dim=-1)
    q2 = torch.stack([
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 0, 1] + R[:, 1, 0],
        1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2],
        R[:, 1, 2] + R[:, 2, 1],
    ], dim=-1)
    q3 = torch.stack([
        R[:, 1, 0] - R[:, 0, 1],
        R[:, 0, 2] + R[:, 2, 0],
        R[:, 1, 2] + R[:, 2, 1],
        1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2],
    ], dim=-1)
    qs = torch.stack([q0, q1, q2, q3], dim=1)
    best = qs.norm(dim=-1).argmax(dim=-1)
    q = qs[torch.arange(qs.shape[0], device=R9.device), best]
    return F.normalize(q, dim=-1, eps=1e-6).view(*R9.shape[:-1], 4)


class DirectGaugeDualQuatSE3(nn.Module):
    """Direct-Gauge Dual-Quaternion SE(3) Integrator (eliminates small-angle scale ambiguity!).

    Reads `(R(q_r), p(q_r, q_d))` directly on the exact unit-scale SE(3) manifold with NO
    unconstrained linear readout rescaling, preventing `sin(c*theta)/c ~ theta` wrap-around
    drift on real high-rate (20-200 Hz) drone/robot sensor trajectories.
    """

    def __init__(self, in_dim: int = 6):
        super().__init__()
        self.w_cal = nn.Linear(in_dim, 3)
        self.v_cal = nn.Linear(in_dim, 3)
        nn.init.normal_(self.w_cal.weight, std=0.1)
        nn.init.zeros_(self.w_cal.bias)
        nn.init.normal_(self.v_cal.weight, std=0.1)
        nn.init.zeros_(self.v_cal.bias)

    def init_state(self, batch_size: int, device=None, dtype=None) -> tuple[torch.Tensor, torch.Tensor]:
        qr0 = torch.zeros(batch_size, 4, device=device, dtype=dtype)
        qr0[:, 0] = 1.0
        qd0 = torch.zeros(batch_size, 4, device=device, dtype=dtype)
        return qr0, qd0

    def step(
        self, obs_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        qr_prev, qd_prev = state
        w = self.w_cal(obs_t)
        v = self.v_cal(obs_t)
        rr = lie_exp_rotor(w)
        rd = 0.5 * quat_mul(rr, torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1))
        qr_next, qd_next = dual_quat_mul(qr_prev, qd_prev, rr, rd)
        return dual_quat_to_pose(qr_next, qd_next), (qr_next, qd_next)

    def forward(self, obs_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs_seq.shape[0]
        w = self.w_cal(obs_seq).unsqueeze(2)
        v = self.v_cal(obs_seq).unsqueeze(2)
        rr = lie_exp_rotor(w)
        rd = 0.5 * quat_mul(rr, torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1))
        qr0, qd0 = self.init_state(B, obs_seq.device, obs_seq.dtype)
        qr_seq, qd_seq = dual_quat_scan_parallel(rr, rd, qr0.unsqueeze(1), qd0.unsqueeze(1))
        return dual_quat_to_pose(qr_seq[:, :, 0], qd_seq[:, :, 0])


class DirectGaugeKalmanSE3(nn.Module):
    """Direct-Gauge Neural EKF on SE(3) (158 params): exact unit-scale manifold readout +
    per-step uncertainty P_t + innovation-gated Kalman outlier rejection.
    """

    def __init__(self, in_dim: int = 6):
        super().__init__()
        self.w_cal = nn.Linear(in_dim, 3)
        self.v_cal = nn.Linear(in_dim, 3)
        nn.init.normal_(self.w_cal.weight, std=0.1)
        nn.init.zeros_(self.w_cal.bias)
        nn.init.normal_(self.v_cal.weight, std=0.1)
        nn.init.zeros_(self.v_cal.bias)
        self.log_q_r = nn.Parameter(torch.tensor([-3.0]))
        self.log_q_p = nn.Parameter(torch.tensor([-3.0]))
        self.r_net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.r_net[-1].bias)

    def init_state(self, batch_size: int, device=None, dtype=None):
        qr0 = torch.zeros(batch_size, 4, device=device, dtype=dtype)
        qr0[:, 0] = 1.0
        qd0 = torch.zeros(batch_size, 4, device=device, dtype=dtype)
        pr0 = torch.full((batch_size, 1), 0.02, device=device, dtype=dtype)
        pp0 = torch.full((batch_size, 1), 0.02, device=device, dtype=dtype)
        return qr0, qd0, pr0, pp0

    def step(self, obs_t: torch.Tensor, state, anc_t: torch.Tensor, mask_t: torch.Tensor):
        qr, qd, pr, pp = state
        w = self.w_cal(obs_t)
        v = self.v_cal(obs_t)
        rr = lie_exp_rotor(w)
        rd = 0.5 * quat_mul(rr, torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1))
        qr, qd = dual_quat_mul(qr, qd, rr, rd)
        pr = pr + F.softplus(self.log_q_r).view(1, 1)
        pp = pp + F.softplus(self.log_q_p).view(1, 1)

        m = mask_t.view(-1, 1)
        q_obs = rot9_to_quat(anc_t[..., :9])
        p_obs = anc_t[..., 9:]
        dot = (qr * q_obs).sum(dim=-1, keepdim=True)
        q_obs_a = torch.where(dot < 0, -q_obs, q_obs)
        p_pred = 2.0 * quat_mul(qd, quat_conj(qr))[..., 1:]

        innov_r = 1.0 - dot.abs().clamp(0.0, 1.0)
        innov_p = (p_obs - p_pred).norm(dim=-1, keepdim=True)
        r_raw = self.r_net(torch.cat([innov_r, innov_p, pr.clamp_max(5.0), pp.clamp_max(5.0)], dim=-1))
        R_r = F.softplus(r_raw[..., 0:1]) + 1e-4
        R_p = F.softplus(r_raw[..., 1:2]) + 1e-4

        Kr = (pr / (pr + R_r)) * m
        Kp = (pp / (pp + R_p)) * m
        qr = F.normalize((1.0 - Kr) * qr + Kr * q_obs_a, dim=-1, eps=1e-6)
        p_fused = (1.0 - Kp) * p_pred + Kp * p_obs
        qr, qd = pose_to_dual_quat(qr, p_fused)
        return dual_quat_to_pose(qr, qd), (qr, qd, (1.0 - Kr) * pr, (1.0 - Kp) * pp)

    def forward(
        self, obs_seq: torch.Tensor, anc_seq: torch.Tensor, mask_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = obs_seq.shape
        st = self.init_state(B, obs_seq.device, obs_seq.dtype)
        Rs_out, ps_out = [], []
        for t in range(T):
            (R9, p3), st = self.step(obs_seq[:, t], st, anc_seq[:, t], mask_seq[:, t])
            Rs_out.append(R9)
            ps_out.append(p3)
        return torch.stack(Rs_out, dim=1), torch.stack(ps_out, dim=1)

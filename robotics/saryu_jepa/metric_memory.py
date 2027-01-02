"""
2nd-Order Full-Matrix Inverse-Metric Fast-Weight Memory (PriorDampedMetricMatrix2D) and
Right-Frame Learned Gauge Connection (RightFrameGaugeConnection).

Verified in #80-#82:
  - PriorDampedMetricMatrix2D maintains (S_t, P_t) in R^{d_v x d_k} x SPD(d_k) via
    exact O(1) Sherman-Morrison updates with prior-anchored inverse-metric damping
    (covariance-space shrinkage):
        P_t = lam * (P_{t-1} - g_t (k_t^T P_{t-1})) + (1 - lam) * P_0
    preserving strict positive-definiteness with uniform bounds (1-lam)*P_0 <= P_t <= P_0 = (1/eps)I
    even under rank-deficient null-space keys over T = 2,048+ steps (#82B).
  - Provides an unsupervised query-uncertainty proxy sigma^2(q) = q^T P_t q
    (Spearman r = +0.704 with true error on 16D nonlinear latent tasks, #82C)
    and largest-variance-direction active probing via the largest eigenvector of P_t (#80A).
  - RightFrameGaugeConnection learns a skew-symmetric Lie-algebra connection
    A(x_t) in so(d) and transports an orthonormal frame via right-multiplication
    G_t = G_{t-1} exp(A(x_t)) (18p -> 0.06 deg at 8x on curved S^2 holonomy, #80C/#82D).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorDampedMetricMatrix2D(nn.Module):
    """
    2nd-Order Full-Matrix Inverse-Metric Fast-Weight Memory with Prior Damping.

    State:
      S: (B, d_v, d_k) fast-weight associative matrix
      P: (B, d_k, d_k) inverse metric tensor in SPD(d_k), bounded by P_0 = (1/eps) I

    Provides:
      - step(k_t, v_t, q_t, state, write_mask=None) -> (r_t, unc_t, new_state)
      - forward(k_seq, v_seq, q_seq, write_mask=None) -> (r_seq, unc_seq, final_state)
      - forward_parallel_redheffer(k_seq, v_seq, q_seq) -> (r_seq, unc_seq, final_state) via O(log T) Redheffer scan
      - active_probe_direction(P) -> largest eigenvector of P (largest-variance-direction probing)
    """

    def __init__(self, d_k: int = 12, d_v: int = 8, init_lam: float = 0.92, init_eps: float = 0.2):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        # Map lam into (0.5, 0.999)
        p_lam = max(1e-3, min(1.0 - 1e-3, (init_lam - 0.5) / 0.499))
        self.lam_logit = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(p_lam)))))
        # Map eps via softplus + 1e-3
        self.eps_raw = nn.Parameter(torch.tensor(float(torch.log(torch.expm1(torch.tensor(max(init_eps - 1e-3, 1e-3)))))))

    @property
    def lam(self) -> torch.Tensor:
        return 0.5 + 0.499 * torch.sigmoid(self.lam_logit)

    @property
    def eps(self) -> torch.Tensor:
        return F.softplus(self.eps_raw) + 1e-3

    def init_state(self, batch_size: int, device=None, dtype=None):
        eps = self.eps
        S = torch.zeros(batch_size, self.d_v, self.d_k, device=device, dtype=dtype)
        I = torch.eye(self.d_k, device=device, dtype=dtype)
        P = (I / eps).unsqueeze(0).expand(batch_size, self.d_k, self.d_k).clone()
        return S, P

    def step(self, k_t: torch.Tensor, v_t: torch.Tensor, q_t: torch.Tensor, state, write_mask=None):
        S, P = state
        B = k_t.shape[0]
        lam = self.lam
        eps = self.eps
        P0 = (torch.eye(self.d_k, device=k_t.device, dtype=k_t.dtype) / eps).unsqueeze(0)

        if write_mask is None:
            m = torch.ones(B, 1, device=k_t.device, dtype=k_t.dtype)
        else:
            m = write_mask.view(B, 1).to(dtype=k_t.dtype, device=k_t.device)

        Pk = torch.bmm(P, k_t.unsqueeze(-1)).squeeze(-1)  # (B, d_k)
        denom = lam + (k_t * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        g = (Pk / denom) * m  # (B, d_k)
        pred_v = torch.bmm(S, k_t.unsqueeze(-1)).squeeze(-1)
        err = (v_t - pred_v) * m
        S_new = S + err.unsqueeze(-1) * g.unsqueeze(-2)

        # Prior-anchored inverse-metric damping (covariance-space shrinkage):
        # strictly bounded eigenvalues in [(1-lam)/eps, 1/eps] forever
        P_post = P - g.unsqueeze(-1) * Pk.unsqueeze(-2)
        P_damped = lam * P_post + (1.0 - lam) * P0
        P_damped = 0.5 * (P_damped + P_damped.transpose(-1, -2))
        m3 = m.unsqueeze(-1)
        P_new = m3 * P_damped + (1.0 - m3) * P

        r_t = torch.bmm(S_new, q_t.unsqueeze(-1)).squeeze(-1)
        Pq = torch.bmm(P_new, q_t.unsqueeze(-1)).squeeze(-1)
        unc_t = (q_t * Pq).sum(dim=-1).clamp_min(0.0)
        return r_t, unc_t, (S_new, P_new)

    def forward(self, k_seq: torch.Tensor, v_seq: torch.Tensor, q_seq: torch.Tensor, write_mask=None):
        B, T, _ = k_seq.shape
        state = self.init_state(B, device=k_seq.device, dtype=k_seq.dtype)
        rs, uncs = [], []
        for t in range(T):
            mt = None if write_mask is None else write_mask[:, t]
            r_t, u_t, state = self.step(k_seq[:, t], v_seq[:, t], q_seq[:, t], state, write_mask=mt)
            rs.append(r_t)
            uncs.append(u_t)
        return torch.stack(rs, dim=1), torch.stack(uncs, dim=1), state

    def forward_parallel_redheffer(self, k_seq: torch.Tensor, v_seq: torch.Tensor, q_seq: torch.Tensor):
        """
        Exact O(log T)-depth Redheffer Star-Product parallel prefix scan for PriorDampedMetricMatrix2D.
          Stage 1: Associative contractive Riccati scattering composition (F, Q, J) for P_1..P_T.
                   Every intermediate solve inverts M = I + Q1 @ J2 (eigenvalues >= 1).
          Stage 2: Associative linear affine matrix scan S_t = S_{t-1}(I - k_t g_t^T) + v_t g_t^T.
        """
        B, T, d_k = k_seq.shape
        device, dtype = k_seq.device, k_seq.dtype
        lam = self.lam.to(device=device, dtype=dtype)
        eps = self.eps.to(device=device, dtype=dtype)
        I_k = torch.eye(d_k, device=device, dtype=dtype)
        P0 = I_k / eps
        I_view = I_k.view(1, 1, d_k, d_k)

        sqrt_lam = torch.sqrt(lam)
        F_mat = (sqrt_lam * I_k).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
        Q_mat = ((1.0 - lam) * P0).view(1, 1, d_k, d_k).expand(B, T, d_k, d_k).clone()
        J_mat = (k_seq.unsqueeze(-1) * k_seq.unsqueeze(-2)) / lam

        step = 1
        while step < T:
            F1, Q1, J1 = F_mat[:, :-step], Q_mat[:, :-step], J_mat[:, :-step]
            F2, Q2, J2 = F_mat[:, step:], Q_mat[:, step:], J_mat[:, step:]
            M = I_view + torch.matmul(Q1, J2)
            Minv_F1 = torch.linalg.solve(M, F1)
            Minv_Q1 = torch.linalg.solve(M, Q1)
            F12 = torch.matmul(F2, Minv_F1)
            Q12 = Q2 + torch.matmul(torch.matmul(F2, Minv_Q1), F2.transpose(-1, -2))
            Q12 = 0.5 * (Q12 + Q12.transpose(-1, -2))
            J12 = J1 + torch.matmul(F1.transpose(-1, -2), torch.matmul(J2, Minv_F1))
            J12 = 0.5 * (J12 + J12.transpose(-1, -2))
            F_mat = torch.cat([F_mat[:, :step], F12], dim=1)
            Q_mat = torch.cat([Q_mat[:, :step], Q12], dim=1)
            J_mat = torch.cat([J_mat[:, :step], J12], dim=1)
            step *= 2

        A0 = (eps * I_k).view(1, 1, d_k, d_k) + J_mat
        A0inv_FT = torch.linalg.solve(A0, F_mat.transpose(-1, -2))
        P_all = Q_mat + torch.matmul(F_mat, A0inv_FT)
        P_all = 0.5 * (P_all + P_all.transpose(-1, -2))

        P0_b = P0.view(1, 1, d_k, d_k).expand(B, 1, d_k, d_k)
        P_prev = torch.cat([P0_b, P_all[:, :-1]], dim=1)

        Pk = torch.matmul(P_prev, k_seq.unsqueeze(-1)).squeeze(-1)
        denom = lam + (k_seq * Pk).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        g = Pk / denom

        A_s = I_view - k_seq.unsqueeze(-1) * g.unsqueeze(-2)
        U_s = v_seq.unsqueeze(-1) * g.unsqueeze(-2)
        step = 1
        while step < T:
            A_l, A_r = A_s[:, :-step], A_s[:, step:]
            U_l, U_r = U_s[:, :-step], U_s[:, step:]
            A_s = torch.cat([A_s[:, :step], torch.matmul(A_l, A_r)], dim=1)
            U_s = torch.cat([U_s[:, :step], torch.matmul(U_l, A_r) + U_r], dim=1)
            step *= 2

        S_all = U_s
        r_all = torch.matmul(S_all, q_seq.unsqueeze(-1)).squeeze(-1)
        Pq = torch.matmul(P_all, q_seq.unsqueeze(-1)).squeeze(-1)
        unc_all = (q_seq * Pq).sum(dim=-1).clamp_min(0.0)
        return r_all, unc_all, (S_all[:, -1], P_all[:, -1])

    @staticmethod
    def active_probe_direction(P: torch.Tensor) -> torch.Tensor:
        """Return unit eigenvector of P with largest eigenvalue (largest-variance-direction probing)."""
        _, evecs = torch.linalg.eigh(P)
        return evecs[..., :, -1]


class RightFrameGaugeConnection(nn.Module):
    """
    Right-multiplied learned gauge connection on SO(d_fiber):
      A(x_t) = sum_a phi_a(x_t) T_a in so(d_fiber)
      G_t = G_{t-1} exp(A(x_t)) in SO(d_fiber)
    Supports O(1)-memory step() and O(log T)-depth parallel prefix scan in forward().
    """

    def __init__(self, d_in: int, d_fiber: int = 3, d_out: int = 3):
        super().__init__()
        self.d_fiber = d_fiber
        n_gen = d_fiber * (d_fiber - 1) // 2
        self.conn_net = nn.Linear(d_in, n_gen, bias=False)
        self.e0 = nn.Parameter(torch.randn(d_fiber))
        self.out = nn.Linear(d_fiber, d_out, bias=False)
        idx_i, idx_j = torch.triu_indices(d_fiber, d_fiber, offset=1)
        self.register_buffer("idx_i", idx_i)
        self.register_buffer("idx_j", idx_j)

    def _step_rotations(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_in) -> (..., d_fiber, d_fiber) in SO(d_fiber)
        coeff = self.conn_net(x)
        A = torch.zeros(*x.shape[:-1], self.d_fiber, self.d_fiber, device=x.device, dtype=x.dtype)
        A[..., self.idx_i, self.idx_j] = coeff
        A[..., self.idx_j, self.idx_i] = -coeff
        return torch.matrix_exp(A)

    def init_state(self, batch_size: int, device=None, dtype=None) -> torch.Tensor:
        return torch.eye(self.d_fiber, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, self.d_fiber, self.d_fiber).clone()

    def step(self, x_t: torch.Tensor, G: torch.Tensor):
        step_G = self._step_rotations(x_t)
        G_new = torch.bmm(G, step_G)
        e0 = F.normalize(self.e0, dim=-1)
        vec = torch.einsum("bij,j->bi", G_new, e0)
        return self.out(vec), G_new

    def forward(self, x: torch.Tensor):
        """Associative O(log T)-depth Hillis-Steele parallel prefix scan over SO(d_fiber)."""
        B, T, _ = x.shape
        G = self._step_rotations(x)  # (B, T, d, d)
        step = 1
        while step < T:
            left = G[:, :-step]
            right = G[:, step:]
            prod = torch.matmul(left, right)
            G = torch.cat([G[:, :step], prod], dim=1)
            step *= 2
        e0 = F.normalize(self.e0, dim=-1)
        vec = torch.einsum("btij,j->bti", G, e0)
        return self.out(vec), G[:, -1]

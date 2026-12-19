"""3-Seed Boundary Normalization Control for Nested Tri-Stream (CPU, ~12-14 min).

Directly separates scale calibration vs. dynamic normalization at the L1 -> L2 transfer boundary:
  1. none       : unnormalized transfer (baseline — drifts at T=384)
  2. rmsnorm    : independent per-stream RMSNorm (our proposed rule)
  3. fixed_scale: divide by constant T=24 per-stream RMS (no dynamic per-step rescaling)
  4. clip       : hard clamp(-3.0, 3.0) on fast_int

Trains ONLY on T=24 (3 seeds x 800 steps), evaluates frozen at T=24, 96, 192, 384 (1x -> 16x),
and logs pre- vs. post-boundary norms at T=24 and T=384.
Logs to evidence/results/boundary_norm_control.txt.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evidence.dual_transport_verify import PureHouseholderTransport, make_cb
from evidence.tristream_verify import ContinuousIntegrator
from robotics.saryu_jepa.householder_plus import HouseholderMatrixMemory, _RMSNorm
from scratch.verify_nested_dense import sample_nested_dense


class Nested2BoundaryControl(nn.Module):
    def __init__(self, in_dim: int = 37, stride: int = 4, norm_mode: str = "rmsnorm") -> None:
        super().__init__()
        self.stride = stride
        self.norm_mode = norm_mode

        self.fast_tr = PureHouseholderTransport(in_dim=in_dim, mem_dim=24, n_heads=3, n_refl=2, g_cap=0.0)
        self.fast_int = ContinuousIntegrator(in_dim=in_dim, mem_dim=12, dead=False)
        self.fast_mat = HouseholderMatrixMemory(latent_dim=in_dim, action_dim=7, mem_dim=36, n_layers=1, n_heads=3)
        fast_dim = 24 + 12 + 36  # 72

        if norm_mode == "rmsnorm":
            self.n_tr = _RMSNorm(24)
            self.n_int = _RMSNorm(12)
            self.n_mat = _RMSNorm(36)
        elif norm_mode == "fixed_scale":
            # Fixed constant scales calibrated from T=24 norms (tr~1.85, int~0.85, mat~1.55 RMS)
            self.register_buffer("s_tr", torch.tensor(1.85))
            self.register_buffer("s_int", torch.tensor(0.85))
            self.register_buffer("s_mat", torch.tensor(1.55))

        self.to_slow = nn.Sequential(nn.Linear(in_dim + fast_dim, 24), nn.LayerNorm(24))
        self.slow_tr = PureHouseholderTransport(in_dim=24, mem_dim=24, n_heads=3, n_refl=2, g_cap=0.0)
        self.slow_int = ContinuousIntegrator(in_dim=24, mem_dim=8, dead=False)
        self.slow_mat = HouseholderMatrixMemory(latent_dim=24, action_dim=7, mem_dim=24, n_layers=1, n_heads=3)
        tot_dim = fast_dim + 24 + 8 + 24  # 128

        self.head_fast = nn.Linear(24, 6)
        self.head_macro = nn.Linear(tot_dim, 6)
        self.head_fact = nn.Linear(tot_dim, 4)
        self.head_reg = nn.Linear(tot_dim, 1)

    def _export_boundary(self, tr_s: torch.Tensor, in_s: torch.Tensor, ma_s: torch.Tensor):
        if self.norm_mode == "rmsnorm":
            return self.n_tr(tr_s), self.n_int(in_s), self.n_mat(ma_s)
        if self.norm_mode == "fixed_scale":
            return tr_s / self.s_tr, in_s / self.s_int, ma_s / self.s_mat
        if self.norm_mode == "clip":
            return tr_s, in_s.clamp(-3.0, 3.0), ma_s
        return tr_s, in_s, ma_s

    def forward(self, z_seq: torch.Tensor, return_norms: bool = False):
        B, T, _ = z_seq.shape
        a_zero = torch.zeros(B, T, 7, device=z_seq.device)
        tr_seq = self.fast_tr(z_seq)
        in_seq = self.fast_int(z_seq)
        ma_seq = self.fast_mat(z_seq, a_zero)
        f_raw = torch.cat([tr_seq, in_seq, ma_seq], dim=-1)

        idxs = list(range(self.stride - 1, T - 1, self.stride)) + [T - 1]
        tr_e, in_e, ma_e = self._export_boundary(tr_seq[:, idxs], in_seq[:, idxs], ma_seq[:, idxs])
        f_exp = torch.cat([tr_e, in_e, ma_e], dim=-1)

        s_in = self.to_slow(torch.cat([z_seq[:, idxs, :], f_exp.detach()], dim=-1))
        a_slow = torch.zeros(B, s_in.shape[1], 7, device=z_seq.device)
        s_out = torch.cat([
            self.slow_tr(s_in)[:, -1],
            self.slow_int(s_in)[:, -1],
            self.slow_mat(s_in, a_slow)[:, -1],
        ], dim=-1)

        feat = torch.cat([f_raw[:, -1], s_out], dim=-1)
        out = (
            self.head_fast(tr_seq),
            self.head_macro(feat),
            self.head_fact(feat),
            self.head_reg(feat).squeeze(-1),
        )
        if not return_norms:
            return out
        norms = (
            in_seq[:, idxs].norm(dim=-1).mean().item(),
            in_e.norm(dim=-1).mean().item(),
        )
        return out, norms


def main():
    lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    k_cb = make_cb(12, 12, 201)
    v4_cb = make_cb(4, 12, 302)
    af_cb = make_cb(3, 6, 401)
    am_cb = make_cb(3, 6, 402)
    eval_chs = (6, 24, 48, 96)  # T = 24, 96, 192, 384 (1x, 4x, 8x, 16x)

    log("=== 3-Seed Inter-Level Boundary Normalization Control (Train T=24 -> Eval 24, 96, 192, 384) ===")
    for mode in ("none", "fixed_scale", "clip", "rmsnorm"):
        agg = {c: {"fast": [], "macro": [], "fact": []} for c in eval_chs}
        pre24 = post24 = pre384 = post384 = 0.0
        t0 = time.perf_counter()
        for s in (0, 1, 2):
            torch.manual_seed(s)
            gtr = torch.Generator().manual_seed(s * 100 + 55)
            m = Nested2BoundaryControl(37, stride=4, norm_mode=mode)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sup_idxs = [3, 7, 11, 15, 19, 23, 24]
            for _ in range(800):
                z, yf_seq, ym, yfa, ysum = sample_nested_dense(64, 6, k_cb, v4_cb, af_cb, am_cb, gtr)
                lf_seq, lm, lfa, psum = m(z)
                l_fast = F.cross_entropy(lf_seq[:, sup_idxs].reshape(-1, 6), yf_seq[:, sup_idxs].reshape(-1))
                loss = l_fast + F.cross_entropy(lm, ym) + F.cross_entropy(lfa, yfa) + 2.0 * F.mse_loss(psum, ysum)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

            m.eval()
            with torch.no_grad():
                for n_ch in eval_chs:
                    ze, yfe, yme, yfae, _ = sample_nested_dense(
                        256, n_ch, k_cb, v4_cb, af_cb, am_cb, torch.Generator().manual_seed(8000 + n_ch)
                    )
                    (lfe, lme, lfae, _), (n_pre, n_post) = m(ze, return_norms=True)
                    agg[n_ch]["fast"].append((lfe[:, -1].argmax(-1) == yfe[:, -1]).float().mean().item() * 100.0)
                    agg[n_ch]["macro"].append((lme.argmax(-1) == yme).float().mean().item() * 100.0)
                    agg[n_ch]["fact"].append((lfae.argmax(-1) == yfae).float().mean().item() * 100.0)
                    if n_ch == 6:
                        pre24 += n_pre / 3.0; post24 += n_post / 3.0
                    elif n_ch == 96:
                        pre384 += n_pre / 3.0; post384 += n_post / 3.0

        sec = time.perf_counter() - t0
        log(f"\n  Mode: {mode:11s} ({sec/3:.1f}s/seed) | fast_int norm pre->post: T=24 ({pre24:.2f}->{post24:.2f}), T=384 ({pre384:.2f}->{post384:.2f})")
        for n_ch in eval_chs:
            T_n = n_ch * 4
            log(
                f"    T={T_n:3d} ({T_n//24:2d}x) | Fast={sum(agg[n_ch]['fast'])/3:5.1f}% | "
                f"Macro={sum(agg[n_ch]['macro'])/3:5.1f}% {[round(x,1) for x in agg[n_ch]['macro']]} | "
                f"Fact={sum(agg[n_ch]['fact'])/3:5.1f}%"
            )

    out_path = Path(ROOT) / "evidence" / "results" / "boundary_norm_control.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

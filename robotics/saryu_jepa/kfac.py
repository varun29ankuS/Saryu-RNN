"""Lazy Layer-Wise Kronecker-Factored Natural Gradient (LazyKFAC) for compact Saryu models.

Exploits Saryu's compact hidden widths (d <= 384), where exact d x d covariance whitening
    P = (G + lam I)^{-1/2} @ grad @ (A + lam I)^{-1/2}
takes microseconds on GPU/CPU when covariances are accumulated every `cov_every` steps and
eigendecompositions are refreshed every `inv_every` steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LazyKFAC:
    """Kronecker-factored square-root preconditioner for Linear weights + AdamW for other params."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        momentum: float = 0.90,
        ema: float = 0.95,
        damping: float = 1e-2,
        cov_every: int = 10,
        inv_every: int = 50,
        wd: float = 1e-4,
        max_dim: int = 512,
    ) -> None:
        self.lr = lr
        self.base_lr = lr
        self.momentum = momentum
        self.ema = ema
        self.damping = damping
        self.cov_every = max(1, cov_every)
        self.inv_every = max(1, inv_every)
        self.wd = wd
        self.step_count = 0
        self._hook_tick = 0

        self.linear_layers: list[nn.Linear] = []
        kfac_ids: set[int] = set()
        for m in model.modules():
            if (
                isinstance(m, nn.Linear)
                and m.weight.requires_grad
                and min(m.weight.shape) >= 8
                and max(m.weight.shape) <= max_dim
            ):
                self.linear_layers.append(m)
                kfac_ids.add(id(m.weight))

        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in kfac_ids]
        self.adam = torch.optim.AdamW(other_params, lr=lr, weight_decay=wd) if other_params else None

        self.state: dict[nn.Linear, dict[str, torch.Tensor]] = {}
        self.hooks = []
        for m in self.linear_layers:
            d_out, d_in = m.weight.shape
            dev = m.weight.device
            self.state[m] = {
                "A": torch.eye(d_in, device=dev, dtype=torch.float32) * damping,
                "G": torch.eye(d_out, device=dev, dtype=torch.float32) * damping,
                "A_inv": torch.eye(d_in, device=dev, dtype=torch.float32),
                "G_inv": torch.eye(d_out, device=dev, dtype=torch.float32),
                "buf": torch.zeros_like(m.weight, dtype=torch.float32),
            }
            self.hooks.append(m.register_forward_pre_hook(self._make_fwd_hook(m)))
            self.hooks.append(m.register_full_backward_hook(self._make_bwd_hook(m)))

    def _make_fwd_hook(self, m: nn.Linear):
        def hook(_mod, inp):
            if not torch.is_grad_enabled() or (self._hook_tick % self.cov_every != 0):
                return
            x = inp[0].detach().float().reshape(-1, m.in_features)
            if x.shape[0] > 2048:
                # Subsample large token batches so covariance stays O(1) cost
                idx = torch.randint(0, x.shape[0], (2048,), device=x.device)
                x = x[idx]
            cov = (x.T @ x) / max(1, x.shape[0])
            st = self.state[m]
            if st["A"].device != cov.device:
                st["A"] = st["A"].to(cov.device)
                st["A_inv"] = st["A_inv"].to(cov.device)
            st["A"].mul_(self.ema).add_(cov, alpha=1.0 - self.ema)
        return hook

    def _make_bwd_hook(self, m: nn.Linear):
        def hook(_mod, _gin, gout):
            if self._hook_tick % self.cov_every != 0:
                return
            g = gout[0].detach().float().reshape(-1, m.out_features)
            if g.shape[0] > 2048:
                idx = torch.randint(0, g.shape[0], (2048,), device=g.device)
                g = g[idx]
            cov = (g.T @ g) / max(1, g.shape[0])
            st = self.state[m]
            if st["G"].device != cov.device:
                st["G"] = st["G"].to(cov.device)
                st["G_inv"] = st["G_inv"].to(cov.device)
            st["G"].mul_(self.ema).add_(cov, alpha=1.0 - self.ema)
        return hook

    @staticmethod
    def _inv_sqrt(M: torch.Tensor, damping: float) -> torch.Tensor:
        d = M.shape[0]
        tr_scale = M.diagonal().mean().clamp_min(1e-8)
        M_d = 0.5 * (M + M.T) + (damping * tr_scale) * torch.eye(d, device=M.device, dtype=torch.float32)
        evals, evecs = torch.linalg.eigh(M_d)
        inv_s = evals.clamp_min(1e-10).rsqrt()
        return (evecs * inv_s.unsqueeze(0)) @ evecs.T

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        if self.adam is not None:
            for pg in self.adam.param_groups:
                pg["lr"] = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        for m in self.linear_layers:
            if set_to_none:
                m.weight.grad = None
            elif m.weight.grad is not None:
                m.weight.grad.zero_()
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        recompute = (self.step_count == 1) or (self.step_count % self.inv_every == 0)
        for m in self.linear_layers:
            g = m.weight.grad
            if g is None:
                continue
            st = self.state[m]
            if recompute:
                st["A_inv"] = self._inv_sqrt(st["A"], self.damping)
                st["G_inv"] = self._inv_sqrt(st["G"], self.damping)
            pg = st["G_inv"] @ g.float() @ st["A_inv"]
            rms = pg.pow(2).mean().sqrt().clamp_min(1e-8)
            pg = pg / rms
            buf = st["buf"]
            if buf.device != pg.device:
                buf = buf.to(pg.device)
                st["buf"] = buf
            buf.mul_(self.momentum).add_(pg, alpha=1.0 - self.momentum)
            upd = (1.0 - self.momentum) * pg + self.momentum * buf
            if self.wd > 0:
                m.weight.mul_(1.0 - self.lr * self.wd)
            m.weight.add_(upd.to(m.weight.dtype), alpha=-self.lr)
        if self.adam is not None:
            self.adam.step()
        self._hook_tick += 1

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

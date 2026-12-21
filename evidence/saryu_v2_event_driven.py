"""CPU falsifier: Event-Driven (Surprise-Gated) Nested Saryu vs Fixed-Stride Nested vs Flat.

Task: Irregular-timing macro S3 tracking + filler idle frames (real-world robotics analogy!).
  - Every sequence of length T has random 'idle' frames (token 0, slight noise, no state change)
    interleaved with irregular 'event' frames (tokens 1 or 2 -> S3 generators s1, s2), spaced
    randomly by 1..10 idle frames!
  - Fixed-stride Nested (stride=4) CANNOT align to random event spacing (misses events or ticks on idle!).
  - Event-Driven Nested learns a scalar event/surprise gate p_t = sigmoid(W [x_t, |x_t - x_{t-1}|]):
      Slow PureHH scales its reflection angle by p_t:  beta_eff = p_t * beta_t
      (when p_t -> 0 on idle frames, H = I - 0 = EXACT IDENTITY, zero drift & skippable at inference!).

Evaluates:
  - Train T=32, Eval T=32 (1x) and T=128 (4x length extrapolation, with 2x denser idle filler!)
  - Also measures fraction of steps where p_t > 0.1 (compute savings at inference!).
"""
from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from robotics.saryu_jepa.householder_plus import PureHouseholderTransportLayer

S3_NEXT = torch.tensor([
    [1, 2], [0, 4], [3, 0], [2, 5], [5, 1], [4, 3]
], dtype=torch.long)


def make_irregular_batch(B: int, T: int, event_prob: float = 0.20, noise_std: float = 0.15):
    """Generates continuous 16D observations with irregular S3 events amid noisy idle frames."""
    # Distinct 16D prototypes for idle (0), s1 (1), s2 (2)
    # Use fixed deterministic basis vectors
    ev = torch.zeros(B, T, dtype=torch.long)
    r = torch.rand(B, T)
    is_ev = r < event_prob
    gen = torch.randint(0, 2, (B, T))  # 0 or 1
    ev = torch.where(is_ev, gen + 1, torch.zeros_like(gen))  # 0=idle, 1=s1, 2=s2

    s = torch.zeros(B, dtype=torch.long)
    for t in range(T):
        e_t = ev[:, t]
        s1_mask = (e_t == 1)
        s2_mask = (e_t == 2)
        s = torch.where(s1_mask, S3_NEXT[s, 0], s)
        s = torch.where(s2_mask, S3_NEXT[s, 1], s)

    # Embed into noisy 16D continuous observations (idle frames have drifting slow noise!)
    oh = F.one_hot(ev, num_classes=3).float()
    # Add slow AR(1) background drift to simulate real camera/arm idle motion
    bg = torch.zeros(B, T, 13)
    bg[:, 0] = torch.randn(B, 13) * noise_std
    for t in range(1, T):
        bg[:, t] = 0.92 * bg[:, t - 1] + 0.39 * torch.randn(B, 13) * noise_std
    x = torch.cat([oh + torch.randn_like(oh) * (noise_std * 0.5), bg], dim=-1)  # [B, T, 16]
    return x, s, ev


class FixedStrideNested(nn.Module):
    def __init__(self, d_in=16, d=32, stride=4):
        super().__init__()
        self.stride = stride
        self.in_proj = nn.Linear(d_in, d)
        self.fast = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
        self.slow = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
        self.head = nn.Linear(d, 6)

    def forward(self, x):
        h = self.in_proj(x)
        y1 = self.fast(h)
        y2 = self.slow(y1[:, :: self.stride])
        return self.head(y2[:, -1]), torch.tensor(1.0 / self.stride)


class FlatPureHH(nn.Module):
    def __init__(self, d_in=16, d=32):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d)
        self.core = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
        self.head = nn.Linear(d, 6)

    def forward(self, x):
        y = self.core(self.in_proj(x))
        return self.head(y[:, -1]), torch.tensor(1.0)


class EventDrivenNested(nn.Module):
    """Learns a surprise/event gate p_t in (0, 1) that scales Slow PureHH's reflection angle.
    On idle frames p_t -> 0 => H_t = I (exact identity, zero drift, skippable at inference!).
    """

    def __init__(self, d_in=16, d=32):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d)
        # Surprise gate sees x_t and temporal delta (x_t - x_{t-1})
        self.gate = nn.Sequential(nn.Linear(2 * d_in, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.gate[-1].bias, -1.5)  # start sparse (mostly skip)
        self.slow = PureHouseholderTransportLayer(in_dim=d, mem_dim=d, n_heads=4, n_refl=2)
        self.head = nn.Linear(d, 6)

    def forward(self, x, hard_thresh: float | None = None):
        dx = torch.zeros_like(x)
        dx[:, 1:] = x[:, 1:] - x[:, :-1]
        p = torch.sigmoid(self.gate(torch.cat([x, dx], dim=-1))).squeeze(-1)  # [B, T]
        if hard_thresh is not None:
            # At inference, hard-skip steps where surprise < threshold (zero compute!)
            keep = (p >= hard_thresh).float()
        else:
            keep = p
        h = self.in_proj(x)
        # Uses exact chunk-parallel PureHH with keep=p scaling beta_t -> p_t * beta_t!
        y = self.slow(h, keep=keep)
        active_frac = (p >= 0.2).float().mean()
        return self.head(y[:, -1]), active_frac


def run_arm(kind: str, seed: int, steps: int = 700):
    torch.manual_seed(seed)
    if kind == "fixed_stride":
        m = FixedStrideNested(16, 32, stride=4)
    elif kind == "flat":
        m = FlatPureHH(16, 32)
    else:
        m = EventDrivenNested(16, 32)

    n_p = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(steps):
        x, y, _ = make_irregular_batch(64, 32, event_prob=0.20)
        logits, active = m(x)
        loss = F.cross_entropy(logits, y)
        if kind == "event_driven":
            # Mild L1 sparsity prior encourages skipping idle frames
            loss = loss + 0.05 * active
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    m.eval()
    with torch.no_grad():
        x32, y32, _ = make_irregular_batch(512, 32, event_prob=0.20)
        x128, y128, _ = make_irregular_batch(512, 128, event_prob=0.10)  # 4x longer, 2x sparser!
        if kind == "event_driven":
            l32, a32 = m(x32, hard_thresh=0.2)
            l128, a128 = m(x128, hard_thresh=0.2)
        else:
            l32, a32 = m(x32)
            l128, a128 = m(x128)
        acc32 = (l32.argmax(-1) == y32).float().mean().item() * 100.0
        acc128 = (l128.argmax(-1) == y128).float().mean().item() * 100.0
    return n_p, acc32, acc128, a128.item() * 100.0


def main():
    t0 = time.time()
    print("Irregular-Timing S3 amid Noisy Idle Frames (chance=16.7%) | Train T=32 (20% events), Eval T=128 (10% events)")
    print(f"{'Architecture':<26s} | {'Params':>6s} | {'T=32 (1x)':>10s} | {'T=128 (4x)':>10s} | {'Steps Run @4x':>13s}")
    print("-" * 78)
    for kind, label in [
        ("fixed_stride", "Fixed-Stride Nested (1->4)"),
        ("flat",         "Flat PureHH (every step)"),
        ("event_driven", "Event-Driven Surprise-Gate"),
    ]:
        a32s, a128s, fracs = [], [], []
        np_ = 0
        for seed in (0, 1):
            np_, a32, a128, fr = run_arm(kind, seed)
            a32s.append(a32)
            a128s.append(a128)
            fracs.append(fr)
        print(f"{label:<26s} | {np_/1e3:4.1f}k  | {sum(a32s)/2:8.1f}%  | {sum(a128s)/2:8.1f}%  | {sum(fracs)/2:11.1f}%")
    print(f"\nDone in {time.time()-t0:.1f}s on CPU.")


if __name__ == "__main__":
    main()

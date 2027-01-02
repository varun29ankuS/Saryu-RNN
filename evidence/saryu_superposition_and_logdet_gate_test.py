"""
#86 — Testing Two Hypotheses Inspired by Anthropic (Superposition) & OpenAI (Geometric Spectral Cost):

  #86A — Online De-Superposition Capacity Phase Transition (d_k = 16, d_v = 16):
         Stores N in {4, 8, 12, 16, 20, 24, 32} key-value pairs under pairwise key correlation
         rho in {0.00, 0.70, 0.90} (single online pass, n=256 trials per (N, rho)).
         Compares exact online update laws (zero optimizer noise):
           1. Hebbian / Linear Attention
           2. 1st-Order Delta-Rule (DeltaNet, beta=1.0)
           3. Diagonal Preconditioned Delta-Rule (ICML 2026 diagonal curvature)
           4. Full-Matrix PriorDampedMetricMatrix2D (lam=0.99, eps=0.01 & lam=0.95, eps=0.05)

  #86B — Log-Det Geometric-Cost Event-Gated Memory on Long Redundant Streams (T=256, d_k=12):
         10 novel facts scattered in t in [0..60] + 246 noisy redundant background steps.
         Compares:
           1. Always-Write PriorDampedMetricMatrix2D (256 writes)
           2. Random-Skip Control (matched write count)
           3. Log-Det Geometric-Cost Gate: write iff log(1 + k^T P k / lam) > tau
         Also tests the FALSIFIER: mid-stream value overwrite on an ALREADY-SEEN key
         (pure log-det gate vs combined log-det + prediction-error gate).
"""

import os
import sys
import math
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F


# ======================================================================================
# #86A: Online De-Superposition Capacity Phase Transition
# ======================================================================================

def sample_correlated_kv(B, N, d, rho):
    # Keys with exact expected pairwise correlation rho: k_i = sqrt(rho)*c + sqrt(1-rho)*z_i, L2-normalized
    c = torch.randn(B, 1, d)
    z = torch.randn(B, N, d)
    k = math.sqrt(rho) * c + math.sqrt(1.0 - rho) * z
    k = F.normalize(k, dim=-1, eps=1e-6)
    v = F.normalize(torch.randn(B, N, d), dim=-1, eps=1e-6)
    return k, v


def eval_update_law(k, v, mode):
    B, N, d = k.shape
    S = torch.zeros(B, d, d)
    if mode == "hebbian":
        for t in range(N):
            S = S + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
    elif mode == "delta_1st":
        for t in range(N):
            kt, vt = k[:, t], v[:, t]
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * kt.unsqueeze(-2)
    elif mode == "diag_precond":
        lam, eps = 0.99, 0.01
        h = torch.full((B, d), eps)
        for t in range(N):
            kt, vt = k[:, t], v[:, t]
            h = lam * h + kt * kt + (1.0 - lam) * eps
            g = kt / h
            # Normalize step by 1 / (1 + k^T g) so diagonal step doesn't overshoot
            g = g / (1.0 + (kt * g).sum(dim=-1, keepdim=True))
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
    elif mode in ("metric_99", "metric_95"):
        lam, eps = (0.99, 0.01) if mode == "metric_99" else (0.95, 0.05)
        P0 = (torch.eye(d) / eps).unsqueeze(0)
        P = P0.expand(B, d, d).clone()
        for t in range(N):
            kt, vt = k[:, t], v[:, t]
            Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
            g = Pk / (lam + (kt * Pk).sum(dim=-1, keepdim=True))
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            S = S + (vt - pred).unsqueeze(-1) * g.unsqueeze(-2)
            P = lam * (P - g.unsqueeze(-1) * Pk.unsqueeze(-2)) + (1.0 - lam) * P0
            P = 0.5 * (P + P.transpose(-1, -2))

    # Query all N stored keys
    preds = torch.bmm(k, S.transpose(-1, -2))  # (B, N, d)
    cos = (F.normalize(preds, dim=-1, eps=1e-6) * v).sum(dim=-1)  # (B, N)
    # Top-1 nearest-neighbor retrieval accuracy among the N stored values
    sims = torch.bmm(F.normalize(preds, dim=-1, eps=1e-6), v.transpose(-1, -2))  # (B, N, N)
    nn_acc = (sims.argmax(dim=-1) == torch.arange(N).unsqueeze(0)).float().mean().item() * 100.0
    mean_cos = cos.mean().item()
    return nn_acc, mean_cos


def run_86a():
    print("=" * 98)
    print("#86A — ONLINE DE-SUPERPOSITION CAPACITY PHASE TRANSITION (d_k = d_v = 16, n = 256 trials)")
    print("       Reports Top-1 Retrieval Acc % (Mean Cosine) across N = 4..32 stored items (N > 16 = superposition!)")
    print("=" * 98)
    d = 16
    B = 256
    Ns = [4, 8, 12, 16, 20, 24, 32]
    methods = [
        ("Hebbian (Linear Attn)", "hebbian"),
        ("1st-Order Delta-Rule", "delta_1st"),
        ("Diag-Precond Delta", "diag_precond"),
        ("PriorDampedMetric2D (.95)", "metric_95"),
        ("PriorDampedMetric2D (.99)", "metric_99"),
    ]
    for rho in (0.00, 0.70, 0.90):
        print(f"\n--- Key Pairwise Correlation rho = {rho:.2f} (d_k = 16) ---")
        hdr = f"  {'Method':26s} | " + " | ".join(f"N={N:2d} (cos)" for N in Ns)
        print(hdr)
        for label, mode in methods:
            cells = []
            for N in Ns:
                torch.manual_seed(1000 + int(rho * 100) + N)
                k, v = sample_correlated_kv(B, N, d, rho)
                acc, mc = eval_update_law(k, v, mode)
                cells.append(f"{acc:5.1f}({mc:.2f})")
            print(f"  {label:26s} | " + " | ".join(cells))


# ======================================================================================
# #86B: Log-Det Geometric-Cost Event-Gated Memory on Long Redundant Streams
# ======================================================================================

def run_86b():
    print("\n" + "=" * 98)
    print("#86B — LOG-DET GEOMETRIC-COST EVENT-GATED MEMORY ON LONG REDUNDANT STREAMS (T=256, d_k=12, n=256)")
    print("=" * 98)
    B, T, d_k, d_v = 256, 256, 12, 8
    n_facts = 10
    lam, eps = 0.92, 0.20

    torch.manual_seed(2027)
    # 10 novel fact keys (orthogonalized slightly with noise) + 2 background distractor keys repeated 246x
    fact_k = F.normalize(torch.randn(B, n_facts, d_k), dim=-1)
    fact_v = F.normalize(torch.randn(B, n_facts, d_v), dim=-1)
    bg_k = F.normalize(torch.randn(B, 2, d_k), dim=-1)
    bg_v = F.normalize(torch.randn(B, 2, d_v), dim=-1)

    # Build stream: 10 facts placed at t = 2, 8, 14, ..., 56; all other 246 steps are noisy background
    k_seq = torch.zeros(B, T, d_k)
    v_seq = torch.zeros(B, T, d_v)
    fact_steps = [2 + 6 * i for i in range(n_facts)]
    fact_map = {t: i for i, t in enumerate(fact_steps)}

    for t in range(T):
        if t in fact_map:
            idx = fact_map[t]
            k_seq[:, t] = fact_k[:, idx]
            v_seq[:, t] = fact_v[:, idx]
        else:
            bg_i = t % 2
            k_seq[:, t] = F.normalize(bg_k[:, bg_i] + 0.08 * torch.randn(B, d_k), dim=-1)
            v_seq[:, t] = F.normalize(bg_v[:, bg_i] + 0.08 * torch.randn(B, d_v), dim=-1)

    # Scenario 2 (Falsifier): At t=200, fact 0's VALUE is overwritten (same key fact_k[:, 0], NEW value!)
    k_seq_ov = k_seq.clone()
    v_seq_ov = v_seq.clone()
    new_v0 = F.normalize(-fact_v[:, 0] + 0.2 * torch.randn(B, d_v), dim=-1)
    k_seq_ov[:, 200] = fact_k[:, 0]
    v_seq_ov[:, 200] = new_v0

    def run_stream(ks, vs, gate_mode, tau=0.8, skip_prob=0.0):
        P0 = (torch.eye(d_k) / eps).unsqueeze(0)
        P = P0.expand(B, d_k, d_k).clone()
        S = torch.zeros(B, d_v, d_k)
        writes = 0.0
        rng_g = torch.Generator().manual_seed(77)
        for t in range(T):
            kt, vt = ks[:, t], vs[:, t]
            Pk = torch.bmm(P, kt.unsqueeze(-1)).squeeze(-1)
            qform = (kt * Pk).sum(dim=-1, keepdim=True).clamp_min(0.0)
            pred = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)
            err_norm = (vt - pred).norm(dim=-1, keepdim=True)
            logdet_gain = torch.log1p(qform / lam)  # exact Delta log det P_t magnitude!

            if gate_mode == "always":
                m = torch.ones(B, 1)
            elif gate_mode == "random":
                m = (torch.rand(B, 1, generator=rng_g) > skip_prob).float()
            elif gate_mode == "logdet":
                m = (logdet_gain > tau).float()
            elif gate_mode == "logdet_or_surprise":
                m = ((logdet_gain > tau) | (err_norm > 0.65)).float()

            writes += float(m.mean())
            g = (Pk / (lam + qform)) * m
            S = S + ((vt - pred) * m).unsqueeze(-1) * g.unsqueeze(-2)
            P_post = P - g.unsqueeze(-1) * Pk.unsqueeze(-2)
            P_upd = lam * P_post + (1.0 - lam) * P0
            P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))
            m3 = m.unsqueeze(-1)
            P = m3 * P_upd + (1.0 - m3) * P
        return S, writes

    print("\n--- Scenario 1: Retention of 10 Early Novel Facts After 246 Redundant Background Steps ---")
    for name, mode, tau, sp in [
        ("Always-Write PriorDampedMetric2D", "always", 0.0, 0.0),
        ("Random-Skip Control (~95% skip)", "random", 0.0, 0.95),
        ("Log-Det Gate (tau=0.50)", "logdet", 0.50, 0.0),
        ("Log-Det Gate (tau=1.00)", "logdet", 1.00, 0.0),
        ("Log-Det + Surprise Gate (tau=1.00)", "logdet_or_surprise", 1.00, 0.0),
    ]:
        S, w = run_stream(k_seq, v_seq, mode, tau=tau, skip_prob=sp)
        preds = torch.bmm(fact_k, S.transpose(-1, -2))  # (B, 10, d_v)
        cos = (F.normalize(preds, dim=-1, eps=1e-6) * fact_v).sum(dim=-1).mean().item()
        mse = F.mse_loss(preds, fact_v).item()
        print(f"  {name:38s} | Writes: {w:5.1f}/256 ({100*w/256:4.1f}%) | Fact Cos: {cos:+.3f} | Fact MSE: {mse:.4f}")

    print("\n--- Scenario 2 (FALSIFIER): Mid-Stream Value Overwrite on Already-Seen Key (t=200) ---")
    for name, mode, tau in [
        ("Always-Write PriorDampedMetric2D", "always", 0.0),
        ("Pure Log-Det Gate (tau=1.00) [FALSIFIER]", "logdet", 1.00),
        ("Log-Det + Surprise Gate (tau=1.00)", "logdet_or_surprise", 1.00),
    ]:
        S, w = run_stream(k_seq_ov, v_seq_ov, mode, tau=tau)
        pred_old = torch.bmm(fact_k[:, 1:], S.transpose(-1, -2))
        cos_old = (F.normalize(pred_old, dim=-1, eps=1e-6) * fact_v[:, 1:]).sum(dim=-1).mean().item()
        pred_new0 = torch.bmm(fact_k[:, :1], S.transpose(-1, -2)).squeeze(1)
        cos_new0 = (F.normalize(pred_new0, dim=-1, eps=1e-6) * new_v0).sum(dim=-1).mean().item()
        print(f"  {name:42s} | Writes: {w:5.1f}/256 | Old Facts Cos: {cos_old:+.3f} | Overwritten Fact0 Cos: {cos_new0:+.3f}")


def main():
    t0 = time.perf_counter()
    run_86a()
    run_86b()
    print(f"\n#86 completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

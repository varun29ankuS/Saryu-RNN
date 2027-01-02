# Open Research Problems in Saryu-RNN

This document lists concrete, falsifiable next experiments derived directly from the boundaries and limitations documented in **Paper C (v8)** and **Paper D (v3.1)**. External researchers and autonomous research agents are welcome to test, falsify, or extend any of these.

## 1. GPU Throughput & Work-Efficient Blelloch Kernel for the Redheffer Parallel Scan
- **Context:** `PriorDampedMetricMatrix2D.forward_parallel_redheffer()` (`robotics/saryu_jepa/metric_memory.py`) establishes exact FP32/FP64 forward (`4.29e-6` / `6.66e-15` at `T=2,048`) and gradient parity (`#84B/#84C`) using an `O(log T)`-depth Hillis–Steele scan (`O(T log T d_k^3)` total work).
- **Open Question:** On modern GPUs (T4/A100/H100), at what `(T, d_k, batch_size)` does the Redheffer scan beat sequential step execution in wall-clock forward+backward time and peak VRAM? Does a work-efficient **Blelloch** scan (`O(T d_k^3)` work) or a fused Triton/CUDA kernel for `d_k in {8, 16, 32}` unlock practical speedups over `T = 512..4,096`?

## 2. Multi-Head Block-Diagonal `PriorDampedMetricMatrix2D` on Language Modeling
- **Context:** Full-matrix `P_t` scales as `O(d_k^2)` state per head. Recent diagonal second-order fast weights (*Preconditioned DeltaNet*, ICML 2026) scale to language modeling via diagonal curvature.
- **Open Question:** Does a multi-head block-diagonal `PriorDampedMetricMatrix2D` (`H` heads of `d_k = 16` or `32`, trained via the Redheffer parallel scan) outperform Gated DeltaNet and diagonal Preconditioned DeltaNet on long-context associative recall (MQAR) and real language modeling perplexity at matched parameter/FLOP budgets?

## 3. Gauge-Covariant Metric Memory (Unifying Paper D Part I and Part II)
- **Context:** In `#83D`, `PriorDampedMetricMatrix2D` drops from `48.3%` to `1.4%` zero-shot across unaligned sensor projections, while `RightFrameGaugeConnection` tracks continuous `SO(d)` frame transport to `0.09 deg` at `8x` extrapolation. Currently the two modules are evaluated independently.
- **Open Question:** If keys and queries are parallel-transported through a learned gauge frame (`k_tilde = G_t^T k_t`, `q_tilde = G_t^T q_t`) before updating `(S_t, P_t)`, can a unified layer jointly track continuous time-varying sensor rotations and non-stationary tool/motor swaps where flat fast weights and uncoupled RLS fail?

## 4. Scale-Invariant Directional Leverage for Selective Abstention
- **Context:** `#83D` P1.5B showed that unnormalized `q^T P_t q` is confounded by `||q||^2` at low coverage in non-stationary streaming (`AURC = 0.6869` vs. random `0.6672`).
- **Open Question:** Does scale-invariant directional leverage `q_hat^T P_t q_hat = (q^T P_t q) / ||q||^2` or normalized hat-matrix leverage `(q^T P_t q) / (lam + q^T P_t q)` (optionally combined with output-head Jacobian propagation) achieve strictly better-than-random AURC across all coverages in non-stationary streaming?

## 5. Nonsmooth Contact Mechanics in Closed-Loop Embodied Adaptation
- **Context:** In Paper C `#79` and Paper D `#80A/#80D`, even classical `Local Affine RLS` (`65.2%` with active probing) and the exact-physics oracle (`83.6%`) fail on a subset of MuJoCo 3-DoF contact transitions because unilateral contact impulses are nonsmooth.
- **Open Question:** Can a hybrid estimator that separates smooth free-space inertia (`Local Affine RLS`) from a nonsmooth complementarity/proximal contact residual close the gap between `65.2%` and the `83.6%` exact-physics ceiling without privileged simulator access?

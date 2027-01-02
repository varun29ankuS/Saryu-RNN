# Open Research Problems in Saryu-RNN

This document lists concrete, falsifiable next experiments derived directly from the boundaries and limitations documented in **Paper C (v8)** and **Paper D (v3.1)**. External researchers and autonomous research agents are welcome to test, falsify, or extend any of these.

## 1. GPU Throughput & Work-Efficient Blelloch Kernel for the Redheffer Parallel Scan *(Provisional Result in `#85A`)*
- **Context:** `PriorDampedMetricMatrix2D.forward_parallel_redheffer()` (`robotics/saryu_jepa/metric_memory.py`) uses an `O(log T)`-depth Hillis–Steele scan (`O(T log T d_k^3)` work).
- **Provisional Update (`#85A`, Tesla T4 GPU, pure PyTorch, FP32 Fwd+Bwd, `B*H=64`):** Hillis–Steele slows down and OOMs at `d_k=16, T=2,048`, whereas a **work-efficient Blelloch Redheffer scan** (`O(T d_k^3)` work) achieves **`9.54x` speedup** at `d_k=8, T=2,048` (`2,478 ms -> 259.8 ms`, `4.1x` less VRAM than Hillis–Steele, `4.41e-6` parity) and **`3.20x` speedup** at `d_k=16, T=2,048` (`2,462 ms -> 770.4 ms`, `7.15e-6` parity).
- **Still Open:** Fused Triton/CUDA Blelloch kernel for `d_k in {16, 32}`, A100/H100 scaling up to `T=8,192`, and wiring Blelloch into `metric_memory.py` with full unit tests.

## 2. Multi-Head Block-Diagonal `PriorDampedMetricMatrix2D` on Language Modeling
- **Context:** Full-matrix `P_t` scales as `O(d_k^2)` state per head. Recent diagonal second-order fast weights (*Preconditioned DeltaNet*, ICML 2026) scale to language modeling via diagonal curvature.
- **Open Question:** Does a multi-head block-diagonal `PriorDampedMetricMatrix2D` (`H` heads of `d_k = 16` or `32`, trained via the Redheffer parallel scan) outperform Gated DeltaNet and diagonal Preconditioned DeltaNet on long-context associative recall (MQAR) and real language modeling perplexity at matched parameter/FLOP budgets?

## 3. Gauge-Covariant Metric Memory (Unifying Paper D Part I and Part II) *(Provisional 2×2 Audit in `#87A/#87C`)*
- **Context:** In `#83D`, `PriorDampedMetricMatrix2D` drops from `48.3%` to `1.4%` zero-shot across unaligned sensor projections, while `RightFrameGaugeConnection` tracks continuous `SO(d)` frame transport to `0.09 deg` at `8x` extrapolation.
- **Provisional Update (`#87A/#87C`, 3 seeds, `n=512`):** A 2×2 factorial audit on joint rotating `SO(3)` + unseen sheared `GL(3)` (`rho=0.88`, trained clean `T=16`) confirms neither half suffices alone: `166p Unified GaugeCovariantMetricMemory` matches the exact `157p Oracle-Frame + PriorDampedMetric2D` ceiling (`97.3/100.0%` clean `1x/4x`; `91.4%` vs `89.7%` zero-shot `t=32` tool swap) and holds `61.1/65.4%` under `sigma=0.05` open-loop gyro noise, whereas `Oracle-Frame + 1st-Order Delta-Rule` reaches `12.2/35.2%` (`27.2%` swap), `Learned-Gauge + 1st-Order Delta-Rule` reaches `11.8/32.6%` (`25.5%` swap), and `Uncoupled PriorDampedMetric2D` reaches `2.0/1.6%`.
- **Still Open:** Closed-loop visual/IMU drift correction under noisy gyro and evaluation on real high-dimensional robotics streams.

## 4. Scale-Invariant Directional Leverage for Selective Abstention *(Experimentally Addressed in `#87B`)*
- **Context:** `#83D` P1.5B showed that unnormalized `q^T P_t q` is confounded by `||q||^2` at low coverage in non-stationary streaming (`AURC = 0.6869` vs. random `0.6672`).
- **Provisional Update (`#87B`):** Replacing unnormalized `q^T P_t q` with **scale-invariant directional leverage** `q_hat^T P_t q_hat = (q^T P_t q) / ||q||^2` on `#83B`'s exact stream (`T=96`, 3 seeds) restores monotonic selective accuracy (`40.0% / 37.2% / 33.3%` at `20 / 50 / 100%` coverage) and lowers AURC to `0.6167` (`-0.0504` vs. random `0.6672`).
- **Still Open:** Independent replication across other latent encoders, calibration under distribution shift, and output-head Jacobian propagation.

## 5. Nonsmooth Contact Mechanics in Closed-Loop Embodied Adaptation
- **Context:** In Paper C `#79` and Paper D `#80A/#80D`, even classical `Local Affine RLS` (`65.2%` with active probing) and the exact-physics oracle (`83.6%`) fail on a subset of MuJoCo 3-DoF contact transitions because unilateral contact impulses are nonsmooth.
- **Open Question:** Can a hybrid estimator that separates smooth free-space inertia (`Local Affine RLS`) from a nonsmooth complementarity/proximal contact residual close the gap between `65.2%` and the `83.6%` exact-physics ceiling without privileged simulator access?

# Saryu

**Factorized geometric state-space models, Householder recurrent memory, and prior-anchored inverse-metric fast weights with an exact $O(\log T)$ Redheffer parallel scan.**

[![Website](https://img.shields.io/badge/website-saryu-0f6d82.svg)](https://varun29ankuS.github.io/Saryu-RNN/)
[![Paper A](https://img.shields.io/badge/paper%20A-architecture-e08a1e.svg)](paper/main.pdf)
[![Paper B](https://img.shields.io/badge/paper%20B-quantised%20failure-8a6fd4.svg)](paper/paperB.pdf)
[![Paper C](https://img.shields.io/badge/paper%20C-factorized%20SSM%20v8-1b7f5c.svg)](paper/paperC.pdf)
[![Paper D](https://img.shields.io/badge/paper%20D-metric%20memory%20v3.1-0b5cab.svg)](paper/paperD.pdf)
[![Weights: v0.1](https://img.shields.io/badge/weights-v0.1-orange.svg)](https://github.com/varun29ankuS/Saryu-RNN/releases/tag/v0.1)
[![Tests](https://github.com/varun29ankuS/Saryu-RNN/actions/workflows/tests.yml/badge.svg)](https://github.com/varun29ankuS/Saryu-RNN/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[Research Map (`llms.txt`)](llms.txt) ·
[Open Problems](OPEN_PROBLEMS.md) ·
[Falsification Ledger (`CLAIMS.md`)](evidence/CLAIMS.md) ·
[Paper C v8](paper/paperC.pdf) ·
[Paper D v3.1](paper/paperD.pdf) ·
[Embodied Control (LIBERO)](#1-embodied-control-libero) ·
[Quickstart](#quickstart)

---

### 5-Line Quickstart (`PriorDampedMetricMatrix2D` + $O(\log T)$ Redheffer Scan)

```python
import torch
from robotics.saryu_jepa.metric_memory import PriorDampedMetricMatrix2D

mem = PriorDampedMetricMatrix2D(d_k=8, d_v=6, init_lam=0.92, init_eps=0.2)
k, v, q = torch.randn(4, 256, 8) * 0.6, torch.randn(4, 256, 6), torch.randn(4, 256, 8)
r_par, unc_par, (S_T, P_T) = mem.forward_parallel_redheffer(k, v, q)  # exact O(log T) scan (4.3e-6 FP32 parity to step() at T=2,048)
```

---

## Core Idea

Standard attention grows its KV cache linearly with context length $T$; standard RNNs force every kind of state evolution into one update law. **Saryu** investigates factorized, fixed-size ($O(1)$ in sequence length $T$) geometric and second-order recurrent memory — while explicitly documenting where classical estimators (15-state ESKF, Local Affine RLS) or contractive GRUs win:

- **Prior-Anchored Inverse-Metric Fast Weights (`PriorDampedMetricMatrix2D`, [Paper D v3.1](paper/paperD.pdf)):** Maintains $(S_t, P_t) \in \mathbb{R}^{d_v \times d_k} \times \mathrm{SPD}(d_k)$ with covariance-space shrinkage $P_t = \lambda(P_{t-1} - g_t k_t^\top P_{t-1}) + (1-\lambda)P_0$, proven uniform bounds $(1-\lambda)\epsilon^{-1}I \preceq P_t \preceq \epsilon^{-1}I$ (0 violations over $T=4{,}096$ in FP32/FP64), and an exact two-stage **$O(\log T)$ Redheffer Star-Product parallel scan**.
- **Right-Frame Gauge Connection (`RightFrameGaugeConnection`, [Paper D v3.1](paper/paperD.pdf)):** $G_t = G_{t-1}\exp(A(x_t)) \in \mathrm{SO}(d)$ with exact $O(\log T)$ associative scan (`18p` → `0.09°` at $8\times$ on curved $\mathbb{S}^2$ holonomy vs `54.1°–71.8°` for parameter-matched controls).
- **Factorized Geometric SSMs ([Paper C v8](paper/paperC.pdf)):** Direct-Gauge Dual-Quaternion $\mathrm{SE}(3)$, hyperbolic $\mathrm{SL}(2,\mathbb{R})$ parse trees (`0.9k` params, `2.17` depth MAE at $8\times$), Pure Householder (`PureHH`), and 2D Householder Matrix Memory (`Matrix2D`).

### Headline Results at a Glance

| Domain | Headline Result | Footprint / Hardware | Evidence |
|---|---|---|---|
| **2nd-Order Fast Weights + Redheffer Scan ([Paper D](paper/paperD.pdf))** | **`97.9%`** (undamped) / **`88.8%`** (prior-damped) on sheared $\mathrm{GL}(3)$ vs `1.1–4.8%` Delta-Rule; **$O(\log T)$ Redheffer scan** `4.29e-6` FP32 / `6.66e-15` FP64 at $T=2{,}048$ | `157–1,941` params · CPU · `20/20` tests | [`saryu_paperD_v21_damped_vs_undamped.txt`](evidence/results/saryu_paperD_v21_damped_vs_undamped.txt) · [`saryu_redheffer_scan_test.txt`](evidence/results/saryu_redheffer_scan_test.txt) |
| **Non-Stationary 16D Swap & MuJoCo Probing ([Paper D](paper/paperD.pdf))** | **`37.5 / 16.6 / 32.6%`** across unannounced $t{=}48$ tool swap vs `31.5 / 7.9 / 27.4%` frozen 16D RLS; companion classical RLS active probing **`+20.3 pp`** ($p=2.79\times 10^{-6}$) | `1,941` params / `0` learned (RLS) · CPU | [`saryu_metric_matrix2d_nonstationary_benchmark.txt`](evidence/results/saryu_metric_matrix2d_nonstationary_benchmark.txt) · [`saryu_paperD_p1_suite.txt`](evidence/results/saryu_paperD_p1_suite.txt) |
| **Factorized Geometric SSMs ([Paper C](paper/paperC.pdf))** | Three-regime synthesis across EuRoC MAV (`15-state ESKF` `0.44m`, `12/12` recovery), MuJoCo 4.2.0 contact arms (`RLS 59.8%` vs `Saryu 16.8%`), hyperbolic $\mathrm{SL}(2,\mathbb{R})$ (`0.9k`, `2.17` MAE at $8\times$) | `158–7.2k` params · CPU | [Paper C v8](paper/paperC.pdf) · [`CLAIMS.md`](evidence/CLAIMS.md) |
| **Robotics (`LIBERO-10`, Long)** | **`88.5% ± 2.5%`** (2 seeds: `91%`/`86%`, `177/200` rollouts) | `37.5M` trainable · **1× T4** · `37.8 Hz` | [`saryu_s8_tristream_libero10.txt`](evidence/results/saryu_s8_tristream_libero10.txt) |
| **Robotics (`LIBERO-Spatial`)** | **`91.0%`** (`91/100` rollouts, 9/10 tasks ≥ `90%`) | `37.5M` trainable · **1× T4** · `39.4 Hz` | [`saryu_s8_tristream_libero10.txt`](evidence/results/saryu_s8_tristream_libero10.txt) |
| **Ultra-Compact Robotics (`Saryu-Turbo`)** | **`61.0%`** on `LIBERO-10` (beats 7B OpenVLA `53.7%` & 93M Octo `51.1%`) | **`4.90M`** trainable · **1.98h** train · **`83.9 Hz`** | [`saryu_s8_tristream_libero10.txt`](evidence/results/saryu_s8_tristream_libero10.txt) |
| **Non-Abelian + Continuous + Recall** | **`99.6–100.0%`** ($S_3$/$S_4$ + facts + impulses; `16×` length extrap.) | `22k–33k` params · CPU (`~4,260 Hz`) | [`tristream_verify.txt`](evidence/results/tristream_verify.txt) · [`nested3_tristream.txt`](evidence/results/nested3_tristream.txt) |
| **Language (`enwik8`) & Theory** | GRU-quality loss with **`3.7×` faster** parallel scan at ctx 2048; quantised subgroup failure theorem | `5M–25M` params · 1× T4 | [Paper A](paper/main.pdf) · [Paper B](paper/paperB.pdf) |

---

## 1. Embodied Control (LIBERO)

`SaryuE2EFlowJEPA` ([`robotics/saryu_jepa/`](robotics/saryu_jepa/)) combines GroupNorm FiLM-ResNet encoders, $O(1)$-in-$T$ Householder episode memory, and a Rectified Flow Matching action-chunk decoder—trained **per suite** from LIBERO demos only (50 demos/task, zero robotics pretraining; uses ImageNet-pretrained ResNet + `~195M` frozen general-purpose DINOv3/SigLIP encoders, with SigLIP run once per episode).

| Model | Trainable / Total Params | Protocol & Pretraining | Spatial | Object | Goal | **Long (`LIBERO-10`)** | Control Speed (Hardware) |
|---|---|---|---|---|---|---|---|
| OpenVLA *(reported)* | `7B` / `7B` | Open-X pretrain + per-suite FT | `84.7%` | `88.4%` | `79.2%` | `53.7%` | `5–8 Hz` (A100) |
| Octo-Base *(reported)* | `93M` / `93M` | Open-X pretrain + per-suite FT | `78.9%` | `85.7%` | `84.6%` | `51.1%` | `~30–40 Hz` (4090/A100) |
| SmolVLA *(reported)* | `450M` / `450M` | LeRobot pretrain + FT | `90%` | `96%` | `92%` | `71%` | `15–30 Hz` (4090) |
| **Saryu Stage 6** *(pre-cadence-fix)* | `37.5M` / `~232M` | Per-suite scratch (1 seed, `100` eps) | `84.0%` | `83.0%` | `90.0%` | `75.0%` | `37–39 Hz` (T4) · `74–80 Hz` (`replan=6`) |
| **Saryu Stage 8** *(cadence-fixed)* | **`37.5M`** / `~232M` | Per-suite scratch (`2` seeds L10, `1` Spatial) | **`91.0%`** | *pending* | *pending* | **`88.5% ± 2.5%`** | **`36–39 Hz`** (T4, `fp32`) |
| **Saryu-SweetSpot** *(pruned + chunk-par)* | **`11.9M`** / `~207M` | Per-suite scratch (1 seed, `50` eps, `2.67h` train) | — | — | — | **`72.0%`** | **`39.3 Hz`** (`76.4 ms`, T4) |
| **Saryu-Turbo** *(pruned + chunk-par)* | **`4.90M`** / `~201M` | Per-suite scratch (1 seed, `100` eps, `1.98h` train) | — | — | — | **`61.0%`** | **`83.9 Hz`** (`35.7 ms`, T4) |

> **Comparability note:** External baseline scores and speeds are taken from their published papers/reports and were **not** re-run under our harness; protocols differ in rollout counts (ours: 10 episodes/task = 100/suite; some VLA papers use 50/task), action chunking, pretraining corpora, and GPU class (A100/4090 vs. free T4). Top fine-tuned 3B–7B VLAs (`OpenVLA-OFT`, `π₀`) reach `~94–97%` across suites. Saryu's numbers should be read as compact, zero-robot-pretraining baselines rather than direct apples-to-apples leaderboard claims.

**Key ablations & honest negatives:**
- **Train/eval cadence alignment (`CLAIMS.md` #45):** Fixing a training-grid mismatch lifted the identical `37.5M` `Matrix2D` model from `75% → 88.5% ± 2.5%` on `LIBERO-10` and `84% → 91.0%` on `LIBERO-Spatial`.
- **Matched 3-arm shootout on `LIBERO-10` (45k, 1 seed):** Plain `Matrix2D` (`91.0%`) beat parameter-matched `Tri-Stream` (`83.0%`, `77.3 ms`) and `Nested 2-Level` (`75.0%`, `79.9 ms`). Shrinking `Matrix2D`'s width to fit under `37.5M` lowered `z_rank` (`4.4 → 2.6 → 2.1`). `SaryuFullTriStreamMemory` (full-width `Matrix2D` + zero-init `+0.2%` residual `PureHH`/integrator) addresses this directly.
- **Stage-7 regression (logged honestly):** Scaling to `57.8M` Dual `ResNet-34@160` + `CNN_FP16` regressed `Object` (`64%`) and `LIBERO-10` (`67%`), so Stage 8 stayed with lean `ResNet-18@128` ([`saryu_s7_resnet34_libero.txt`](evidence/results/saryu_s7_resnet34_libero.txt)).
- **Pruning & chunk-parallel speedup:** A weight/sensitivity audit of the `91%` checkpoint showed `Matrix2D` (`0.74M`, 2% of params) drove **87.9%** of action shift while `ResNet-18` `layer4` (`16.8M`, 45% of params) contributed the least per parameter. Dropping `layer4`, compressing FiLM to rank-16, and swapping sequential loops for exact chunk-parallel kernels (`_recall_chunk` + `chunkwise`) + `AMP_FP16` cut 45k training **3.28×–3.63× (`7.19h → 1.98h` on 1× T4)** and inference **2.31× (`35.7 ms` / `83.9 Hz`)**.
- **Caveats:** `Spatial`, `Goal`, `Object`, and `Turbo` are 1 seed each (`100` rollouts/suite); `LIBERO-10` `Matrix2D` is 2 seeds (`200` rollouts). A matched 45k memoryless (`none`) control and `~11.9M` full-flow sweet spot are in progress.

---

## 2. Algebraic & Hierarchical State-Tracking

Synthetic CPU benchmarks (`22k–33k` params) isolate *why* separating update geometries matters when non-commutative state evolution, continuous accumulation, and associative facts coexist:

- **Dual-Stream (`PureHH[g=0] || Matrix2D`, `33.5k`):** Solves interleaved non-abelian $S_3$ + static recall at **`99.8–100.0%`** (`100.0%` on reversed non-commuting pairs, `10.6×` length extrapolation to `T=128`, `99.6%` on 24-state $S_4$) where `Matrix2D` (`16–25%`) and `GRU` (`7%`) fail. Re-introducing an additive write (`g_cap=0.50`) collapses tracking to chance ([`dual_transport_verify.txt`](evidence/results/dual_transport_verify.txt), [`dual_transport_ablations.txt`](evidence/results/dual_transport_ablations.txt)). Head 0 spontaneously learns the exact 2D standard irreducible representation of $S_3$ (`orbit_eff_dim=2.02`, `norm_drift=0.0003`, `noncomm=1.735 ≈ √3`).
- **Tri-Stream (`+ LeakyIntegrator`, `32.0k`, 3 seeds):** Adding a 16D continuous integrator (`+228` params) lifts interleaved $S_3$ + facts + signed impulses from `52.7%` (Dual-Stream) and `50.4%` (identical-param dead-integrator control) to **`99.6%`** across all 3 seeds ([`tristream_verify.txt`](evidence/results/tristream_verify.txt)).
- **Nested 2- & 3-Level Hierarchy (`1→4→16`) + Per-Stream `RMSNorm`:** Independent per-stream `RMSNorm` at inter-level transfer boundaries prevents continuous-integrator scale growth from destabilizing slow macro-state tracking, lifting `Macro_S3` at `16×` length (`T=384`) from `43.2%` → **`82.9–100.0%`** across 3 seeds while running faster than flat models on CPU ([`boundary_norm_control.txt`](evidence/results/boundary_norm_control.txt), [`nested3_tristream.txt`](evidence/results/nested3_tristream.txt)).
- **Saryu v2 CPU Prototypes (2 seeds each with fair controls, embodied transfer untested; [`saryu_v2_cpu_prototypes.txt`](evidence/results/saryu_v2_cpu_prototypes.txt)):** Using the exact same primitives as active mechanisms: (1) **event-driven surprise-gated `PureHH`** (`keep=p_t`, `5.2k`, `lambda=0.05`) hits **`100.0%`** accuracy at 4× length with **`100.0%` event recall and `100.0%` idle skipping** (10× fewer memory updates; fixed `stride=4` drops to `55.4%`); (2) **System-2 `PureHH` (`4.3k`) latent rollout** holds **`100.0%`** at 4× rollout length and **`100.0%`** on unseen 3–5 step $S_4$ plans vs. a 3× larger `GRU` world model (`38.6%` at 4×, `81.5%` plan); (3) **online `Matrix2D` (`12.0k`, $O(1)$ state) fast-weight adaptation** on true Haar-uniform unseen 8D orthogonal remappings (frozen weights) reaches **`+0.704 / +0.848 / +0.937`** at `K=6/12/24`, **beating** a 3.3× larger `39.1k` 2L `Transformer` (`+0.681 / +0.845 / +0.926`) while a fair context-seeing `19.9k` `GRU` collapses to chance (`-0.015 / -0.005 / +0.006`).
- **`Lie-Spin(3)`, Dual-Quaternion `SE(3)`, & 3-Geometry Core (`PureHH || SE(3) || Matrix2D`) (2–3 seeds, CPU, up to `16×` `T=128`; [`saryu_spinor_verify.txt`](evidence/results/saryu_spinor_verify.txt), [`saryu_spinor_se3_verify.txt`](evidence/results/saryu_spinor_se3_verify.txt), [`saryu_spinor_imu_trigeo_verify.txt`](evidence/results/saryu_spinor_imu_trigeo_verify.txt)):** Exact `O(log T)` parallel prefix scans (`2.35×–4.34×` speedup, `<5e-6` `forward()==step()` parity). **`3.0k Dual-Quat SE(3)`** tracks coupled 3D rigid-body motion ($p_t = p_{t-1} + R_t v_t$) at **`0.7°` / `0.002` relP** at `16×` (`260 Hz` on CPU) and learns uncalibrated crooked noisy IMU calibration to within **`3.7° / 0.020` of the exact Bayes-optimal oracle floor** (`57.3°/0.600` vs `53.6°/0.580`, vs `122°–126°` for `GRU`/`2L Transformer`). ONE **`10.1k` 3-Geometry Core (`PureHH || SE(3) || Matrix2D`)** simultaneously solves `SE(3)` (`9.5°/0.02`) + 24-state $S_4$ (`100.0%`) + 4-fact associative recall (`96.2%`) at `8×` (`T=96`), where `GRU` and `19.4k 2L Transformer` each fail two of the three.

---

## 3. Papers & Technical Reports

- **[Paper D — Prior-Anchored Inverse-Metric Fast-Weight Memory & $O(\log T)$ Redheffer Scan (`paper/paperD.pdf`, Draft v3.1)](paper/paperD.pdf):** Proves uniform two-sided SPD bounds $(1-\lambda)\epsilon^{-1}I \preceq P_t \preceq \epsilon^{-1}I$ under covariance-space shrinkage (verified with `0` violations across $T=4{,}096$ rank-1 steps in FP32 & FP64), introduces an exact two-stage **$O(\log T)$ Redheffer Star-Product parallel scan** (`4.29e-6` FP32 / `6.66e-15` FP64 parity up to $T=2{,}048$; `1.63e-8` FP32 / `4.77e-17` FP64 gradient parity at $T=256$; condition-number audited up to $200\times$ anisotropy), establishes the damped vs. undamped trade-off on general sheared $\mathrm{GL}(3)$ (`97.9%` vs `88.8%`) and non-stationary 16D tool swaps (`16.6%` vs `9.1%` / `7.9%` frozen 16D RLS), and includes companion classical-RLS MuJoCo active probing (`+20.3 pp`, $p=2.79\times 10^{-6}$) and `18p RightFrameGaugeConnection` $\mathbb{S}^2$ holonomy (`0.09°` at $8\times$).
- **[Paper C — Factorized Geometric State-Space Models (`paper/paperC.pdf`, Draft v8)](paper/paperC.pdf):** Direct-Gauge Dual-Quaternion $\mathrm{SE}(3)$, directed manifold coupling, hyperbolic $\mathrm{SL}(2,\mathbb{R})$ parse trees (`0.9k` params, `2.17` depth MAE at $8\times$), EuRoC MAV raw 200 Hz IMU & verified 15-state ESKF (`0.44m`, `12/12` recovery), live MuJoCo 4.2.0 unseen contact arms, and the **Three-Regime Synthesis** (Classical vs. Geometric/Associative vs. Contractive Neural).
- **[Paper B — Quantised Failure (`paper/paperB.pdf`)](paper/paperB.pdf):** When a Householder transport cannot solve a finite group word problem ($Q_8, S_4, A_5$), accuracy collapses onto exact normal-subgroup rungs `1/|N|` (learned quotient $G/N$), identifiable from trace character norms $\langle\chi,\chi\rangle$ alone ([`evidence/verify_paperB.py`](evidence/verify_paperB.py)).
- **[Paper A — Architecture (`paper/main.pdf`)](paper/main.pdf):** Exact chunk-parallel Householder scan (`chunkwise`), `5M` and `25M` `enwik8` checkpoints (`v0.1`), tying a pre-norm GRU on final loss while running **`3.70×` faster per step at context 2048** ([`evidence/parallel_advantage.py`](evidence/parallel_advantage.py)).

---

## Falsification Discipline

Every substantive claim—**#1 through #84C**, including retractions, failed pre-specified MuJoCo targets (`#80D`), unnormalized $q^\top P_t q$ streaming AURC confounding (`#83D`), the `1.4%` zero-shot unseen-encoder boundary (`#83D`), naive $\mathrm{GL}(2d_k)$ transfer-matrix blowup (`#84A`), and four falsified physics probes (`#80B, #81A, #81B`)—is logged publicly in **[`evidence/CLAIMS.md`](evidence/CLAIMS.md)**.

---

## Quickstart

Requires Python 3.10+ and PyTorch 2.1+:

```bash
pip install git+https://github.com/varun29ankuS/Saryu-RNN.git
# Or clone and run the verification suite (20/20 unit tests):
git clone https://github.com/varun29ankuS/Saryu-RNN && cd Saryu-RNN
python -m pytest -q tests/test_spinor_se3.py tests/test_saryu_brain.py tests/test_metric_memory.py
python evidence/saryu_redheffer_scan_test.py                    # #84B O(log T) Redheffer scan FP32/FP64 parity
python evidence/saryu_paperD_v21_damped_vs_undamped.py          # #83E damped vs undamped & frozen 16D RLS
```

## Repository Map

```text
llms.txt                       machine-readable research map for researchers & AI agents
OPEN_PROBLEMS.md               5 concrete, falsifiable next experiments ready to pick up
CITATION.cff                   GitHub native citation metadata (Papers C & D)
pyproject.toml                 clean pip-installable package metadata
robotics/saryu_jepa/           PriorDampedMetricMatrix2D (+ Redheffer scan), RightFrameGaugeConnection, SE(3), LIBERO
saryu/model.py                 exact chunk-parallel Householder (chunkwise) & delta-rule (_recall_chunk) kernels
tests/                         20/20 unit tests (Redheffer parity & grads, SPD bounds, SE(3), gauge scan)
evidence/                      reproducible scripts, raw logs (evidence/results/), and CLAIMS.md (#1–#84C)
paper/                         Paper A (main.pdf), Paper B (paperB.pdf), Paper C v8 (paperC.pdf), Paper D v3.1 (paperD.pdf)
docs/index.html                project website: https://varun29ankuS.github.io/Saryu-RNN/
```

## Open Problems

See **[`OPEN_PROBLEMS.md`](OPEN_PROBLEMS.md)** for the 5 concrete next directions (GPU throughput & Blelloch kernel for the Redheffer scan, multi-head block-diagonal `PriorDampedMetricMatrix2D` on LM, Gauge-Covariant Metric Memory, scale-invariant Fisher–Rao leverage, and nonsmooth contact complementarity).

## Citation

```bibtex
@misc{sharma2027saryu_paperD,
  author = {Varun Sharma},
  title  = {Prior-Anchored Inverse-Metric Fast-Weight Memory: Uniform SPD Bounds and O(log T) Redheffer Parallel Scan},
  year   = {2027},
  note   = {Saryu Technical Report, Paper D (Draft v3.1)},
  url    = {https://github.com/varun29ankuS/Saryu-RNN/blob/main/paper/paperD.pdf}
}

@misc{sharma2027saryu_paperC,
  author = {Varun Sharma},
  title  = {Factorized Geometric State-Space Models: Direct-Gauge SE(3), Directed Manifold Coupling, and Curvature-Specialized Recurrent Memory},
  year   = {2027},
  note   = {Saryu Technical Report, Paper C (Draft v8)},
  url    = {https://github.com/varun29ankuS/Saryu-RNN/blob/main/paper/paperC.pdf}
}
```

Apache 2.0 License. Website: [varun29ankuS.github.io/Saryu-RNN](https://varun29ankuS.github.io/Saryu-RNN/). Built independently in India.

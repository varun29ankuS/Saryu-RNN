# Saryu

**Compact recurrent state-tracking and associative memory built on Householder reflections — for high-frequency embodied control and long-horizon reasoning.**

[![Website](https://img.shields.io/badge/website-saryu-0f6d82.svg)](https://varun29ankuS.github.io/Saryu-RNN/)
[![Paper A](https://img.shields.io/badge/paper%20A-architecture-e08a1e.svg)](paper/main.pdf)
[![Paper B](https://img.shields.io/badge/paper%20B-quantised%20failure-8a6fd4.svg)](paper/paperB.pdf)
[![Weights: v0.1](https://img.shields.io/badge/weights-v0.1-orange.svg)](https://github.com/varun29ankuS/Saryu-RNN/releases/tag/v0.1)
[![Tests](https://github.com/varun29ankuS/Saryu-RNN/actions/workflows/tests.yml/badge.svg)](https://github.com/varun29ankuS/Saryu-RNN/actions/workflows/tests.yml)
[![Made in India](https://img.shields.io/badge/made%20in-India-ff9933.svg)](#citation)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[Embodied Control (LIBERO)](#1-embodied-control-libero) ·
[Algebraic State-Tracking](#2-algebraic--hierarchical-state-tracking) ·
[Language & Papers A/B](#3-language-modeling--papers-ab) ·
[Falsification Ledger](evidence/CLAIMS.md) ·
[Quickstart](#quickstart)

---

## Core Idea

Standard attention grows its KV cache linearly with context length $T$; standard RNNs force every kind of state evolution into one update law. **Saryu** separates recurrent memory into specialized, fixed-size ($O(1)$ in sequence length $T$) pathways trained with **exact chunk-parallel kernels** (matching step-by-step inference to `<1e-4`):

- **Pure Householder Transport (`PureHH`, zero additive write $g=0$):** $h_t = H_2(x_t) H_1(x_t) h_{t-1}$ with $H_i = I - \beta_i u_i u_i^\top$, $\|u_i\|_2 = 1$, $\beta_i = 1 - \cos\theta_i \in [0, 2]$. Non-expansive ($\|H_i\|_2 \le 1$; strictly orthogonal and norm-preserving at $\beta_i \in \{0, 2\}$) and non-commutative for order-sensitive state tracking.
- **2D Householder Matrix Memory (`Matrix2D`):** $S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ with $\|k_t\|_2 = 1$, $\alpha_t \in (0, 1)$, $\beta_t \in (0, 2)$, and norm-before-gate readout $y_t = \mathrm{RMSNorm}(S_t^\top q_t) \odot \mathrm{SiLU}(g_t)$ for associative key–value recall.
- **Continuous Leaky Integrator (`LeakyIntegrator`):** $c_t = \sigma(d_t) \odot c_{t-1} + W_x x_t$, exported across hierarchical levels through independent **per-stream `RMSNorm`** boundaries.

### Headline Results at a Glance

| Domain | Headline Result | Footprint / Hardware | Evidence |
|---|---|---|---|
| **Robotics (`LIBERO-10`, Long)** | **`88.5% ± 2.5%`** (2 seeds: `91%`/`86%`, `177/200` rollouts) | `37.5M` trainable · **1× T4** · `37.8 Hz` | [`saryu_s8_tristream_libero10.txt`](evidence/results/saryu_s8_tristream_libero10.txt) |
| **Robotics (`LIBERO-Spatial`)** | **`91.0%`** (`91/100` rollouts, 9/10 tasks ≥ `90%`) | `37.5M` trainable · **1× T4** · `39.4 Hz` | [`saryu_s8_tristream_libero10.txt`](evidence/results/saryu_s8_tristream_libero10.txt) |
| **Ultra-Compact Robotics (`Saryu-Turbo`)** | **`61.0%`** on `LIBERO-10` (beats 7B OpenVLA `53.7%` & 93M Octo `51.1%`) | **`4.90M`** trainable · **1.98h** train · **`83.9 Hz`** | [`saryu_s8_tristream_libero10.txt`](evidence/results/saryu_s8_tristream_libero10.txt) |
| **Real-Flight `SE(3)` Estimation (`EuRoC MAV`)** | **`5.0°` / `0.13 m`** (clean) & **`9.2°` / `0.50 m`** (30% outliers) at `12.8s` — **matches fixed classical EKF** without datasheet `σ` or hand-set `Q/R`, `10×–38×` better than GRU | **`158` params** · CPU · `O(1)` memory | [`saryu_euroc_audit.txt`](evidence/results/saryu_euroc_audit.txt) |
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

## 3. Language Modeling & Papers A/B

- **[Paper A — Architecture (`paper/main.pdf`)](paper/main.pdf):** Exact chunk-parallel Householder scan (`chunkwise`), `5M` and `25M` `enwik8` checkpoints (`v0.1`). Matched 5M `enwik8` rerun ([`evidence/efficiency.py`](evidence/efficiency.py)): Saryu reaches bpc 3.0 in **8× fewer tokens** than a matched transformer, **ties a pre-norm GRU on final loss**, and runs **`3.70×` faster per step than GRU at context 2048** ([`evidence/parallel_advantage.py`](evidence/parallel_advantage.py)).
- **[Paper B — Quantised Failure (`paper/paperB.pdf`)](paper/paperB.pdf):** When a Householder transport cannot solve a finite group word problem ($Q_8, S_4, A_5$), accuracy collapses onto exact normal-subgroup rungs `1/|N|` (learned quotient $G/N$), identifiable from trace character norms $\langle\chi,\chi\rangle$ alone ([`evidence/verify_paperB.py`](evidence/verify_paperB.py)).

---

## Falsification Discipline

Every substantive claim—**65 so far**, including retractions, dead ends (`Tensor3D`, `MultiTimescale3D`, `Stage-7 ResNet-34`, parameter-squeezed `Tri-Stream` on LIBERO, `RLS-Matrix2D`, frozen `SigLIP 2` ViT vision, `Spin^c(3)` on $S_4$, `ContactGatedSE3` residual on frozen-vision `Saryu-Fast`), and what caught each one—is logged publicly in **[`evidence/CLAIMS.md`](evidence/CLAIMS.md)**.

---

## Quickstart

Requires Python 3.10+ and PyTorch 2.x:

```bash
pip install -r requirements.txt
python -m pytest tests                                          # kernel exactness, train==step parity (<1e-4)
python evidence/tristream_verify.py                             # 3-seed CPU Tri-Stream proof
python scripts/talk.py "The history of India begins with "      # 5M LM checkpoint (see release v0.1)
```

## Repository Map

```text
saryu/model.py                 exact chunk-parallel Householder (chunkwise) & delta-rule (_recall_chunk) kernels
robotics/saryu_jepa/           SaryuE2EFlowJEPA, Matrix2D / Full-Tri-Stream / Nested memories, LIBERO trainer
tests/                         kernel exactness, train==step parity (<1e-4), history-cadence parity tests
evidence/                      falsifiable CPU/GPU scripts, raw logs (evidence/results/), and CLAIMS.md (65 entries)
paper/                         Paper A (main.pdf) & Paper B (paperB.pdf)
```

## Next Milestones & Open Compute Needs

Currently running on free single-T4 quotas; next milestones targeted with A100/H100 compute (~250–1,000 H100h):
1. **Statistical validation:** 3-seed runs across all 4 LIBERO suites + matched 45k memoryless (`none`) control + `11.9M` full-flow sweet spot.
2. **Robustness & scaling:** `LIBERO-PRO` perturbation stress tests, cross-embodiment transfer (BridgeData V2 / DROID subsets), and 100M–300M long-context sequence benchmarks.

## Citation

```bibtex
@misc{sharma2026saryu,
  author = {Varun Sharma},
  title  = {Saryu: Compact Recurrent State-Tracking and Associative Memory via Householder Reflections},
  year   = {2026},
  url    = {https://github.com/varun29ankuS/Saryu-RNN}
}
```

Apache 2.0 License. Built independently in India.

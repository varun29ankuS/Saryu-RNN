# EuRoC MAV Independent Reproducibility & Audit Protocol (`#63`)

This document specifies the exact experimental protocol, sensor schema, parameter accounting, and reproduction commands for [`evidence/saryu_euroc_audit.py`](saryu_euroc_audit.py) so any independent robotics researcher can verify, challenge, or extend the results.

## 1. Dataset & Download (Zero Proprietary Data)

We use the 11 flights of the public **ETH Zürich EuRoC MAV** dataset (`state_groundtruth_estimate0/data.csv`, 200 Hz, downsampled by stride `10` to **20 Hz**, `dt ≈ 0.05 s`):

- **Training flights (7 sequences, `18,357` frames @ 20 Hz):**
  `MH_01_easy`, `MH_02_easy`, `MH_03_medium`, `V1_01_easy`, `V1_02_medium`, `V2_01_easy`, `V2_02_medium`
- **Held-out zero-shot test flights (4 difficult sequences, `8,585` frames @ 20 Hz):**
  `MH_04_difficult`, `MH_05_difficult`, `V1_03_difficult`, `V2_03_difficult`

Quick download (~30.7 MB CSV bundle via Kaggle CLI, or official ETH Zürich ASL zips):
```bash
kaggle datasets download -d drmainak/uzh-fpv-and-euroc -p data/euroc_raw --unzip
python evidence/saryu_euroc_audit.py --data-dir data/euroc_raw/euroc_mav
```

## 2. Explicit Input Schema & Leakage Audit

- **Zero ground-truth leakage:** The real time-varying ADIS16448 gyro bias `b_w_RS_S` from EuRoC is **only added as sensor corruption** (`w_obs = (w_body + b_w * dt) @ M_w^T + N(0, 0.015^2)`). It is **never** passed to or subtracted by any estimator.
- **Unknown sensor calibration:** Both angular and linear streams are rotated by a fixed Haar-random 3D mounting rotation `R_mount` with `±8%` cross-axis scale/skew (`M_w`, `M_v`) and Gaussian noise (`σ = 0.015`). No model receives `R_mount`, `M_w`, `M_v`, or `b_w`.
- **Honest sensor provenance boundary:** Because the lightweight CSV bundle provides `state_groundtruth_estimate0/data.csv` rather than raw `imu0/data.csv`, the 20 Hz body-frame increments `(w_body, v_body)` are **derived from consecutive ground-truth poses** and then corrupted by real time-varying EuRoC gyro bias `b_w`, unknown crooked 3D mount (`M_w, M_v`), and Gaussian noise (`σ = 0.015`). This is **not** an independent onboard odometry pipeline or raw 200 Hz gravity-coupled accelerometer data (`a_body = R^T (a_world - g)`).
- **Identical inputs & alignment across all models:** Every window is aligned to its starting frame `(R_0 = I, p_0 = 0)`. All estimators receive the exact same `obs`, sparse fix tensor `anc_raw`, and binary `mask`.

## 3. Exact Parameter Accounting

| Estimator | Learned Params | Fixed Analytical Geometry | Supplied Calibration |
|---|---:|---|---|
| `Classical Debiased + Residual-Gated EKF` | `42` (errors-in-variables debiased LSQ `X^T X - N` using known `σ=0.015`) + hand-set `Q, R, 3.5σ` residual gate | Exact Dual-Quat `SE(3)` (`0.5 * w` half-angle) + `K = P/(P+R)` + `3.5σ` scalar normalized residual gate | Known datasheet `σ = 0.015` |
| `DirectGaugeDualQuatSE3` | **`42`** (`w_cal: 6→3` [21], `v_cal: 6→3` [21]) | Exact `lie_exp_rotor`, `O(log T)` parallel scan, `(R(q_r), p)` readout | None |
| `DirectGaugeKalmanSE3` | **`158`** (`42` cal + `2` process noise + `114` `r_net` innovation gate) | Exact Dual-Quat `SE(3)`, Shepperd `rot9_to_quat`, NLERP, `K = P/(P+R)` | None |
| `GRU` | `7,000` (open) / `7,400` (closed) | None | None |
| `2L Causal Transformer` | `17,800` (open) / `18,200` (closed) | None | None |

## 4. Metrics & Evaluation Horizon

- **Orientation error:** Geodesic angle on `SO(3)` in degrees: `arccos((tr(R_pred^T R_gt) - 1) / 2) * 180 / pi` (with SVD projection to nearest `SO(3)` for unconstrained baselines).
- **Position error:** 3D Euclidean RMSE in meters: `sqrt(mean(||p_pred - p_gt||_2^2))`.
- **Two regimes, two evaluation phases:**
  - **Clean fixes (`0%` outliers)** vs **Corrupted fixes (`30%` unlabeled `~90° / 2.0 m` outlier glitches)**, with `25%` random fix dropout for variable blackout lengths.
  - Evaluated at **both** `T=248` (`8` blind steps *after* the last fix at `t=239`) and `T=256` (`12.8 s`, `8×` training horizon), reported per flight and per seed (`0, 1, 2`).

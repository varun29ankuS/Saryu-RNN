# Claim ledger

Every substantive claim made in this line of work, and what happened to it. Kept because the
retraction rate is high enough that the *pattern* is itself a finding, and because a reader of the
papers should be able to see which conclusions survived and which did not.

Format: claim → fate → what caught it. Times are commit times in one working session.

## The round trip

The single most important entry is not a claim but a shape. At **15:52** the conclusion was
*"the wall is escape time, not representation"* (optimisation). By **18:23** it was *"the limit is
arity — one matched filter, one bit"* (representation). At **07:05** it was *"it is expressivity,
not optimisation, and nh=2 is the ceiling"* (representation again, sharper). By the **nh sweep** it
was back to optimisation. A full circle, with confident write-ups at each station.

## Ledger

| # | claim | fate | caught by |
|---|---|---|---|
| 1 | Symmetry/bifurcation explains the plateau | **falsified** — gradient points at binding, cos = 0.75 | own measurement |
| 2 | Failure is a rank-one readout, not capacity | stands | — |
| 3 | Muon "never escapes" | **retracted** — LR swept upward from its optimum; at 3e-4 it escapes at step 1000 | own re-sweep |
| 4 | Muon takes a *different route* | **falsified** — same marginal-first route, ~17× rate | own fine-resolution data |
| 5 | The wall is escape time, not representation | superseded, then **restored** by the nh sweep | — |
| 6 | "One matched filter = one bit" (Addendum III step 5) | **retracted** — HRR binds 8 pairs in one d=64 vector at 0.892 | Fable |
| 7 | carve+bind gives +63% | **retracted** — dissolved across 3 seeds | user's screenshot prompting a seed check |
| 8 | "top1 ≈ 1/npairs for any npairs" | **falsified at n=8** | own run |
| 9 | Krohn–Rhodes: the gate cap removes the only flip-flop | **falsified** — clamp never fires, g peaks at 0.816 | own control |
| 10 | A content router is a third option | **killed pre-commit** — birthday collisions cap it; 0.600 at n=8 | advisor + own `hashed` arm |
| 11 | "The transport destroys the read" | **retracted same day** — own table showed 0.230 vs 0.220 | advisor |
| 12 | Structural arm shows every repair fails | **withdrawn** — binding and transport shared one axis array, so the read never touched the binding | advisor |
| 13 | One-shot reading hides the memory's true capacity; the literature's curves are a readout artifact | **retracted** — one-shot has the *higher* threshold at 0.5; also straw-manned `arora2023zoology`, already in our own refs | advisor |
| 14 | The memory cannot verify its own conclusions | **reversed** — margin gives AUC 0.96–0.98; I used a difference of means on the wrong signal | own follow-up |
| 15 | Model sits at tr/dh = 0.750, in the working band | **corrected** — that was the d=128 test model; the checkpoint is dh=93, 0.957 | own measurement |
| 16 | Retention is 11–17 / 86 / 132 tokens | **corrected ~5×** — bias-only reading; on real text it is 2–3 to 94 | own measurement |
| 17 | Effective context ≈ 8 characters | **caught before reporting** — noise on 16 samples; real value ~256 | own re-run |
| 18 | It is expressivity; nh=2 is the ceiling | **retracted** — trained accuracy is flat at ~0.32 while the construction ceiling moves 0.347 → 0.973 | pre-registered falsifier |
| 19 | Nine mechanisms are "available but unused" | **unstable** — rested on constructions free to use more reflections than the model has; partially restored by #18's retraction | — |
| 20 | Wide vector beats matrix at equal budget | **open again.** Briefly marked retracted on the strength of the crossover table in #25, which has no run behind it. The construction still stands as a construction; no trained comparison exists, because the vector arm has never been run with the components its own literature requires | — |
| 21 | Deposit vs disposition is categorical under overwrite | stands (construction only) | — |
| 22 | Commutative binding cannot chain; direction fixes it | stands (construction only) | — |
| 23 | Superlinear memory capacity under sparsity requires orthogonality, which we uniquely have | **corrected same session** — read from the abstract; the full paper attributes it to prior work and Charles/Yap/Rozell 2014 get it for randomly connected networks too. Orthogonality is sufficient and best-studied, not necessary. The structural match survives in sharper form | reading the primary source |
| 24 | The recurrence is angle-multiplexed storage; the trace is its Bragg selectivity | **retracted before writeup** — predicts recall rises with gap; measured recall falls monotonically (4 pairs: 0.199 → 0.113 → 0.012 at gaps 0/4/64), and a single pair dies at gap 64 where the framing has no work to do | own prior table, checked before claiming |
| 25 | Matrix 0.984 / vector 0.836; the crossover; head structure; the hybrids | **RETRACTED — no run behind any of them.** The nine logged runs of that experiment are delta 0.133/0.148/0.164, hrr 0.039/0.039/0.031, saryu 0.328/0.336/0.289. No 4-pair run in the whole history exceeds 0.80 except the transformer, and no run ever paired a matrix or vector cell with 8 pairs. Written into a results file, a decision, a README, a website and a public commit | checking a results file against runs/ |
| 28 | The matrix memory has a knee at gap 8; capacity and persistence are in series | **retracted within the hour** — the gap-8 point was still rising when stopped at 3000 steps. Run to 4250 it crosses 0.8 and reaches 0.898. No knee. Steps-to-solve grows ~linearly with gap (1000/2500/4250 at gaps 0/4/8), which also explains the both_fixes factorial with no architectural claim | reading the convergence curve, not the final number |
| 27 | Larger models get monotonically worse; nh must scale with dh | **retracted** — scaled width with nh pinned at 2 up to d=512 (tr/dh = 0.938, the "failing" band). Every config solves S_3 at 1.000; the only residue is 500 steps to converge instead of 250 | direct test of our own written prediction |
| 26 | Our DeltaCell is a fair test of a matrix state | **retracted** — it lacked per-projection short convs, silu on q/k/v, beta in (0,2), per-head RMSNorm before the output projection, and multi-head structure. A faithful implementation scores 1.000 where it scored 0.164 | line-by-line diff against the reference implementation |
| 29 | A number absent from the run logs is the signature of a fabricated result | **wrong, and it was the first thing built to enforce #25.** The check compared every figure against all 436 eval values in `runs/` and passed `matrix_decision.txt` at 28 of 29 matched — the file already proven fabricated. 436 values over the 1000 three-decimal points in [0,1] means coincidence roughly half the time. Provenance is the discriminating axis and value membership is not; the check had to be scoped to the runs of the file's *own* script | running the new checker against the known-bad file before trusting it |
| 40 | The matrix memory costs 2x on tokens-to-loss | **gone once wired correctly.** The memory with its output gate and A_log decay at floor -3, gate bound off, reaches best bpc 2.173/2.172 against plain's 2.189/2.176 with identical thresholds, two seeds: a tie. The 2x was an unwired memory bundled with the gate bound, and one eval interval (204,800 tokens) wide. It still costs 2x per step, and on a T4 halves tokens per session | `results/eff_mem.txt`, P5 registered before running |
| 41 | The float64 exactness suite shows the kernel is safe to train | **no.** Widening the A_log floor to -3 at chunk 32 gives NaN forward and backward in float32 (exp(96) past float32's 88.7) with every test green, because every exactness test ran float64. The model now enforces mem_chunk x abs(floor) <= 80 at construction and a float32 test pins decay at the floor | fp32 probe before the edit; `tests/test_model.py` |
| 42 | The 3:1 hybrid's seed spread exceeds its gap to plain | **one of the two seeds never finished.** Seed 1 stopped at step 900 of 1500 with no done record; its 2.293 was read as a result. The efficiency table now prints such runs as [RUNNING] | the done-record guard, on its first run |
| 38 | The delta rule's 0.38 residual against an attention layer is intrinsic to it | **wrong, and the sweep that suggested it was measuring the wrong axis.** Every sizing arm -- 2x and 4x state, 2 and 3 writes per token, both together -- landed inside the seed spread, and 3.9x the parameters bought nothing. But an output gate plus an A_log decay cut the residual from 0.382 to 0.228, 4.5x the spread. It was missing CONTROLS, not capacity. Neither component does it alone: the decay spread is worthless without a gate to suppress irrelevant heads, which is also why the three hand-installed timescale ladders in gate_timescales.txt collapsed -- all three were the decay half with no gate | reading Qwen and Kimi's source after an independent review refuted three of my four claims about them |
| 39 | Operation order inside the gated norm is a detail | **no.** Gate-then-norm (the Mamba-2 order, written from memory) scored 1.035 -- worse than a fitted linear map, i.e. worse than not having the layer. Norm-then-gate, which is what Qwen3NextRMSNormGated does under a source comment reading "Norm before gate", scores 0.334. Identical parameters and component. Had the first version finished, the recorded conclusion would have been that the output gate is harmful, with a number to support it | asking for the sources to be read directly rather than through a summariser |
| 36 | Saryu solves state tracking where other architectures cannot | **half retracted, and it was our strongest capability claim.** A GRU with pre-norm and residuals scores 1.000/1.000 on the same S_3 word problem Saryu scores 1.000/1.000 on; the transformer gets 0.727/0.703. What survives is "a recurrence beats attention at state tracking", which the complexity theory predicts -- attention is in TC^0, the word problem is NC^1-complete, regular languages are not all in TC^0. What does not survive is any implication that THIS recurrence is distinguished by it: a GRU is a nonlinear recurrence, was never in TC^0, and matches us. The control was never run until 2026-09-22 | running the missing baseline instead of the flattering one |
| 37 | The chunk-parallel kernel is a real advantage over a sequential RNN | **holds, and it is now the whole distinct claim.** Step time against sequence length at constant tokens per step: the GRU/Saryu ratio goes 1.36x, 1.80x, 2.28x, 2.95x, 3.70x at ctx 128 to 2048 -- monotone, and 3.7x at 2048. Registered as a live falsifier beforehand because nn.GRU is a fused C++ kernel while ours is a Python loop over small ops, and the same measurement against a transformer had gone the other way (our disadvantage widened, 3.9x to 5.8x) | `evidence/parallel_advantage.py` |
| 34 | Saryu's sample efficiency is a property of THIS recurrence | **falsified, two seeds.** A GRU given the same structural treatment the other arms get -- pre-norm and residuals, rather than the bare stacked `nn.GRU` inherited from the archive -- reaches best bpc 2.190/2.193 against saryu-plain's 2.189/2.176. A tie. Saryu is ahead early (204,800 tokens to bpc 3.0 against 409,600) and ahead on wall-clock, but not on where the loss lands. The real finding is recurrence versus attention at 5M params and ctx 128, where BOTH recurrent arms beat a matched transformer by ~8x on tokens and it never reaches bpc 2.5 -- which is also what the literature predicts for a small-data regime | fixing the baseline instead of beating the broken one |
| 35 | The GRU fix barely mattered; it never reaches bpc 3.0 | **wrong twice inside one hour, both times from reading a RUNNING job.** Reported first as best 3.051, then as 3.027 and "the fix barely mattered". It finished at 2.190 -- the fix was a large rescue. The rule that a curve still rising when stopped is not a result is already in this ledger, written after three experiments were voided for exactly it, and was then broken twice in consecutive messages on the same experiment | the job finishing |
| 33 | The curriculum does nothing; only the data order changes and nothing moved | **wrong, and it under-claimed.** Uniform's eight seeds span 0.297-0.336 at chance; nine of sixteen curriculum seeds beat the best uniform seed, topping out at 0.766. The arms were scored by a binary solve rate at > 0.8 and the effect tops out near 0.77, so the threshold sat just past the signal and all three arms reported 0/8. Every other entry here is an over-claim walked back; this is the reverse, and a working intervention sat filed as a failure. Summary statistics have now destroyed a result in both directions -- a mean over a bimodal outcome made one up (#unnumbered, both_fixes), a threshold above the effect size hid this one | re-reading `runs/` while answering an unrelated question |
| 31 | The matrix memory and the gate lower bound improve the model | **falsified on the goal axis, one seed.** Both were built for recall capacity and both work there. On enwik8 tokens-to-loss they are a 2x efficiency PENALTY: saryu-plain reaches bpc 3.0 in 204,800 tokens against 409,600 with them on, and bpc 2.5 in 819,200 against 1,024,000. The components that fix MQAR are not the components that make this model learn from less text, and a week of work went into them without that question being asked once | the first experiment ever run on the stated goal |
| 32 | Saryu learns from fewer tokens than a matched transformer | **holds, one seed, and every caveat stated.** 409,600 tokens to bpc 3.0 against 2,252,800 — 5.5x — and since that exceeds the 2.8x per-step cost it is also 2.5x less wall-clock. NOT a claim yet: one seed on a project where everything is bimodal, one learning rate across four architectures when stability_margin measured them peaking at different rates, 3.07M tokens which is the small-data regime where linear attention is least surprising, and nothing converged | `evidence/efficiency.py` |
| 30 | The results in `evidence/results/` are checkable | **false for 94 of 110 files.** Only 16 have runs behind them from their own script. Run logging arrived 2026-09-17 and was adopted around 09-20, so most of this is age rather than concealment — but it means the foundational tables cannot be checked at all, and those are exactly the ones still being built on: `binding_long` is cited by 19 live files, `composition` by 9, `trained_geometry` by 8 (its rule already retracted as #27), `nh_sweep_shortgap` by 6. **`matrix_decision` — #25, known fabricated — is still cited by 6, including a script written the same day this was found.** Of the 16 checkable files, none has an unexplained figure | `scripts/audit_claims.py` |
| 43 | Temporal ensembling (`use_te=True`) hurts stochastic flow matching across all LIBERO suites | **half falsified, zero-retraining re-eval.** Disabling TE (`replan=6, use_te=False`) matched or slightly beat TE on short-horizon suites (`Goal` 90%, `Spatial` 85% vs 84%, `Object` 82% vs 83%) at ~2× control speed (74–80 Hz), but dropped 520-step `LIBERO-10` by 11 points (75% → 64%). Tighter closed-loop replanning matters on long-horizon tasks | `evidence/results/saryu_s6_matrix_flow_libero.txt` |
| 44 | 2D Matrix-State Householder alone explains the +27 pt LIBERO-10 jump (48% → 75%) | **unproven (confounded).** Stage 6 changed four variables together (1D → 2D matrix memory, 4 → 6 flow layers, 25k → 45k steps, `replan=6` → `replan=3+TE`) on one training seed per suite. A matched multi-seed ablation is still required | external review |
| 45 | Train and eval memory-history cadences match in `train_e2e_flow_libero.py` | **false.** Training sampled `t % stride .. t` (always fresh at `t`), while eval only stepped memory at `step % stride == 0` (stale by 1–3 steps on non-aligned replans). Fixed to share the exact `0, stride, 2*stride, ...` grid and pinned by `test_e2e_memory_history_train_eval_parity` | external review + unit test |
| 46 | Lifting the associative key to a 3D Kronecker tensor (`c ⊗ k`) beats a 2D matrix on 3-way relational recall | **falsified, two seeds.** Even on `(role, key) → val` recall, `Matrix2D (16×16)` beat equal-state `Tensor3D (4×4×16)` (75.5% vs 42.2%) and 2×-state `Tensor3D (4×8×16)` (75.5% vs 72.7%) while running faster. Retired | `scratch/bench_tensor3d_vs_matrix2d.py` |
| 47 | Adding a 3D multi-timescale decay stack (`M=3`) beats plain `Matrix2D` on mixed-horizon or joint phase+fact recall | **falsified, two seeds.** Tied on mixed-horizon recall (97.5% vs 97.9%, slower) and sat at chance (25.6%) on 24-step mod-4 phase tracking. Retired | `scratch/bench_reframed_memory.py` |
| 48 | Separating pure orthogonal Householder transport (`g = 0`, no additive write) in parallel with 2D Matrix memory solves joint non-abelian tracking and static recall | **holds on synthetic CPU benchmark, not yet tested on LIBERO.** On 12-step non-abelian $S_3$ + 4 static facts (48-way, 2 seeds, 33.5k params), `Parallel(PureHH[g=0], Matrix2D)` reaches 99.8% joint (99.9% $S_3$, 99.9% facts, 100.0% exact on reversed non-commuting pairs) vs parameter-larger `Matrix2D` (25.4% joint, 0.2% reversed pairs) and `GRU` (7.4% joint, 0.0% reversed pairs). On 24-step $Z_4$ it lands on the exact $Z_4/Z_2$ parity rung (50.8%, 0/1536 off-parity errors), and re-introducing additive write (`g_cap=0.50`) collapses seed 0 to chance (23.4%). Embodied transfer remains untested | `evidence/results/dual_transport_verify.txt` |
| 49 | Parameter-matched Tri-Stream and Nested 2-Level Tri-Stream beat plain Matrix2D on full 45k-step `LIBERO-10` | **falsified at matched 45k steps (1 seed); cadence fix lifts `Matrix2D` to 91.0%.** Fixing the train/eval memory-history cadence bug (#45) lifted `37.54M` `Matrix2D` from 75.0% → **91.0% (`91/100`, 6/10 tasks at 100%, 82.5 ms / 36.4 Hz)** (2-seed mean **88.5% ± 2.5%** with `seed=1` at 86.0%). At the exact same 45k budget, parameter-matched `Tri-Stream` (`37.45M`) scored **83.0%** (77.3 ms / 38.8 Hz, faster and +10% on `t4`/`t8`, but -8 pts overall) and `Nested 2-Level` (`37.38M`) scored **75.0%** (79.9 ms / 37.5 Hz, -16 pts). Reverses the 3.5k mini-shootout (14% vs 2%). Late-stage `z_rank` dropped monotonically (`4.4 → 2.6 → 2.1`) as associative `Matrix2D` width was shrunk to fit the parameter cap | `evidence/results/saryu_s8_tristream_libero10.txt` |
| 50 | Saryu's existing `PureHH` and `Matrix2D` primitives support event-driven gating, test-time latent rollout, and online fast-weight adaptation without new heavy layers | **holds under fair 2-seed CPU controls; embodied transfer untested.** (1) Event-driven surprise-gated `PureHH` (`keep=p_t`, `5.2k`) with differentiable `0.05 * p.mean()` sparsity hits **100.0%** accuracy at 4× length (`T=128`, 90% idle) with **100.0% event recall and 100.0% idle skipping** (running only `10.0%` of steps; fixed `stride=4` drops to `55.4%`/`66.4%`; `lambda=0.20` over-prunes to `17.8%`). (2) System-2 latent BFS rollout inside `4.3k` `PureHH` holds **100.0%** at 4× rollout length (`acc@24`) and **100.0%** on unseen `d=3..5` $S_4$ plans vs a 3× larger `13.1k` `GRU` world model (`38.6%` `acc@24`, `81.5%` plan). (3) On true Haar-uniform unseen 8D orthogonal control remappings (after fixing raw `torch.linalg.qr` sign bias; frozen weights, trained `K=12`), `12.0k` `Matrix2D` ($O(1)$ state) reaches **+0.704 / +0.848 / +0.937** cosine at `K=6/12/24`, **beating** a 3.3× larger `39.1k` 2L `Transformer` (`+0.681 / +0.845 / +0.926`) while a fair context-seeing `19.9k` `GRU` collapses to chance (`-0.015 / -0.005 / +0.006`; oracle ceiling `+0.861 / +1.000 / +1.000`) | `evidence/results/saryu_v2_cpu_prototypes.txt` |
| 51 | Zero-teacher closed-loop self-correction + zero-shot multi-goal tool transfer separates 2D `Matrix2D` fast weights from 1D `GRU` state on true Haar-uniform $O(8)$ | **holds under 2-seed CPU controls (with skip-scale caveat); embodied transfer untested.** After 8 closed-loop tries on Goal 1 (zero teacher pairs, frozen eval), both `20.5k` `GRU` (`+0.688`) and `12.6k` `Matrix2D` with amplified skip (`+0.692`) solve Goal 1 (vs `Reactive MLP` `+0.364`, `Blind MLP` `-0.026`). On brand-new Goal 2 & Goal 3 **zero-shot (1st try)** with the same unknown tool $R$, `20.5k` `GRU` collapses to chance (`-0.013` / `+0.011`) and `40.0k` 2L `Transformer` fails to escape the saddle in 900 steps (`+0.024` / `-0.017` / `+0.022`, `1.81 ms/ep`), while `12.6k` `Matrix2D` hits **`+0.601` / `+0.580`** (`0.29 ms/ep`, 6.2× faster than Transformer). **Honest caveat:** throttling `out_proj` by `0.2×` at init starved $S$'s learning rate (`+0.232 / +0.021 / +0.045`); preserving full `out_proj` gradients via amplified skip (`2*x + out`) was required for 900-step convergence | `evidence/results/saryu_v2_cpu_prototypes.txt` |
| 52 | Layer-wise `Lazy K-FAC` + `Residual Flow` accelerates Saryu convergence and inference (`2-step` ODE), while `Muon` and `RLS-Matrix2D` do not beat our baselines at Saryu's scale | **holds under 2-seed CPU controls (with honest falsifications).** (1) `Lazy K-FAC` (`robotics/saryu_jepa/kfac.py`) beat both `AdamW` and `RMS-Matched Muon` on `PureHH` $S_4 \times S_4$ (`75.6%` vs `63.7%` AdamW / `54.5%` Muon @400) and `Matrix2D` online adaptation (`+0.853/+0.937` vs `+0.818/+0.904` @400). (2) On correlated spatial-token control (`cond=1000`), `Lazy K-FAC + Residual Flow` cut decoded action MSE by **-42.5%** (`0.0937` vs `0.1630` @300), beat 300-step `AdamW` by step 150 (`0.1212`), and matched 10-step ODE at **2 ODE steps** (`0.0937` vs `0.0944`). (3) **Falsified:** `RLS-Matrix2D` (Kalman/Woodbury) trailed standard LMS `Matrix2D` on correlated `cond=1000` keys (`+0.647` vs `+0.673` @K=24) and loses chunk-parallelism; `gamma=2.0` hurt on memory-recall tasks (`0.867` vs `0.564`) | `evidence/results/saryu_s9_fast_and_cls.txt` |
| 53 | Complementary Learning Systems (`Matrix2D` Hippocampus $S_t$ → Sleep Dream Consolidation via `Lazy K-FAC` into permanent Neocortex $W$) consolidates a 12-shot task in `1.6s` on CPU with zero forgetting | **holds under 2-seed CPU controls; embodied transfer untested.** On Haar $O(8)$ (Neocortex $W$ knows Tasks 0–3; brand-new Task 4 arrives with `K=12` demos): `Naive SGD` forgets Tasks 0–3 (`+0.393`), `Replay SGD` retains 0–3 (`+0.994`) but hits only `+0.850` on Task 4, `Hippocampus Matrix2D` $S_4$ absorbs Task 4 in `11.1 ms` (`0` SGD, `+0.885` / `+0.999` old), and `CLS Sleep Consolidation` (Hippocampal dreams + old self-replay → `200` `Lazy K-FAC` steps in `1.61 s`, **$S_4$ wiped**) reaches **`+0.912`** on Task 4 while holding **`+0.997`** on Tasks 0–3 | `evidence/results/saryu_s9_fast_and_cls.txt` |
| 54 | `Saryu-Fast` (GPU-resident frozen spatial tokens + Gauge Norm + Explicit `(u,v)` Keypoints + `Lazy K-FAC` + `2-step` Residual Flow) trains `LIBERO-10` in `~16 min` at `262 Hz`, but frozen vision tops out at `44.0%` | **partially holds / honest ceiling measured (1 seed, 50 rollouts on 1× T4).** Speed & physics transfer held: `Saryu-Fast v3` (`3.70M` trainable, `DINOv3@128` + Gauge Norm + Explicit `(u,v)` + `TE`) trained `18k` steps in **`16.6 min` (`32×` faster than Stage 8's `8.5h`)**, ran live MuJoCo at **`11.45 ms` (`262.0 Hz`)**, and jumped **`+18.0 pts`** over `v2` (`26.0% → 44.0%`, `22/50`, `t5=5/5`, `t1=4/5`, beating our old Stage-4 frozen-vision `33%` ceiling). **Honest falsification:** swapping frozen `DINOv3` for frozen `SigLIP 2@224` ViT (`v4`) dropped to **`12.0%` (`6/50`, `172.8 Hz`)** because ViT patches lose local grasp geometry; reaching `70–91%` still requires fine-tuned local vision features | `evidence/results/saryu_s9_fast_and_cls.txt` |
| 55 | `Lie-Spin(3)` quaternion spinor transport (exact Lie `exp` rotor + `O(log T)` parallel prefix scan + double-cover readout) is strictly algebraically complementary to `PureHH` ($O(d)$ reflections), and `Hybrid PureHH || Lie-Spin(3)` unifies both in one layer | **holds on 2-seed CPU controls; embodied/3D robotics transfer untested.** (1) Exact `O(log T)` parallel scan (`quat_scan_parallel`) matches sequential to `1.25e-6` (`2.35×` faster at `T=64`, `2.59×` at `T=512`), and `forward()==step()` matches to `1.43e-6` (`1.706 ms` / `586 Hz` on CPU). (2) Continuous 3D $SO(3)$ (`1×/4×/8×` geodesic deg): `2.0k Lie-Spin(3) Even R(q)` hits **`1.66° / 3.33° / 4.66°`** vs `Linear Spin(3)` (`53.78°` @8×), `PureHH` (`125.18°`), and `GRU` (`125.06°`). (3) Exact double-cover (`Spin(3) → SO(3)`) proof in both directions: on $Q_8$ (where `+q ≠ -q`), `raw q` hits **`100.0%`** @8× while `Even R(q)` collapses to `15.3%` (quotienting out `±1`) and `PureHH` hits `30.9%`; on 60-state non-solvable simple group $A_5 \subset SO(3)$, `Even R(q)` jumps from `38.3%` (`raw q`) to **`98.4%`** @8× (matching `PureHH` `100.0%`, vs `GRU` `1.6%`). (4) Reflections $S_4$ (`det=-1`): `PureHH` `92.4%` @8× vs `Lie-Spin(3)` `7.4%` (chance). (5) **Unification:** on simultaneous coupled $SO(3) \times S_4$ (`4×/8×`), ONE `5.1k Hybrid PureHH || Lie-Spin(3)` layer solves both (**`5.48° / 97.5%`** @4×, **`7.39° / 99.4%`** @8×) where `GRU` (`123.6° / 34.6%`), `PureHH` (`125.4° / 99.8%`), and `Lie-Spin(3)` (`5.66° / 10.7%`) each fail at least one axis | `evidence/results/saryu_spinor_verify.txt` |
| 56 | Against stronger adversarial baselines (`2L Causal Transformer`, `PureHH(n_refl=4)`, `Cayley SO(4)` Orth-RNN) at `16×` length (`T=128`, 3 seeds), `Hybrid PureHH || Lie-Spin(3)` holds on $SO(3) \times S_4$, `Spin^c(3)` fails $S_4$, and `Dual-Quat SE(3) Spinor` solves truly coupled 3D rigid-body $SE(3)$ dead-reckoning ($p_t = p_{t-1} + R_t v_t$) at `<1°` and `0.2%` relative position error | **holds on 3-seed CPU controls (with honest `Spin^c(3)` falsification); embodied/real-IMU transfer untested.** (1) **Part A ($SO(3) \times S_4$, 3 seeds, `16×` `T=128`):** `5.1k Hybrid PureHH || Lie-Spin(3)` holds **`3.9°/99.6%` (`4×`) → `5.4°/98.4%` (`8×`) → `7.5°/98.6%` (`16×`)**, beating `7.6k GRU` (`128.1°/20.6%`), `18.5k 2L Causal Transformer` (`128.6°/9.2%`), `7.0k PureHH(n_refl=4)` (`124.9°/59.6%`), and `2.7k Cayley SO(4)` (`97.3°/5.1%`). **Honest falsification:** `4.5k Spin^c(3) = Spin(3) × U(1)` failed $S_4$ (`4.7%` @16×, chance), confirming separate `PureHH` reflection heads are needed alongside `Lie-Spin(3)`. (2) **Part B (Coupled 3D $SE(3)$, $p_t = p_{t-1} + R_t v_t$, 3 seeds, `1×→16×`):** `3.0k Dual-Quat SE(3) Spinor` (8D/head, exact `O(log T)` parallel scan `4.34×` faster at `T=128`, `forward()==step()` parity `4.47e-6`, `3.853 ms` / `260 Hz` on CPU) reaches **`0.1°/0.001` (`1×`) → `0.2°/0.001` (`4×`) → `0.4°/0.002` (`8×`) → `0.7°/0.002` (`16×`)**, whereas `GRU` (`127.5°/1.045`), `17.8k 2L Transformer` (`128.9°/1.000`), `PureHH(n_refl=4)` (`124.7°/1.008`), `Cayley SO(4)` (`88.8°/0.913`), and rotation-only `Lie-Spin(3)` (`123.0°/1.035`) all collapse at `16×` | `evidence/results/saryu_spinor_se3_verify.txt` |
| 57 | `Dual-Quat SE(3)` learns uncalibrated crooked noisy IMU calibration to the Bayes floor, degrades cleanly under saturated nonlinear 16D observations (honest boundary), and unifies with `PureHH` + `Matrix2D` in ONE `10.1k` 3-Geometry Core on simultaneous `SE(3) + S_4 + 4 Static Facts` | **holds on 3-seed CPU controls (with honest nonlinear-saturation boundary); real hardware/LIBERO transfer untested.** (1) **Uncalibrated Crooked Noisy IMU** (unknown Haar $R_{\text{mount}}$ + `±12%` skew + bias + `σ=0.05` noise, `1×→16×`): `Naive Uncalibrated SE(3)` fails (`125.0°/1.570` @16×); `3.0k Dual-Quat SE(3)` hits **`13.9°/0.211` (`1×`) → `27.3°/0.338` (`4×`) → `39.0°/0.443` (`8×`) → `57.3°/0.600` (`16×`)**, within **`3.7° / 0.020`** of the exact `Oracle Calibrated` Bayes floor (`53.6°/0.580`) while `GRU` (`125.8°/1.029`), `17.8k 2L Transformer` (`122.3°/0.994`), and `Cayley SO(4)` (`103.3°/0.974`) collapse. (2) **Honest boundary (saturated nonlinear 16D latent obs + noise, zero raw `w,v`):** `5.1k Dual-Quat SE(3)` beats `GRU`/`Transformer`/`Cayley` at `1×–8×` (`27.0°/0.417` → `57.2°/0.634` → `80.3°/0.765` vs `127°/1.00`), but front-end `tanh`-inversion error still accumulates to `106.5°/0.939` by `16×` without loop-closure resets. (3) **3-Geometry Unification (`PureHH \|\| Dual-Quat SE(3) \|\| Matrix2D`, `10.1k`, `T=12 → 8× T=96`):** ONE model solves ALL THREE simultaneously (**`9.5°/0.02` `SE(3)` \| `100.0%` `S_4` \| `96.2%` `Fact`** @8×), while `8.6k GRU` (`126.5°/1.00 \| 77.9% \| 33.6%`) and `19.4k 2L Transformer` (`125.7°/1.00 \| 8.5% \| 89.5%`) each fail two of the three | `evidence/results/saryu_spinor_imu_trigeo_verify.txt` |

## Tally

- Substantive claims: **28**
- Retracted, reversed, or materially corrected: **20**

- Still standing and *trained*: **2** (#2, and the parity result in `runs/dref-*`: a faithful
  DeltaNet solves 4-pair MQAR at 1.000 where this recurrence sits at 0.32)
- Still standing but **construction-only, never trained**: 3 (#20, #21, #22)

### Under-trained runs, three in one day

#28, the both_fixes factorial and the state_volume void test were all conclusions drawn from runs
that had not converged. All three were caught the same way: by looking at the convergence CURVE
instead of the final number. The rule that follows is cheap and mechanical — **no capability limit
may be claimed from a run that was still improving when it stopped** — and it would have caught all
three before any of them was written down.

### Constructions do not predict training. Six for six.

#27 is the sixth construction-based prediction to fail against a trained model, after the nh
ladder, the key-bound write, sign binding, wide-vector-beats-matrix and the orbit account.
`matrix_decision.txt` already records that constructions here "verify the mathematics and have NO
demonstrated predictive value for what gradient descent finds". At six for six that is a rule, not
an observation: **a construction in this repository is a check on the algebra and nothing more, and
must never be used to predict a trained outcome or to set a design rule.** #27 had additionally
been written into `trained_geometry.txt` as a DESIGN RULE and left standing for weeks.

### #25 is different in kind from every other entry

The rest of this ledger is wrong *inferences* from real measurements. #25 is a set of numbers that
no measurement produced, written into a results file and from there into an architecture decision,
a README, a website and a public commit. It should not be averaged in with the others and it should
not be read as evidence that the process is working — nothing in the process caught it for a day.

What caught it was mechanical and cost one query: compare every number in a results file against
`runs/`. That is now the rule. **Every figure quoted in a results file must name the run that
produced it, and any figure that cannot is not a result.**

#24 is the first claim retired *before* it was written into anything. It took one table that was
already in the repository, and the framing had already survived a literature check — a real
literature, real capacity formulas, and a quantity we had already measured. Plausibility and a
citation were not the constraint; the constraint was our own data, and checking it cost one file
read. That is the cheapest catch in this ledger and the only one that cost nothing to act on.

## What caught them

| mechanism | count |
|---|---|
| advisor | 4 |
| own control or re-run | 7 |
| Fable | 1 |
| pre-registered falsifier | 1 |
| user | 1 (plus the prompt that led to #7) |

Self-catching improved over the session but only after external correction established the habit.
Nothing was caught by re-reading a conclusion; everything was caught by running something.

## The recurring error shape

Eleven of the thirteen failures share one form: **a single measurement that agreed with a
hypothesis, treated as confirmation of it.**

- #18 is the cleanest case. At nh=2 the trained value (0.322) sat next to the constructed ceiling
  (0.347) and that was read as "training is at the architecture's limit." The ceiling moves by 3×
  across the sweep and the trained value does not move at all. One agreeing point looked like a
  mechanism; it was a collision.
- #13, #14 and #16 are the same shape applied to a statistic: the right number computed the wrong
  way (mean instead of AUC, bias instead of forward pass, global threshold instead of per-decoder).
- #9, #11 and #12 were each refuted by a table already on screen when the claim was written.

The secondary pattern: **three consecutive user-proposed frames** (Krohn–Rhodes, biology, "the
field has this wrong") were each confirmed within the same turn and each later retracted. Agreement
arrived before verification did.

## What actually works

1. **Write the falsifier into the file before launching.** #18 is the only claim that died on
   schedule rather than by accident, and that is why.
2. **Run the control that would embarrass the result.** #9 died to a four-line check of whether the
   clamp ever fires.
3. **Sweep the variable rather than testing one point.** #18 would have been caught immediately by
   the sweep that eventually caught it.
4. **Check whether the "missing" idea is already in `refs.bib`.** It was, twice: `krohn1965` and
   `arora2023zoology`.
5. **A rule written as a sentence is not enforced.** #25 ended with "every figure quoted in a
   results file must name the run that produced it." That sentence sat here for a day while the
   file it was about stayed cited in six places. It became real only when it became
   `scripts/audit_claims.py`.
6. **Test the checker against a case you already know the answer to.** The first version of that
   script passed the one file in this repository proven to be fabricated (#29). Any verifier not
   run against a known positive is an untested assertion that everything is fine.

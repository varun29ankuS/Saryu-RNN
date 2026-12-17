# Handoff — 2026-09-23, early morning

Written to be picked up cold. Read this first, then `evidence/CLAIMS.md` (42 entries).

**Goal and deadline:** a trained model by Saturday 2026-09-26. Nothing is launched yet.

---

## What the project can honestly claim

One sentence: **GRU-quality, parallel-trainable.** Unchanged from yesterday's table, plus:

| claim | status |
|---|---|
| the matrix memory costs 2× on tokens-to-loss | **gone once wired correctly** — 2.173/2.172 vs plain 2.189/2.176, a tie (`results/eff_mem.txt`) |
| the 3:1 hybrid ties plain with seed spread larger than the gap | **one seed only** — seed 1 died at step 900; corrected in `results/efficiency_hybrid.txt` |

---

## DECIDED: launch plain (2026-09-23)

The context-512 test at the launch shape, two seeds, gave plain 1.4234/1.4085 bpc@512 and memory
1.4950/1.4419 (`results/ctx512_memory.txt`). The memory arm got about 80% of plain's T4 time,
because its real step was 2.3-2.4 s, not the 2.75 budgeted, but plain wins both seeds. Per token
the memory is ahead: 1.44-1.50 on 43M tokens against plain's 94M. So its step cost is the problem,
not what it learns, and the post-launch memory work is the kernel.

The one incumbent-inspired change that touches the plain model, N(0, 0.02) short-conv init, was tested at the launch shape and tied (1.4163 vs 1.4160 mean bpc@512, `results/conv_init.txt`). Not adopted. The other two (smooth decay bound, single conv on the memory input) only matter for the memory, which is not shipping. Next: launch plain.

---

## Ready

- **`scripts/train.py` builds every arm**: `ARCH=saryu|transformer|gru`, `MEMORY=1`, `GATE_LB=1`,
  `ATTN_EVERY=4`, `ACCUM=k`. The transformer is the same stack with every block attention, so it is
  matched on everything but the mixer. The header has the launch config.
- **Checkpoints carry the full model config.** `load_checkpoint`, `serve.py` and `talk.py` rebuild
  any arm exactly. Before this, a memory/hybrid/gate-bound checkpoint could not be reloaded, and
  four flags reloaded silently wrong.
- **Resume is verified by running it**: stop after one step, resume, and the weights equal an
  uninterrupted run bit for bit (a test does this every run).
- **Faster:** 1.8× on CPU, 1.27× on a T4 with the memory, flat on a T4 without it
  (`results/gpu_speed.txt`). Same function: golden logits for both released checkpoints are a test.
- **Launch self-check** runs the arm's own model at the training chunk in float32.
- 115 tests pass.

## Launch commands (one session; repeat with RESUME for the second)

```
python scripts/build_kaggle.py s1 scripts/train.py ARCH=saryu NL=8 CTX=512 BS=32 CHUNK=32 \
    TARGET_PARAMS=23700000 STEPS=<total over both sessions> SAVE=/kaggle/working/saryu.pt
# memory arm: add MEMORY=1 ACCUM=2 ; transformer baseline: ARCH=transformer
```

`STEPS` is the total across sessions because the WSD schedule spans them. The enwik8 dataset
(`YOUR_KAGGLE_USERNAME/enwik8-corpus`) is private, and every other account gets 403. When no corpus is found,
`train.py` downloads it from mattmahoney.net; the download is byte-identical to `corpus/enwik8`
(md5 a1fa5ffd…). That makes the launch work on any account.

---

## Logged, not attempted

- **The level-1 kernel's batched solve** carries d+1 columns and is slower on CPU at small head
  dims (35 → 66 ms at dh=16). It's flat on the T4 at the launch shape. If the plain model matters
  more than the memory, a per-chunk variant with `unbind` may be the better point.
- **Kernel work to widen the floor**: anchor at sub-chunk midpoints (FLA) and drop `kt_f`.
- **CLAIMS.md's tally** still says 28 claims; it has 42 rows.
- **`SaryuV3Block` carries ~15 flags for abandoned experiments.** Leave it until after Saturday.

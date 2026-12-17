"""Did the 2026-09-22 kernel rewrite make the T4 faster, and does the launch config fit?

The rewrite measured 1.8x on CPU (7.3 -> 4.0 s per step at the launch shape). Two of its three
changes are CPU-specific in where the time went: PyTorch's depthwise conv backward and slice
backward. On CUDA the conv is cuDNN, and replacing it with shifted multiply-adds may be neutral or
slower. The batched solves are the change that should matter on a GPU. None of it was measured
there, and the launch is a T4.

Also measured: peak memory. Saved-tensor accounting on CPU put the memory arm at ~21 GB at
batch 32 against ~15 GB usable, and ~11 GB at batch 16 (ACCUM=2). This checks that on hardware.

IMPLS  before      the model at 482ad57, bundled as model_before.py
       after       the current model
       after+conv  the current model with nn.Conv1d in place of causal_conv
PREDICTION, before running: after beats before on every shape; after+conv beats after on the GPU
(cuDNN depthwise conv is fused), in which case causal_conv should be CPU-only. The memory arm at
batch 32 runs out of memory; at batch 16 it fits.
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'kaggle', 'gpuspeed'))
import saryu.model as after                                          # noqa: E402
import model_before as before                                        # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
D, NL, T, V = int(os.environ.get('D', 512)), 8, int(os.environ.get('T', 512)), 481
STEPS = int(os.environ.get('STEPS', 10))
MEM = dict(memory=True, mem_decay=True, mem_decouple=True, mem_alog=True)
SHAPES = [('plain', 32, {}), ('memory', 16, MEM), ('memory', 32, MEM)]
_causal_conv = after.causal_conv


def conv1d_path(conv, x):
    return conv(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)


def run(mod, bs, kw):
    torch.manual_seed(0)
    m = mod.SaryuV3LM(V, D, NL, chunk=32, **kw).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, V, (bs, T), device=DEV)
    if DEV == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(STEPS + 3):
        if DEV == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        loss = torch.nn.functional.cross_entropy(m(x).reshape(-1, V), x.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if DEV == 'cuda':
            torch.cuda.synchronize()
        if i >= 3:
            ts.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == 'cuda' else float('nan')
    return sorted(ts)[len(ts) // 2], peak, bool(torch.isfinite(loss))


print(f'GPU SPEED  d={D} nl={NL} T={T} chunk 32, median of {STEPS} steps (fwd+bwd+AdamW)\n')
print(f'{"shape":<16}{"impl":<13}{"s/step":>8}{"peak GB":>9}{"tok/s":>9}  finite')
for label, bs, kw in SHAPES:
    for impl in ('before', 'after', 'after+conv'):
        after.causal_conv = conv1d_path if impl == 'after+conv' else _causal_conv
        try:
            sps, peak, ok = run(before if impl == 'before' else after, bs, kw)
            print(f'{label + " B=" + str(bs):<16}{impl:<13}{sps:>8.3f}{peak:>9.2f}'
                  f'{bs * T / sps:>9,.0f}  {ok}', flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f'{label + " B=" + str(bs):<16}{impl:<13}{"OOM":>8}', flush=True)
        if DEV == 'cuda':
            torch.cuda.empty_cache()
after.causal_conv = _causal_conv

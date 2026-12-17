"""CNN + RNN: DOES MORE CONVOLUTION AROUND SARYU'S RECURRENCE HELP?

Every Saryu block already opens with a depthwise causal convolution of width 4. This asks whether
more convolution helps, in three forms, against the plain stack -- same harness, data, steps,
evaluation and seeds as evidence/growth.py, whose `base` arm (8 Saryu blocks, bpc 1.5903 / 1.5956)
is the baseline and is not re-run:

  wideconv   8 Saryu blocks, each block's depthwise conv widened from 4 to 32 characters
  hybrid     S S S C S S S C: 6 Saryu blocks + 2 gated causal CNN blocks (the 3:1 pattern, with a
             CNN where attention would go). CNN block: LayerNorm -> Linear(d, 2E) -> depthwise causal
             conv (width 3) on both halves -> GLU -> Linear(E, d), residual; then SwiGLU, residual.
  dilated    as hybrid, but each CNN block is a stack of 4 dilated convs (dilations 1, 2, 4, 8),
             so one block sees 31 characters back, as in WaveNet / ByteNet
  cnnonly    8 CNN blocks (dilated), no recurrence at all: how much the RNN is carrying
The CNN block's width E is chosen so every arm lands within ~5% of the baseline's 23.7M params.

REGISTERED PREDICTION, before running: none of the three convolutional arms beats base by more than
the seed spread (~0.005 bpc) -- the width-4 conv plus the SwiGLU already cover local structure at
character level. cnnonly is clearly worse than base. A win for any arm on both seeds falsifies this.

    python evidence/cnn_rnn.py      Environment: as evidence/growth.py, ARMS ('wideconv,hybrid,dilated,cnnonly')
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ARMS', 'wideconv,hybrid,dilated,cnnonly')
import growth as G  # noqa: E402  -- the same corpus, training loop and evaluation
from saryu.model import SwiGLU  # noqa: E402


class CausalDW(nn.Module):
    """Depthwise causal conv with dilation."""

    def __init__(self, c, k, dil):
        super().__init__()
        self.k, self.dil = k, dil
        self.conv = nn.Conv1d(c, c, k, groups=c, dilation=dil)

    def forward(self, x):                                    # [B, L, C]
        pad = (self.k - 1) * self.dil
        return self.conv(F.pad(x.transpose(1, 2), (pad, 0))).transpose(1, 2)


class CNNMix(nn.Module):
    """Gated causal CNN mixer: up to 2E, depthwise causal conv(s), GLU, down to d."""

    def __init__(self, d, e, dilations):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.up = nn.Linear(d, 2 * e)
        self.convs = nn.ModuleList([CausalDW(2 * e, 3, dl) for dl in dilations])
        self.down = nn.Linear(e, d)

    def forward(self, x):
        h = self.up(self.ln(x))
        for c in self.convs:
            h = h + c(h)                                     # residual inside the conv stack
        a, b = h.chunk(2, dim=-1)
        return self.down(a * torch.sigmoid(b))


class CNNBlock(nn.Module):
    def __init__(self, d, e, dilations):
        super().__init__()
        self.mix, self.ffn = CNNMix(d, e, dilations), SwiGLU(d)

    def forward(self, x):
        x = x + self.mix(x)
        return x + self.ffn(x)


def cnn_width(d):
    """E such that a CNN block has about the parameters of a Saryu block (mixer + SwiGLU)."""
    saryu = sum(p.numel() for p in G.Block(d).parameters())
    ffn = sum(p.numel() for p in SwiGLU(d).parameters())
    # CNN mixer params ~ d*2E (up) + E*d (down) = 3 d E
    return max(64, int((saryu - ffn) / (3 * d)))


def build(arm, vocab):
    d = G.D
    m = G.Stack(vocab, d, 0, 8, 0, False)
    blocks = m.cores[0]
    e = cnn_width(d)
    if arm == 'wideconv':
        for b in blocks:
            b.mix.conv = nn.Conv1d(d, d, 32, groups=d, padding=31)   # causal_conv reads kernel_size
    elif arm in ('hybrid', 'dilated'):
        dil = [1] if arm == 'hybrid' else [1, 2, 4, 8]
        for i in (3, 7):
            blocks[i] = CNNBlock(d, e, dil)
    elif arm == 'cnnonly':
        for i in range(8):
            blocks[i] = CNNBlock(d, e, [1, 2, 4, 8])
    else:
        raise ValueError(arm)
    return m, None


G.build = build

if __name__ == '__main__':
    G.main()

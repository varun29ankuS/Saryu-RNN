"""DOES A RECURRENT LANGUAGE MODEL CONVERGE ON THE SAME REPRESENTATION AS VISION MODELS?

The Platonic Representation Hypothesis (Huh, Cheung, Wang, Isola 2024) measured that language
models' representations of captions align with vision models' representations of the matching
images, more so for more capable models; "Words That Make Language Models Perceive" (Wang, Isola,
Cheung, NeurIPS 2026, arXiv 2510.02425) builds on it. Every model in both papers is a transformer.
This measures a recurrent one.

SETUP, as the PRH code (github.com/minyoungg/platonic-rep, dataset minhuh/prh rev wit_1024): 1024
Wikipedia image-caption pairs. Image features: DINOv2-base, mean-pooled per layer. Text features:
mean-pooled hidden states per layer. Score: mutual k-NN alignment (k=10) for every pair of layers,
reported as the max -- the PRH convention.

Text models:
  saryu-25m      checkpoints/saryu_25m.pt, character-level, trained on enwik8 (Wikipedia)
  saryu-random   the same architecture, untrained: the floor for this tokenisation and shape
  qwen3-0.6b     transformer, the smallest model in the sensory paper      (reference, not matched)
  violetto       transformer, 1B, maths reasoning                          (reference, not matched)
  + MATCHED=path a transformer trained like saryu-25m (scripts/train.py ARCH=transformer): the only
    comparison that isolates recurrence from size and data. Not yet trained.

REGISTERED PREDICTION: saryu-25m aligns above saryu-random (training moves it toward the images).
Against a matched transformer: no prediction until one exists. The references are NOT matched in
size, data or tokenisation, so saryu vs qwen/violetto says nothing about recurrence by itself.

    python evidence/platonic.py      Environment: MODELS ('saryu-25m,saryu-random,qwen3-0.6b'; 'violetto' needs its code),
                                     K (10), N (1024), VIOLETTO (checkpoint dir, else downloaded)
"""
import glob
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from saryu.model import SaryuV3LM, load_checkpoint  # noqa: E402

MODELS = os.environ.get('MODELS', 'saryu-25m,saryu-random,qwen3-0.6b').split(',')
K, N = int(os.environ.get('K', 10)), int(os.environ.get('N', 1024))
OUT = os.environ.get('OUT', '/kaggle/working' if os.path.exists('/kaggle') else '.')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
T0 = time.time()


def log(msg):
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


# ---------------------------------------------------------------- the metric (PRH's mutual_knn)
def mutual_knn(a, b, k):
    a, b = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
    def knn(x):
        s = x @ x.T
        s.fill_diagonal_(-1e8)
        return s.topk(k, dim=1).indices
    ka, kb = knn(a), knn(b)
    n = a.shape[0]
    ma = torch.zeros(n, n)
    mb = torch.zeros(n, n)
    r = torch.arange(n)[:, None]
    ma[r, ka] = 1.0
    mb[r, kb] = 1.0
    return float(((ma * mb).sum(1) / k).mean())


def best_alignment(img_layers, txt_layers, k):
    best, where = -1.0, None
    for i, a in enumerate(img_layers):
        for j, b in enumerate(txt_layers):
            s = mutual_knn(a, b, k)
            if s > best:
                best, where = s, (i, j)
    return best, where


# ---------------------------------------------------------------- data
def wit():
    from datasets import load_dataset
    ds = load_dataset('minhuh/prh', revision='wit_1024', split='train')
    ds = ds.select(range(min(N, len(ds))))
    caps = [t[0] if isinstance(t, list) else t for t in ds['text']]
    return ds['image'], caps


@torch.no_grad()
def dinov2(images):
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
    m = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    layers = None
    for s in range(0, len(images), 32):
        x = proc(images=[im.convert('RGB') for im in images[s:s + 32]], return_tensors='pt').to(dev)
        hs = m(**x, output_hidden_states=True).hidden_states
        pooled = [h.mean(1).cpu() for h in hs]
        layers = pooled if layers is None else [torch.cat([a, b]) for a, b in zip(layers, pooled)]
    return layers


# ---------------------------------------------------------------- text models
def enwik8_vocab():
    """scripts/train.py's code-point vocabulary: code points seen >= 100 times in enwik8 -> 1..V-1."""
    cands = glob.glob('/kaggle/input/**/enwik8', recursive=True) + [os.path.join(ROOT, 'corpus', 'enwik8')]
    path = next((p for p in cands if os.path.exists(p)), None)
    if path:
        data = open(path, 'rb').read()
    else:
        raw = urllib.request.urlopen('http://mattmahoney.net/dc/enwik8.zip', timeout=300).read()
        data = zipfile.ZipFile(io.BytesIO(raw)).read('enwik8')
    cps = np.frombuffer(data.decode('utf-8', errors='ignore').encode('utf-32-le'), dtype=np.uint32)
    uniq, counts = np.unique(cps, return_counts=True)
    keep = np.sort(uniq[counts >= 100])
    return {int(c): i + 1 for i, c in enumerate(keep)}


@torch.no_grad()
def saryu_layers(m, caps, vocab):
    m = m.to(dev).eval()
    out = None
    for c in caps:
        ids = torch.tensor([[vocab.get(ord(ch), 0) for ch in c[:512]] or [0]], device=dev)
        x = m.emb(ids)
        per = [x.mean(1)]
        for a, mix, ffn in zip(m.is_attn, m.mix, m.ffn):
            x = x + (mix(x) if a else mix(x, None, None))
            x = x + ffn(x)
            per.append(x.mean(1))
        per = [p.cpu() for p in per]
        out = per if out is None else [torch.cat([a, b]) for a, b in zip(out, per)]
    return out


@torch.no_grad()
def hf_layers(name, caps):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModel.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval()
    out = None
    for c in caps:
        x = tok(c, return_tensors='pt', truncation=True, max_length=256).to(dev)
        hs = m(**x, output_hidden_states=True).hidden_states
        per = [h[0].mean(0, keepdim=True).float().cpu() for h in hs]
        out = per if out is None else [torch.cat([a, b]) for a, b in zip(out, per)]
    return out


@torch.no_grad()
def violetto_layers(caps):
    sys.path.insert(0, os.path.join(ROOT, 'violetto_src'))
    from violetto.model import Violetto
    from tokenizers import Tokenizer
    ck = os.environ.get('VIOLETTO')
    if not ck:
        ck = '/kaggle/tmp/violetto' if os.path.exists('/kaggle') else 'violetto_ckpt'
        os.makedirs(ck, exist_ok=True)
        base = 'https://huggingface.co/paradigma-inc/limite-1b-violetto/resolve/main/'
        for f in ('config.json', 'tokenizer.json', 'model.safetensors'):
            if not os.path.exists(os.path.join(ck, f)):
                urllib.request.urlretrieve(base + f, os.path.join(ck, f))
    m = Violetto.load(ck, device=dev)
    tok = Tokenizer.from_file(os.path.join(ck, 'tokenizer.json'))
    out = None
    for c in caps:
        ids = tok.encode(c, add_special_tokens=False).ids[:256] or [0]
        x0 = torch.tensor([ids], device=dev)
        per = []
        m(x0, m.new_cache(1, len(ids) + 1), logits_last_only=True,
          layer_hook=lambda i, x: per.append(x[0].mean(0, keepdim=True).float().cpu()))
        out = per if out is None else [torch.cat([a, b]) for a, b in zip(out, per)]
    return out


def ckpt_25m():
    found = glob.glob('/kaggle/input/**/saryu_25m.pt', recursive=True)
    return found[0] if found else os.path.join(ROOT, 'checkpoints', 'saryu_25m.pt')


def main():
    images, caps = wit()
    log(f'{dev} | {len(caps)} image-caption pairs | k={K} | models {MODELS}')
    img = dinov2(images)
    log(f'DINOv2 features: {len(img)} layers x {tuple(img[-1].shape)}')
    results = {}
    vocab = None
    for name in MODELS:
        t = time.time()
        if name in ('saryu-25m', 'saryu-random'):
            vocab = vocab or enwik8_vocab()
            if name == 'saryu-25m':
                m, _ = load_checkpoint(ckpt_25m())
            else:
                ref, _ = load_checkpoint(ckpt_25m())
                torch.manual_seed(0)
                m = SaryuV3LM(**ref.config)
            txt = saryu_layers(m, caps, vocab)
        elif name == 'qwen3-0.6b':
            txt = hf_layers('Qwen/Qwen3-0.6B', caps)
        elif name == 'violetto':
            txt = violetto_layers(caps)
        elif name.startswith('matched='):
            path = name.split('=', 1)[1]
            if not os.path.exists(path):              # Kaggle mount paths vary: find it by name
                found = glob.glob('/kaggle/input/**/' + os.path.basename(path), recursive=True)
                if not found:
                    raise FileNotFoundError(path)
                path = found[0]
            m, _ = load_checkpoint(path)
            vocab = vocab or enwik8_vocab()
            txt = saryu_layers(m, caps, vocab)
        else:
            raise ValueError(name)
        score, where = best_alignment(img, txt, K)
        results[name] = dict(alignment=score, img_layer=where[0], txt_layer=where[1], txt_layers=len(txt),
                             minutes=round((time.time() - t) / 60, 1))
        log(f'RESULT {name}: mutual-kNN@{K} {score:.4f} (image layer {where[0]}, text layer {where[1]} of {len(txt)})')
        with open(os.path.join(OUT, 'platonic_result.json'), 'w') as f:
            json.dump(results, f, indent=1)
    # the chance level for this k and n: two random neighbour sets overlap k/n on average
    log(f'chance: {K / (len(caps) - 1):.4f}')


if __name__ == '__main__':
    main()

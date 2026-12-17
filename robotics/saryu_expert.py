"""Saryu inside SmolVLA's action expert.

SmolVLA (LeRobot, Apache-2.0) runs a 16-layer action expert beside its vision-language backbone. With the
default config (attention_mode="cross_attn", self_attn_every_n_layers=2) the even layers are joint
self-attention -- the 50 action tokens attend to the prefix (images, language, state) and causally to one
another -- and the odd layers are cross-attention from the actions to the backbone's keys and values.

This module replaces the EXPERT half of every even layer with a Saryu mixer: the action chunk is read as a
sequence by a SaryuV3Block (fixed-size state, causal by construction), then projected to the attention
output width so the layer's own o_proj, residual and MLP are reused. The backbone half of those layers,
and every cross-attention layer, are untouched: the expert still looks up the scene through the odd layers.
This is the placement arXiv 2608.21407 tested with a state-space block (+7.8 points on LIBERO at 50-step
chunks). The output projection starts at zero, so a patched model begins as the teacher minus its expert
self-attention and learns the rest.

    import robotics.saryu_expert as S; S.patch()   # before lerobot builds the policy
Environment: SARYU_EXPERT (1 to patch), SARYU_CHUNK (8, the parallel kernel's chunk length),
SARYU_LR_MULT (1; learning-rate multiplier for the new Saryu mixers)

BACKBONE (SARYU_VLM=1). The vision-language backbone reads the prefix -- image tokens, the instruction and the
robot state -- with self-attention in all 32 layers. With SARYU_VLM=1, three layers in every four (all but
i % SARYU_VLM_KEEP == KEEP-1) read the prefix with a PrefixMixer instead: a forward and a backward Saryu
block (the prefix is bidirectional), padding moved out of the way so it is invisible to the recurrence.
The one-in-four layers keep attention: Saryu's 3:1 layout. Every layer still produces the keys and values
the action expert cross-attends to, from its own (now Saryu-fed) input.
  SARYU_VLM_MODE=distill  the teacher's attention output still flows on; each mixer is trained to reproduce
                          it from the same input (teacher-forced, per-layer, relative MSE). Cheap: no
                          gradient crosses layers. Only the mixers are optimised.
  SARYU_VLM_MODE=replace  the mixers' output flows on (the converted model); trained end to end on the
                          action loss plus SARYU_DISTILL_W x the distillation loss.
  SARYU_VLM_WIDTH (480) inner width of the mixers; SARYU_VLM_KEEP (4).
  SARYU_VLM_LAYERS ('' = every layer but i % KEEP == KEEP-1; 'all'; or '0,1,2,...') the converted layers;
  SARYU_VLM_CREATE (default = LAYERS) the mixers that exist, so a checkpoint distilled for all 32 loads cleanly.
  Distillation losses are taken after each layer's o_proj, on what actually enters the residual stream.
  SARYU_KV_W (0) in replace mode: also align every backbone layer's keys and values -- what the action expert
  cross-attends to -- with the original backbone's, captured by a no-grad teacher pass on the same batch.

TASK MEMORY (SARYU_MEM=1): a Saryu block reads the arm's state over the whole episode so far and adds one
memory token to the prefix -- see patch_memory. SARYU_MEM_LEN (100), SARYU_MEM_STRIDE (4), SARYU_MEM_WIDTH (256).
"""
import os
import sys

import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from saryu.model import SaryuV3Block  # noqa: E402


class SaryuMixer(nn.Module):
    """Normalised expert tokens [B, T, d] -> attention-output-shaped tokens [B, T, H*D]."""

    def __init__(self, d, out, chunk):
        super().__init__()
        self.block = SaryuV3Block(d, chunk=chunk)
        self.out = nn.Linear(d, out, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h):
        x = h.to(self.out.weight.dtype)         # the policy may cast its modules; follow ours
        return self.out(x + self.block(x))


class PrefixMixer(nn.Module):
    """Bidirectional Saryu mixer for the backbone prefix: [B, L, d] normalised tokens -> [B, L, out]."""

    def __init__(self, d, out, width, chunk):
        super().__init__()
        self.down = nn.Linear(d, width, bias=False)
        self.fwd = SaryuV3Block(width, chunk=chunk)
        self.bwd = SaryuV3Block(width, chunk=chunk)
        self.up = nn.Linear(width, out, bias=False)

    def forward(self, h, keep):
        x = self.down(h.to(self.down.weight.dtype))
        B, L, _ = x.shape
        # stable-sort real tokens to the front: padding then sits at the end of the forward scan and
        # the start of the backward scan, where holding the state makes it exactly invisible
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
        inv = torch.argsort(order, dim=1)
        xs = torch.gather(x, 1, order[..., None].expand_as(x))
        ks = torch.gather(keep, 1, order)
        y = self.fwd(xs, keep=ks) + self.bwd(xs.flip(1), keep=ks.flip(1)).flip(1)
        y = torch.gather(y, 1, inv[..., None].expand_as(y))
        return self.up(x + y) * keep[..., None].to(x.dtype)


def patch():
    if os.environ.get('SARYU_MEM', '0') == '1':
        patch_memory()
    if os.environ.get('SARYU_EXPERT', '1') != '1' and os.environ.get('SARYU_VLM', '0') != '1':
        return
    from lerobot.policies.smolvla import smolvlm_with_expert as W
    from lerobot.policies.smolvla import modeling_smolvla as MS
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    SmolVLAPolicy = MS.SmolVLAPolicy
    cls = W.SmolVLMWithExpertModel
    if getattr(cls, '_saryu_patched', False):
        return
    orig_init, orig_attn = cls.__init__, cls.forward_attn_layer
    orig_cross, orig_fwd = cls.forward_cross_attn_layer, cls.forward
    chunk = int(os.environ.get('SARYU_CHUNK', 8))
    expert_on = os.environ.get('SARYU_EXPERT', '1') == '1'
    vlm_on = os.environ.get('SARYU_VLM', '0') == '1'
    mode = os.environ.get('SARYU_VLM_MODE', 'distill')
    keep_every = int(os.environ.get('SARYU_VLM_KEEP', 4))
    vlm_width = int(os.environ.get('SARYU_VLM_WIDTH', 480))
    distill_w = float(os.environ.get('SARYU_DISTILL_W', 1.0))
    kv_w = float(os.environ.get('SARYU_KV_W', 0.0))
    lr_mult = float(os.environ.get('SARYU_LR_MULT', 1))

    def layer_set(spec, n):
        """'all' | '' (every layer but i % KEEP == KEEP-1) | '0,1,2,...'"""
        spec = (spec or '').strip()
        if spec == 'all':
            return list(range(n))
        if spec:
            return sorted(int(x) for x in spec.split(','))
        return [i for i in range(n) if i % keep_every != keep_every - 1]

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        self._saryu_aux = []
        tc = self.config.text_config
        width = tc.num_attention_heads * tc.head_dim           # the attention output width
        mixers = {}
        if expert_on and 'cross' in self.attention_mode and self.self_attn_every_n_layers > 0:
            mult = self.num_vlm_layers // self.num_expert_layers
            for i in range(self.num_vlm_layers):
                has_expert = mult > 0 and i % mult == 0
                if has_expert and i % self.self_attn_every_n_layers == 0:
                    mixers[str(i)] = SaryuMixer(self.expert_hidden_size, width, chunk)
        self.saryu = nn.ModuleDict(mixers)
        vm = {}
        if vlm_on:
            # mixers that exist (SARYU_VLM_CREATE, so a checkpoint distilled for all 32 layers loads cleanly)
            # and mixers that are used (SARYU_VLM_LAYERS, the chosen 24)
            active = layer_set(os.environ.get('SARYU_VLM_LAYERS', ''), self.num_vlm_layers)
            create = layer_set(os.environ.get('SARYU_VLM_CREATE', '') or os.environ.get('SARYU_VLM_LAYERS', ''),
                               self.num_vlm_layers)
            for i in sorted(set(create) | set(active)):
                vm[str(i)] = PrefixMixer(tc.hidden_size, width, vlm_width, chunk)
            CTRL['active'] = set(active)
        self.saryu_vlm = nn.ModuleDict(vm)
        n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
        print(f'Saryu expert: {len(mixers)} self-attention layers replaced ({n(self.saryu):.1f}M new params)',
              flush=True)
        if vm:
            print(f'Saryu backbone: {len(vm)} mixers ({n(self.saryu_vlm):.1f}M params), active in '
                  f'{len(CTRL["active"])} of {self.num_vlm_layers} layers {sorted(CTRL["active"])}, mode={mode}',
                  flush=True)

    def kv(model_layers, i, prefix):
        """This layer's (pre-RoPE) keys and values for the prefix: what the action expert reads."""
        layer = model_layers[0][i]
        h = layer.input_layernorm(prefix).to(layer.self_attn.k_proj.weight.dtype)
        return layer.self_attn.k_proj(h), layer.self_attn.v_proj(h)

    def watch_input(self, model_layers, i, prefix, attention_mask):
        """At a backbone layer's input: record the teacher's K/V, or align the student's to them."""
        if prefix is None:
            return
        rec, ref = CTRL.get('record_kv'), CTRL.get('kv_teacher')
        if rec is None and ref is None:
            return
        Lp = prefix.shape[1]
        keep = attention_mask[:, :Lp, :Lp].any(-1)
        if rec is not None:
            with torch.no_grad():
                rec[i] = tuple(t.detach() for t in kv(model_layers, i, prefix)) + (keep,)
        elif ref is not None and i in ref and self.training and torch.is_grad_enabled() and kv_w > 0:
            k, v = kv(model_layers, i, prefix)
            tk, tv, _ = ref[i]
            self._saryu_aux.append(('kv', i, kv_w * 0.5 * (rel_mse(k, tk, keep) + rel_mse(v, tv, keep))))

    def fast_ok(self, i):
        """May the inference prefill skip this layer's attention? Only when the layer is converted, nothing
        needs the original attention (no teacher pass, no recording, no training) and SARYU_FAST is on."""
        mixers = getattr(self, 'saryu_vlm', None)
        if (not mixers or str(i) not in mixers or self.training or os.environ.get('SARYU_FAST', '1') != '1'
                or CTRL.get('no_fast') or CTRL.get('bypass') or CTRL.get('record_att') is not None):
            return False
        only = CTRL.get('only')
        use = (i == only) if only is not None else (i in CTRL.get('active', ()))
        return use and (mode == 'replace' or CTRL.get('force_replace', False))

    def prefix_fix(self, model_layers, layer_idx, prefix, att, attention_mask):
        """A backbone layer's prefix attention output [B, Lp, H*D] -> the Saryu mixer's output (when the
        layer is converted), or the original attention (with a distillation loss recorded when distilling)."""
        mixers = getattr(self, 'saryu_vlm', None)
        if not mixers or str(layer_idx) not in mixers:
            return att
        Lp = prefix.shape[1]
        keep = attention_mask[:, :Lp, :Lp].any(-1)
        layer = model_layers[0][layer_idx]
        h = layer.input_layernorm(prefix)
        if CTRL.get('record_att') is not None:
            CTRL['record_att'][layer_idx] = (h.detach(), att.detach(), keep)
        learn = self.training and torch.is_grad_enabled()
        o = layer.self_attn.o_proj           # losses are taken after it, on what enters the residual stream
        if CTRL.get('bypass'):
            return att
        only = CTRL.get('only')
        use = (layer_idx == only) if only is not None else (layer_idx in CTRL.get('active', ()))
        replace = (mode == 'replace' or CTRL.get('force_replace')) and use
        if not replace:
            if mode == 'distill' and learn:
                y = mixers[str(layer_idx)](h.detach(), keep)
                tgt = o(att.detach().to(o.weight.dtype)).detach()
                self._saryu_aux.append(('distill', layer_idx, rel_mse(o(y.to(o.weight.dtype)), tgt, keep)))
            return att
        y = mixers[str(layer_idx)](h, keep)
        if learn and distill_w > 0:
            tgt = o(att.detach().to(o.weight.dtype)).detach()
            self._saryu_aux.append(('distill', layer_idx, distill_w * rel_mse(o(y.to(o.weight.dtype)), tgt, keep)))
        return y.to(att.dtype)

    def forward_attn_layer(self, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                           batch_size, head_dim, use_cache=True, past_key_values=None):
        prefix = inputs_embeds[0]
        suffix = inputs_embeds[1] if len(inputs_embeds) > 1 else None
        watch_input(self, model_layers, layer_idx, prefix, attention_mask)
        mixers = getattr(self, 'saryu', None)
        if mixers and str(layer_idx) in mixers and suffix is not None:
            outs = []
            if prefix is not None:      # the backbone half (the prefix never attends to actions)
                (att,), past_key_values = orig_attn(self, model_layers, [prefix, None], layer_idx, position_ids,
                                                    attention_mask, batch_size, head_dim, use_cache=use_cache,
                                                    past_key_values=past_key_values)
                outs.append(prefix_fix(self, model_layers, layer_idx, prefix, att, attention_mask))
            layer = model_layers[1][layer_idx]
            y = mixers[str(layer_idx)](layer.input_layernorm(suffix))
            outs.append(y.to(outs[0].dtype) if outs else y)
            return [torch.cat(outs, dim=1)], past_key_values
        if (prefix is not None and suffix is None and use_cache and past_key_values is not None
                and fast_ok(self, layer_idx)):
            # inference prefill of a converted layer: only what the action expert needs (this layer's K/V,
            # into the cache) and the mixer's output -- the original attention is never computed
            layer = model_layers[0][layer_idx]
            Lp = prefix.shape[1]
            h = layer.input_layernorm(prefix)
            hh = h.to(layer.self_attn.k_proj.weight.dtype)
            shape = (*hh.shape[:-1], -1, layer.self_attn.head_dim)
            k = layer.self_attn.k_proj(hh).view(shape)
            v = layer.self_attn.v_proj(hh).view(shape)
            pos = position_ids[:, :Lp] if position_ids.shape[1] > Lp else position_ids
            k = W.apply_rope(k, pos)
            past_key_values.update(k.transpose(1, 2), v.transpose(1, 2), layer_idx)
            y = self.saryu_vlm[str(layer_idx)](h, attention_mask[:, :Lp, :Lp].any(-1))
            return [y.to(layer.self_attn.o_proj.weight.dtype)], past_key_values
        (att,), past_key_values = orig_attn(self, model_layers, inputs_embeds, layer_idx, position_ids,
                                            attention_mask, batch_size, head_dim, use_cache=use_cache,
                                            past_key_values=past_key_values)
        if prefix is not None:
            Lp = prefix.shape[1]
            fixed = prefix_fix(self, model_layers, layer_idx, prefix, att[:, :Lp], attention_mask)
            att = torch.cat([fixed, att[:, Lp:]], dim=1) if att.shape[1] > Lp else fixed
        return [att], past_key_values

    def forward_cross_attn_layer(self, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                                 batch_size, head_dim, use_cache=True, past_key_values=None):
        if len(inputs_embeds) == 2 and inputs_embeds[0] is not None and not past_key_values:
            watch_input(self, model_layers, layer_idx, inputs_embeds[0], attention_mask)
        outs, past_key_values = orig_cross(self, model_layers, inputs_embeds, layer_idx, position_ids,
                                           attention_mask, batch_size, head_dim, use_cache=use_cache,
                                           past_key_values=past_key_values)
        # The training pass computes the prefix's self-attention here (outs[0]); inference does it in the
        # prefill, through forward_attn_layer above. Both go through prefix_fix.
        if len(outs) == 2 and inputs_embeds[0] is not None:
            outs = [prefix_fix(self, model_layers, layer_idx, inputs_embeds[0], outs[0], attention_mask),
                    outs[1]]
        return outs, past_key_values

    def forward(self, *a, **k):
        self._saryu_aux = []
        return orig_fwd(self, *a, **k)

    cls.__init__ = __init__
    cls.forward_attn_layer = forward_attn_layer
    cls.forward_cross_attn_layer = forward_cross_attn_layer
    cls.forward = forward
    cls._saryu_patched = True

    def teacher_kv(policy, batch):
        """Run the prefix once through the ORIGINAL backbone (mixers bypassed, no grad) and keep every
        layer's K/V: the targets the converted backbone is aligned to."""
        m = policy.model
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        rec = {}
        prev = dict(CTRL)
        CTRL.update(bypass=True, record_kv=rec, kv_teacher=None)
        try:
            with torch.no_grad():
                pe, pp, pa = m.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                                            batch[OBS_LANGUAGE_ATTENTION_MASK], state=state)
                att = MS.make_att_2d_masks(pp, pa)
                pos = torch.cumsum(pp, dim=1) - 1
                m.vlm_with_expert.forward(attention_mask=att, position_ids=pos, past_key_values=None,
                                          inputs_embeds=[pe, None], use_cache=True)
        finally:
            CTRL.clear(); CTRL.update(prev)
        return rec

    orig_policy_fwd = SmolVLAPolicy.forward

    def policy_forward(self, batch, noise=None, time=None, reduction='mean'):
        if vlm_on and mode == 'replace' and kv_w > 0 and self.training:
            CTRL['kv_teacher'] = teacher_kv(self, batch)
        try:
            loss, d = orig_policy_fwd(self, batch, noise=noise, time=time, reduction=reduction)
        finally:
            CTRL['kv_teacher'] = None
        aux = getattr(self.model.vlm_with_expert, '_saryu_aux', [])
        if aux:
            dist = [v for kind, _, v in aux if kind == 'distill']
            kvs = [v for kind, _, v in aux if kind == 'kv']
            if dist:
                d['saryu_distill'] = torch.stack(dist).mean().item()
            if kvs:
                d['saryu_kv'] = torch.stack(kvs).mean().item()
            a = torch.stack([v for _, _, v in aux]).mean()
            # distill: only the backbone mixers learn, from this loss alone (the action loss has no path
            # to them while the teacher's attention flows on)
            loss = a if mode == 'distill' else loss + a
        return loss, d
    SmolVLAPolicy.forward = policy_forward

    # The new mixers start from scratch while everything else is pretrained: their own learning rate
    # (SARYU_LR_MULT x the policy's). LeRobot passes these groups to its optimizer.
    def get_optim_params(self):
        base = self.config.optimizer_lr
        named = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        vlm = [p for n, p in named if '.saryu_vlm.' in n]
        exp = [p for n, p in named if '.saryu.' in n]
        if vlm_on and mode == 'distill':
            # nothing but the backbone mixers learns, so nothing else should build a graph: frees the
            # memory the expert's activations took, for a bigger batch
            frozen = 0
            for n, p in self.named_parameters():
                if '.saryu_vlm.' not in n and p.requires_grad:
                    p.requires_grad_(False); frozen += 1
            print(f'optimizer: distill -- {len(vlm)} backbone-mixer tensors only, lr {base * lr_mult:.1e}; '
                  f'{frozen} other tensors frozen', flush=True)
            return [{'params': vlm, 'lr': base * lr_mult}]
        ids = {id(p) for p in vlm + exp}
        old = [p for n, p in named if id(p) not in ids]
        print(f'optimizer: {len(vlm) + len(exp)} Saryu tensors at {lr_mult}x lr, {len(old)} others at {base:.1e}',
              flush=True)
        return [g for g in ({'params': old}, {'params': vlm + exp, 'lr': base * lr_mult}) if g['params']]
    SmolVLAPolicy.get_optim_params = get_optim_params


# Runtime switches for measurement and for the teacher pass (see robotics/vla_measure.py):
#   bypass        every converted layer runs the original attention (the teacher)
#   only          convert just this one layer (swap-damage measurement)
#   force_replace use the mixers even when SARYU_VLM_MODE=distill (to measure a distilled checkpoint)
#   record_att    dict to fill with each layer's (normed input, attention output, keep) on the prefix
#   record_kv     dict to fill with each layer's teacher (K, V, keep)
#   kv_teacher    the recorded teacher K/V the student is aligned to during training
#   active        the layers that are converted
CTRL = {}


def rel_mse(y, t, keep):
    """Relative squared error over real tokens: 1.0 = no better than predicting zero."""
    m = keep[..., None].to(y.dtype)
    t = t.to(y.dtype)
    return ((y - t) ** 2 * m).sum() / ((t ** 2) * m).sum().clamp_min(1e-6)


# ---------------------------------------------------------------------------------------------------------
# TASK MEMORY (SARYU_MEM=1). SmolVLA sees one moment: the current images, the instruction and the current arm
# state. Nothing tells it what it has already done. Here a Saryu block reads the arm's state over the whole
# episode so far (every SARYU_MEM_STRIDE-th step, SARYU_MEM_LEN samples back: 4 x 100 = 400 steps, the
# length of the longest LIBERO tasks) and its output joins the prefix as one extra token, the task memory.
# Training reads the history from the dataset (LeRobot delta_timestamps on observation.state, padded before
# the episode starts); on the robot the same states arrive one step at a time into a buffer that reset()
# clears. The two produce the same history tensor (test_vla_wiring checks it), and padded steps hold the
# Saryu state, so an episode's first steps and the dataset's padding are the same thing.
# ---------------------------------------------------------------------------------------------------------
MEM_LEN = int(os.environ.get('SARYU_MEM_LEN', 100))
MEM_STRIDE = int(os.environ.get('SARYU_MEM_STRIDE', 4))
MEM_WIDTH = int(os.environ.get('SARYU_MEM_WIDTH', 256))


class TaskMemory(nn.Module):
    """Arm-state history [B, T, s] (+ keep [B, T]) -> one memory token [B, 1, d]."""

    def __init__(self, s, d, width, chunk):
        super().__init__()
        self.inp = nn.Linear(s, width)
        self.block = SaryuV3Block(width, chunk=chunk)
        self.out = nn.Linear(width, d, bias=False)
        nn.init.zeros_(self.out.weight)                   # starts as a blank token; learns what to carry

    def forward(self, hist, keep):
        x = self.inp(hist.to(self.inp.weight.dtype))
        y = x + self.block(x, keep=keep)
        return self.out(y[:, -1:])                        # the state after the most recent step


def history_offsets():
    """Frame offsets of the memory's inputs, oldest first, ending at the current frame (0)."""
    return [-(MEM_LEN - 1 - i) * MEM_STRIDE for i in range(MEM_LEN)]


def buffer_history(buf):
    """On the robot: the list of per-step states since reset() -> (hist [B, MEM_LEN, s], keep [B, MEM_LEN]),
    the same samples the dataset gives in training; steps before the episode began are padding."""
    n = len(buf)
    rows, keep = [], []
    for off in history_offsets():
        j = n - 1 + off
        rows.append(buf[max(j, 0)])
        keep.append(j >= 0)
    hist = torch.stack(rows, dim=1)
    k = torch.tensor(keep, device=hist.device)[None].expand(hist.shape[0], -1)
    return hist, k


def patch_memory():
    from lerobot.datasets import factory
    from lerobot.policies.smolvla import modeling_smolvla as MS
    from lerobot.utils.constants import OBS_STATE
    if getattr(MS.VLAFlowMatching, '_saryu_mem', False):
        return
    chunk = int(os.environ.get('SARYU_CHUNK', 8))

    orig_resolve = factory.resolve_delta_timestamps

    def resolve_delta_timestamps(cfg, ds_meta):
        d = orig_resolve(cfg, ds_meta) or {}
        if OBS_STATE in ds_meta.features:
            d[OBS_STATE] = [o / ds_meta.fps for o in history_offsets()]
        return d or None
    factory.resolve_delta_timestamps = resolve_delta_timestamps

    F = MS.VLAFlowMatching
    orig_init, orig_embed = F.__init__, F.embed_prefix

    def __init__(self, config, *a, **k):
        orig_init(self, config, *a, **k)
        d = self.vlm_with_expert.config.text_config.hidden_size
        s = config.input_features[OBS_STATE].shape[0]
        self.saryu_mem = TaskMemory(s, d, MEM_WIDTH, chunk)
        self._mem = None
        print(f'Saryu task memory: {MEM_LEN} states x every {MEM_STRIDE} steps -> 1 prefix token '
              f'({sum(p.numel() for p in self.saryu_mem.parameters()) / 1e6:.2f}M params)', flush=True)

    def embed_prefix(self, *a, **k):
        embs, pad, att = orig_embed(self, *a, **k)
        if self._mem is None:
            raise RuntimeError('SARYU_MEM=1 but no arm-state history was set for this forward pass')
        hist, keep = self._mem
        tok = self.saryu_mem(hist, keep).to(embs.dtype)
        one = torch.ones(embs.shape[0], 1, dtype=pad.dtype, device=pad.device)
        # att 0: the memory token joins the state token's block (it sees images, language and state; they
        # do not see it), exactly like the state token itself
        return (torch.cat([embs, tok], 1), torch.cat([pad, one], 1),
                torch.cat([att, torch.zeros_like(one, dtype=att.dtype)], 1))

    F.__init__ = __init__
    F.embed_prefix = embed_prefix
    F._saryu_mem = True

    P = MS.SmolVLAPolicy
    orig_fwd, orig_select, orig_reset = P.forward, P.select_action, P.reset

    def forward(self, batch, *a, **k):
        st = batch[OBS_STATE]
        if st.ndim == 3:                                  # training: history from the dataset
            pad = batch.get(f'{OBS_STATE}_is_pad')
            keep = ~pad if pad is not None else torch.ones(st.shape[:2], dtype=torch.bool, device=st.device)
            self.model._mem = (st, keep)
        try:
            return orig_fwd(self, batch, *a, **k)
        finally:
            self.model._mem = None

    def reset(self):
        orig_reset(self)
        self._mem_buf = []

    def select_action(self, batch, *a, **k):
        buf = self.__dict__.setdefault('_mem_buf', [])
        buf.append(batch[OBS_STATE].detach().clone())
        del buf[:max(0, len(buf) - (MEM_LEN - 1) * MEM_STRIDE - 1)]
        self.model._mem = buffer_history(buf)
        try:
            return orig_select(self, batch, *a, **k)
        finally:
            self.model._mem = None

    P.forward, P.select_action, P.reset = forward, select_action, reset

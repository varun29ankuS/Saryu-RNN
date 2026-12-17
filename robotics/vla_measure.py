"""The gate before any LIBERO hours: how close is the converted backbone to the original, measured on a
fixed held-out set with fixed noise and timesteps (no simulator).

  velocity   ||v_student - v_original||^2 / ||v_original||^2 of the flow-matching velocity the action
             expert predicts, with every chosen layer converted. The number that decides the actions.
  kv         per backbone layer, relative error of the keys and values the action expert reads.
  residual   per converted layer, the mixer's error against the original attention on the original's own
             inputs (after o_proj), split by token type: image / language / state.
  swap       (SWAP=1) convert ONE layer at a time and measure the velocity error: the damage each layer does
             when converted. The 8 most damaging keep attention -- printed as a SARYU_VLM_LAYERS suggestion.

    SARYU_VLM=1 SARYU_VLM_CREATE=all START=<checkpoint dir> python robotics/vla_measure.py
Environment: START (checkpoint dir or 'input'), FRAMES (512), BATCH (16), SWAP (0), KEEP_N (8),
SWAP_BATCHES (8), OUT (/kaggle/working)
"""
import glob
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from robotics import saryu_expert as SE  # noqa: E402

OUT = os.environ.get('OUT', '/kaggle/working')
FRAMES, BATCH = int(os.environ.get('FRAMES', 512)), int(os.environ.get('BATCH', 16))


def resolve(start):
    if start == 'input':
        return os.path.dirname(sorted(glob.glob('/kaggle/input/**/model.safetensors', recursive=True))[-1])
    return start


def main():
    SE.patch()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla import modeling_smolvla as MS
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    path = resolve(os.environ.get('START', 'input'))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = PreTrainedConfig.from_pretrained(path); cfg.device = dev
    policy = MS.SmolVLAPolicy.from_pretrained(path, config=cfg).to(dev).eval()
    pre, _ = make_pre_post_processors(cfg, pretrained_path=path,
                                      preprocessor_overrides={'device_processor': {'device': dev}})
    m, vwe = policy.model, policy.model.vlm_with_expert
    mixers = sorted(int(k) for k in vwe.saryu_vlm.keys())
    active = sorted(SE.CTRL.get('active', ()))
    print(f'MEASURE checkpoint {path} | mixers {len(mixers)} | active {active}', flush=True)

    # fixed held-out frames, spread over the dataset
    n_ep = 32
    from lerobot.datasets import factory
    meta = LeRobotDataset('lerobot/libero', episodes=[0]).meta
    eps = [round(k * (meta.total_episodes - 1) / (n_ep - 1)) for k in range(n_ep)]
    # the policy's own delta timestamps: each frame comes with its 50-step action chunk
    ds = LeRobotDataset('lerobot/libero', episodes=eps, delta_timestamps=factory.resolve_delta_timestamps(cfg, meta))
    step = max(1, len(ds) // FRAMES)
    idx = list(range(0, len(ds), step))[:FRAMES]
    batches = []
    for b0 in range(0, len(idx), BATCH):
        items = [ds[i] for i in idx[b0:b0 + BATCH]]
        batch = torch.utils.data.default_collate(items)
        batches.append(pre(batch))
    g = torch.Generator(device='cpu').manual_seed(0)
    fixed = []
    for b in batches:
        bs = b['observation.state'].shape[0]
        fixed.append((torch.randn(bs, policy.config.chunk_size, policy.config.max_action_dim, generator=g).to(dev),
                      (torch.rand(bs, generator=g) * 0.98 + 0.01).to(dev)))
    print(f'MEASURE {len(idx)} frames from {n_ep} episodes, {len(batches)} batches', flush=True)

    def prefix_inputs(b):
        images, img_masks = policy.prepare_images(b)
        return images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK], policy.prepare_state(b)

    @torch.no_grad()
    def velocity(b, noise, t):
        images, img_masks, lang, lmask, state = prefix_inputs(b)
        actions = policy.prepare_action(b)
        x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
        pe, pp, pa = m.embed_prefix(images, img_masks, lang, lmask, state=state)
        se, sp, sa = m.embed_suffix(x_t, t)
        pad, attm = torch.cat([pp, sp], 1), torch.cat([pa, sa], 1)
        (_, so), _ = vwe.forward(attention_mask=MS.make_att_2d_masks(pad, attm), position_ids=torch.cumsum(pad, 1) - 1,
                                 past_key_values=None, inputs_embeds=[pe, se], use_cache=False)
        return m.action_out_proj(so[:, -policy.config.chunk_size:].float())

    @torch.no_grad()
    def prefill(b, **ctrl):
        images, img_masks, lang, lmask, state = prefix_inputs(b)
        pe, pp, pa = m.embed_prefix(images, img_masks, lang, lmask, state=state)
        SE.CTRL.update(ctrl)
        try:
            vwe.forward(attention_mask=MS.make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, 1) - 1,
                        past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
        finally:
            for k in ctrl:
                SE.CTRL.pop(k, None)
        return pe.shape[1]

    def with_ctrl(fn, **ctrl):
        saved = dict(SE.CTRL); SE.CTRL.update(ctrl)
        try:
            return fn()
        finally:
            SE.CTRL.clear(); SE.CTRL.update(saved)

    def rel(a, b):
        return float(((a.float() - b.float()) ** 2).sum() / (b.float() ** 2).sum().clamp_min(1e-12))

    out = {'checkpoint': path, 'active': active, 'frames': len(idx)}
    # 1. velocity error with the chosen layers converted
    teach = [with_ctrl(lambda b=b, f=f: velocity(b, *f), bypass=True) for b, f in zip(batches, fixed)]
    errs = [rel(with_ctrl(lambda b=b, f=f: velocity(b, *f), force_replace=True), t) for b, f, t in zip(batches, fixed, teach)]
    out['velocity_rel_err'] = sum(errs) / len(errs)
    print(f'MEASURE velocity rel err (all active converted) {out["velocity_rel_err"]:.4f}', flush=True)

    # 2. per-layer K/V error and 3. per-layer residual by token type (a few batches is plenty)
    images, *_ = prefix_inputs(batches[0])
    n_img = vwe.embed_image(images[0]).shape[1]
    kv_err, resid = {}, {}
    for b in batches[:8]:
        rt, rs, ra = {}, {}, {}
        Lp = prefill(b, bypass=True, record_kv=rt, record_att=ra)
        prefill(b, force_replace=True, record_kv=rs)
        for i in rt:
            kv_err.setdefault(i, []).append(0.5 * (rel(rs[i][0], rt[i][0]) + rel(rs[i][1], rt[i][1])))
        types = {'image': slice(0, 2 * n_img), 'language': slice(2 * n_img, Lp - 1), 'state': slice(Lp - 1, Lp)}
        with torch.no_grad():
            for i, (h, att, keep) in ra.items():
                o = vwe.get_vlm_model().text_model.layers[i].self_attn.o_proj
                y = o(vwe.saryu_vlm[str(i)](h, keep).to(o.weight.dtype))
                tgt = o(att.to(o.weight.dtype))
                for name, sl in types.items():
                    msk = keep[:, sl][..., None].to(y.dtype)
                    num = (((y[:, sl] - tgt[:, sl]) ** 2) * msk).sum()
                    den = ((tgt[:, sl] ** 2) * msk).sum().clamp_min(1e-12)
                    resid.setdefault(i, {}).setdefault(name, []).append(float(num / den))
    out['kv_rel_err'] = {i: sum(v) / len(v) for i, v in sorted(kv_err.items())}
    out['residual'] = {i: {k: sum(v) / len(v) for k, v in d.items()} for i, d in sorted(resid.items())}
    print('MEASURE kv rel err by layer', json.dumps({k: round(v, 4) for k, v in out['kv_rel_err'].items()}), flush=True)
    print('MEASURE residual by layer/type', json.dumps({k: {t: round(x, 3) for t, x in v.items()} for k, v in out['residual'].items()}), flush=True)

    # 4. swap damage: one converted layer at a time
    if os.environ.get('SWAP', '0') == '1':
        nb = int(os.environ.get('SWAP_BATCHES', 8))
        dmg = {}
        for i in mixers:
            e = [rel(with_ctrl(lambda b=b, f=f: velocity(b, *f), only=i, force_replace=True), t)
                 for b, f, t in zip(batches[:nb], fixed[:nb], teach[:nb])]
            dmg[i] = sum(e) / len(e)
            print(f'MEASURE swap layer {i:2d}: velocity rel err {dmg[i]:.5f}', flush=True)
        out['swap_damage'] = dmg
        keep_n = int(os.environ.get('KEEP_N', 8))
        keep_attn = sorted(sorted(dmg, key=dmg.get, reverse=True)[:keep_n])
        convert = [i for i in range(len(vwe.get_vlm_model().text_model.layers)) if i not in keep_attn]
        out['keep_attention'] = keep_attn
        out['suggest_layers'] = ','.join(map(str, convert))
        print(f'MEASURE keep attention in {keep_attn}', flush=True)
        print(f'SUGGEST SARYU_VLM_LAYERS={out["suggest_layers"]}', flush=True)
    json.dump(out, open(os.path.join(OUT, 'measure.json'), 'w'), indent=1)
    print('MEASURE saved measure.json', flush=True)


if __name__ == '__main__':
    main()

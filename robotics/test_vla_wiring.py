"""Wiring test for robotics/saryu_expert.py on the real SmolVLA (CPU, no LIBERO, no GPU quota).

SmolVLA reads the prefix (images, instruction, state) in two different code paths: the training pass runs
prefix and actions together, inference caches the prefix first and then denoises the actions against the
cache. A Saryu patch wired into one path but not the other trains one model and runs another. This test runs
the same random inputs both ways and requires the same velocity field, with random (untrained) mixers, so
any mismatch is wiring, not training. The instruction lengths differ, so the prefix has padding in the middle.

    python robotics/test_vla_wiring.py            # runs every variant in its own process
Variants: base (unpatched), expert (expert mixers only), replace (expert + backbone, mixers in the path),
distill (backbone mixers trained beside the teacher: outputs must equal base exactly).
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
VARIANTS = {
    'base': {'SARYU_EXPERT': '0', 'SARYU_VLM': '0'},
    'expert': {'SARYU_EXPERT': '1', 'SARYU_VLM': '0'},
    'replace': {'SARYU_EXPERT': '1', 'SARYU_VLM': '1', 'SARYU_VLM_MODE': 'replace'},
    'distill': {'SARYU_EXPERT': '0', 'SARYU_VLM': '1', 'SARYU_VLM_MODE': 'distill'},
    'memory': {'SARYU_EXPERT': '1', 'SARYU_VLM': '1', 'SARYU_VLM_MODE': 'replace', 'SARYU_MEM': '1'},
    'kvalign': {'SARYU_EXPERT': '1', 'SARYU_VLM': '1', 'SARYU_VLM_MODE': 'replace', 'SARYU_KV_W': '1',
                'SARYU_VLM_CREATE': 'all', 'SARYU_VLM_LAYERS': '0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30'},
}
OUT = os.environ.get('OUT', '/kaggle/working')


def run_variant(name):
    import torch
    from robotics import saryu_expert
    saryu_expert.patch()
    from lerobot.policies.smolvla import modeling_smolvla as MS
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    SmolVLAPolicy, make_att_2d_masks = MS.SmolVLAPolicy, MS.make_att_2d_masks
    from transformers import AutoTokenizer

    torch.manual_seed(0)
    pcfg = PreTrainedConfig.from_pretrained('HuggingFaceVLA/smolvla_libero')
    pcfg.device = 'cpu'
    policy = SmolVLAPolicy.from_pretrained('HuggingFaceVLA/smolvla_libero', config=pcfg).to('cpu').float()
    m, cfg = policy.model, policy.config
    vwe = m.vlm_with_expert
    for mod in list(getattr(vwe, 'saryu', {}).values()):        # untrained expert mixers start at zero:
        torch.nn.init.normal_(mod.out.weight, std=0.02)          # make them matter for the test
    n_params = sum(p.numel() for p in policy.parameters())

    calls = {'fix': 0}
    for mod in getattr(vwe, 'saryu_vlm', {}).values():
        mod.register_forward_hook(lambda *_: calls.__setitem__('fix', calls['fix'] + 1))

    g = torch.Generator().manual_seed(1)
    B = 2
    images = [torch.rand(B, 3, 512, 512, generator=g) * 2 - 1 for _ in range(2)]
    img_masks = [torch.ones(B, dtype=torch.bool) for _ in range(2)]
    tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
    t = tok(['pick up the ketchup and place it in the basket\n', 'open the drawer\n'],
            padding='longest', return_tensors='pt')
    lang, lmask = t['input_ids'], t['attention_mask'].bool()
    state = torch.rand(B, cfg.max_state_dim, generator=g)
    x_t = torch.rand(B, cfg.chunk_size, cfg.max_action_dim, generator=g)
    tt = torch.tensor([0.3, 0.7])
    mem = os.environ.get('SARYU_MEM') == '1'
    if mem:                                    # a random history with the episode start inside the window
        torch.nn.init.normal_(m.saryu_mem.out.weight, std=0.02)
        hist = torch.rand(B, saryu_expert.MEM_LEN, 8, generator=g)
        keep = torch.ones(B, saryu_expert.MEM_LEN, dtype=torch.bool); keep[1, :30] = False
        m._mem = (hist, keep)

    policy.eval()
    with torch.no_grad():
        # A: the training pass (prefix and actions together)
        pe, pp, pa = m.embed_prefix(images, img_masks, lang, lmask, state=state)
        se, sp, sa = m.embed_suffix(x_t, tt)
        att = make_att_2d_masks(torch.cat([pp, sp], 1), torch.cat([pa, sa], 1))
        pos = torch.cumsum(torch.cat([pp, sp], 1), dim=1) - 1
        (_, so), _ = vwe.forward(attention_mask=att, position_ids=pos, past_key_values=None,
                                 inputs_embeds=[pe, se], use_cache=False)
        v_a = m.action_out_proj(so[:, -cfg.chunk_size:].float())
        calls_train, calls['fix'] = calls['fix'], 0
        # B: inference (prefix prefill into the cache, then one denoising step)
        patt = make_att_2d_masks(pp, pa)
        ppos = torch.cumsum(pp, dim=1) - 1
        _, cache = vwe.forward(attention_mask=patt, position_ids=ppos, past_key_values=None,
                               inputs_embeds=[pe, None], use_cache=True)
        calls_prefill = calls['fix']
        v_b = m.denoise_step(prefix_pad_masks=pp, past_key_values=cache, x_t=x_t, timestep=tt)
    diff = (v_a - v_b).abs().max().item()

    # fast inference path: the converted layers skip the original attention in the prefill. It must give the
    # same velocity as the slow path, and it is timed against the original backbone and the slow path.
    fast_diff, timing = None, None
    if os.environ.get('SARYU_VLM') == '1' and os.environ.get('SARYU_VLM_MODE') == 'replace':
        def v_infer(**ctrl):
            saryu_expert.CTRL.update(ctrl)
            try:
                with torch.no_grad():
                    _, c = vwe.forward(attention_mask=make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, dim=1) - 1,
                                       past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
                    return m.denoise_step(prefix_pad_masks=pp, past_key_values=c, x_t=x_t, timestep=tt)
            finally:
                for k in ctrl:
                    saryu_expert.CTRL.pop(k, None)
        fast_diff = (v_infer() - v_infer(no_fast=True)).abs().max().item()

        def prefill_s(**ctrl):
            saryu_expert.CTRL.update(ctrl)
            try:
                with torch.no_grad():
                    vwe.forward(attention_mask=make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, dim=1) - 1,
                                past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
                    t0 = time.time()
                    for _ in range(3):
                        vwe.forward(attention_mask=make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, dim=1) - 1,
                                    past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
                    return round((time.time() - t0) / 3, 3)
            finally:
                for k in ctrl:
                    saryu_expert.CTRL.pop(k, None)
        timing = dict(original=prefill_s(bypass=True), converted_slow=prefill_s(no_fast=True), converted_fast=prefill_s())

    # one training step: the loss is finite and gradients reach exactly the parameters meant to learn
    policy.train()
    batch = {'observation.images.image': (images[0][:, :, :256, :256] + 1) / 2,
             'observation.images.image2': (images[1][:, :, :256, :256] + 1) / 2,
             'observation.state': state[:, :8], OBS_LANGUAGE_TOKENS: lang, OBS_LANGUAGE_ATTENTION_MASK: lmask,
             'action': torch.rand(B, cfg.chunk_size, 7, generator=g)}
    if mem:
        batch['observation.state'] = hist
        batch['observation.state_is_pad'] = ~keep
    loss, d = policy.forward(batch)
    loss.backward()
    groups = policy.get_optim_params()
    trainable = {id(p) for gr in (groups if isinstance(groups, list) else [{'params': list(groups)}])
                 for p in gr['params']}
    got = lambda key: sum(p.grad is not None and p.grad.abs().sum().item() > 0  # noqa: E731
                          for n, p in policy.named_parameters() if key in n)
    t0 = time.time()
    with torch.no_grad():
        policy.eval()
        for _ in range(3):
            vwe.forward(attention_mask=patt, position_ids=ppos, past_key_values=None,
                        inputs_embeds=[pe, None], use_cache=True)
    r = dict(mem_checks=memory_checks(policy, saryu_expert) if mem else None, variant=name, fast_diff=fast_diff, prefill_timing=timing, params_M=round(n_params / 1e6, 1), train_vs_infer_maxdiff=diff,
             mixer_calls_train=calls_train, mixer_calls_prefill=calls_prefill,
             loss=round(loss.item(), 4), distill=d.get('saryu_distill'), kv=d.get('saryu_kv'),
             grads_mem=got('.saryu_mem.'), grads_backbone_mixers=got('.saryu_vlm.'), grads_expert_mixers=got('.saryu.'),
             grads_other=sum(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in policy.named_parameters()
                             if '.saryu' not in n),
             optimizer_tensors=len(trainable), prefill_s=round((time.time() - t0) / 3, 3),
             v_a_sum=v_a.double().sum().item())
    print('WIRING', json.dumps(r), flush=True)
    json.dump(r, open(f'{OUT}/wiring_{name}.json', 'w'))


def memory_checks(policy, S):
    """Robot path == training path for the task memory, and the real dataset delivers the history."""
    import torch
    from lerobot.datasets import factory
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out = {}
    # 1. select_action on the robot: 23 steps through the real policy; the history the memory saw at the
    #    last model call must be the dataset-style history of those same states
    policy.eval()
    policy.config.n_action_steps = 10
    policy.reset()
    seen = []
    h = policy.model.saryu_mem.register_forward_pre_hook(lambda mod, a: seen.append((a[0].clone(), a[1].clone())))
    g = torch.Generator().manual_seed(2)
    states = [torch.rand(1, 8, generator=g) for _ in range(23)]
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(policy.config.vlm_model_name)('open the drawer\n', return_tensors='pt')
    for st in states:
        obs = {'observation.images.image': torch.rand(1, 3, 256, 256, generator=g),
               'observation.images.image2': torch.rand(1, 3, 256, 256, generator=g), 'observation.state': st,
               'observation.language.tokens': t['input_ids'], 'observation.language.attention_mask': t['attention_mask'].bool()}
        policy.select_action(obs)
    h.remove()
    # model calls at steps 0, 10, 20 -> the last one saw step 20
    idx = [20 + o for o in S.history_offsets()]
    want_h = torch.stack([states[max(i, 0)] for i in idx], 1)
    want_k = torch.tensor([[i >= 0 for i in idx]])
    out['model_calls'] = len(seen)
    out['robot_history_matches_dataset_rule'] = bool(torch.equal(seen[-1][0], want_h) and torch.equal(seen[-1][1], want_k))
    # 2. the real dataset: history shape and padding at an episode's start
    meta = LeRobotDatasetMetadata('lerobot/libero')
    dt = factory.resolve_delta_timestamps(policy.config, meta)
    ds = LeRobotDataset('lerobot/libero', episodes=[0], delta_timestamps=dt)
    for fi in (0, 50, len(ds) - 1):
        item = ds[fi]
        st, pad = item['observation.state'], item['observation.state_is_pad']
        n_real = int((~pad).sum())
        out[f'frame{fi}'] = dict(shape=list(st.shape), real=n_real,
                                 expected_real=sum(fi + o >= 0 for o in S.history_offsets()),
                                 actions=list(item['action'].shape))
    out['dataset_ok'] = all(v['real'] == v['expected_real'] and v['shape'] == [S.MEM_LEN, 8]
                            for k, v in out.items() if k.startswith('frame'))
    return out


def main():
    if len(sys.argv) > 1:
        return run_variant(sys.argv[1])
    subprocess.run('pip install -q "lerobot[smolvla,libero]"', shell=True, check=True)
    res = {}
    for name, env in VARIANTS.items():
        subprocess.run([sys.executable, __file__, name], env={**os.environ, **env}, check=False)
        try:
            res[name] = json.load(open(f'{OUT}/wiring_{name}.json'))
        except Exception as e:
            res[name] = {'error': repr(e)}
    base = res.get('base', {})
    checks = {
        'base: train == infer': base.get('train_vs_infer_maxdiff', 1) < 1e-3,
        'expert: train == infer': res['expert'].get('train_vs_infer_maxdiff', 1) < 1e-3,
        'replace: train == infer': res['replace'].get('train_vs_infer_maxdiff', 1) < 1e-3,
        'replace: 24 mixers in training pass': res['replace'].get('mixer_calls_train') == 24,
        'replace: 24 mixers in prefill': res['replace'].get('mixer_calls_prefill') == 24,
        'replace: backbone mixers get gradients': res['replace'].get('grads_backbone_mixers', 0) > 0,
        'distill: outputs == base': abs(res['distill'].get('v_a_sum', 0) - base.get('v_a_sum', 1)) < 1e-6,
        'distill: loss recorded': res['distill'].get('distill') is not None,
        'memory: train == infer': res['memory'].get('train_vs_infer_maxdiff', 1) < 1e-3,
        'memory: robot history == dataset history': (res['memory'].get('mem_checks') or {}).get('robot_history_matches_dataset_rule') is True,
        'memory: dataset delivers the history': (res['memory'].get('mem_checks') or {}).get('dataset_ok') is True,
        'memory: memory learns': res['memory'].get('grads_mem', 0) > 0,
        'replace: fast prefill == slow prefill': (res['replace'].get('fast_diff') is not None and res['replace']['fast_diff'] < 1e-4),
        'kvalign: fast prefill == slow prefill (24 of 32 active)': (res['kvalign'].get('fast_diff') is not None and res['kvalign']['fast_diff'] < 1e-4),
        'kvalign: train == infer': res['kvalign'].get('train_vs_infer_maxdiff', 1) < 1e-3,
        'kvalign: 32 mixers exist, 24 used': res['kvalign'].get('mixer_calls_train') == 24,
        'kvalign: K/V alignment loss recorded': res['kvalign'].get('kv') is not None,
        'distill: only backbone mixers learn': (res['distill'].get('grads_other', 1) == 0
                                                and res['distill'].get('grads_backbone_mixers', 0) > 0),
    }
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ') + k, flush=True)
    print('SUMMARY', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()

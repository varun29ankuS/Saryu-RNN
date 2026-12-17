"""Does what the policy sees in the LIBERO simulator match what it was trained on?

Three checks, on a GPU kernel (MuJoCo renders with EGL):
  1. IMAGES  the first simulator frame of a libero_object task, after LeRobot's own eval processing
             (preprocess_observation + LiberoProcessorStep, which rotates 180 degrees), against the first
             frame of a lerobot/libero episode of the same task. Correlation under four orientations, and
             per-channel means, for both cameras, plus both camera assignments.
  2. STATE   the 8-d state at reset in the simulator against the dataset's first state.
  3. RATE    replay the dataset episode's first actions in the simulator: if one dataset frame is one
             control step, the arm moves as far per step in both; if the dataset skips steps (it is
             labelled 10 fps, the simulator runs at 20 Hz), it moves about twice as far per frame.
Writes /kaggle/working/frames.png and prints CHECK lines.

    python robotics/check_libero_frames.py
"""
import json
import os
import subprocess
import sys

OUT = os.environ.get('OUT', '/kaggle/working')


def inner():
    import numpy as np
    import torch
    from PIL import Image
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env
    from lerobot.envs.utils import preprocess_observation

    cfg = LiberoEnv(task='libero_object', task_ids=[0])
    env = make_env(cfg, n_envs=1)['libero_object'][0]
    pre, _ = cfg.get_env_processors()

    def observe(raw):
        o = preprocess_observation(raw)
        o['task'] = list(env.call('task_description'))
        return o, pre(dict(o))

    raw, _ = env.reset(seed=[1000])
    o_raw, o = observe(raw)
    task = o['task'][0]
    print('CHECK task', task, flush=True)

    meta = LeRobotDatasetMetadata('lerobot/libero')
    print('CHECK dataset fps', meta.fps, flush=True)
    def norm(t):
        return ' '.join(''.join(c for c in str(t).lower() if c.isalnum() or c == ' ').split())

    # the dataset's own task table (index = task string) and its per-frame task_index, read from the parquet
    import glob
    import pandas as pd
    full = LeRobotDataset('lerobot/libero')
    tasks = meta.tasks
    match = [t for t in tasks.index if norm(t) == norm(task)]
    print('CHECK task found in dataset task table:', match[:1], flush=True)
    ti = int(tasks.loc[match[0]].task_index)
    files = glob.glob(str(full.root / 'data' / '*' / '*.parquet'))
    df = pd.concat([pd.read_parquet(f, columns=['episode_index', 'task_index']) for f in files])
    ep = int(df[df.task_index == ti].episode_index.min())
    print('CHECK dataset episode for this task', ep, flush=True)
    ds = LeRobotDataset('lerobot/libero', episodes=[ep])
    d0 = ds[0]

    def gray(t):
        a = t.float()
        a = a[0] if a.ndim == 4 else a
        g = a.mean(0, keepdim=True)[None]
        return torch.nn.functional.interpolate(g, size=(64, 64), mode='area')[0, 0]

    def corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))

    res = {}
    for dk in ('observation.images.image', 'observation.images.image2'):
        for sk in ('observation.images.image', 'observation.images.image2'):
            if sk not in o:
                continue
            gd, gs = gray(d0[dk]), gray(o[sk])
            res[f'{dk[-6:]}<-{sk[-6:]}'] = {
                'as_is': round(corr(gd, gs), 3), 'rot180': round(corr(gd, gs.flip(0).flip(1)), 3),
                'flipud': round(corr(gd, gs.flip(0)), 3), 'fliplr': round(corr(gd, gs.flip(1)), 3)}
    print('CHECK image correlation (dataset <- simulator after LeRobot processing)', json.dumps(res), flush=True)
    cfg256 = LiberoEnv(task='libero_object', task_ids=[0], observation_height=256, observation_width=256)
    env256 = make_env(cfg256, n_envs=1)['libero_object'][0]
    raw256, _ = env256.reset(seed=[1000])
    o256 = pre(dict(preprocess_observation(raw256)))
    for k in ('observation.images.image', 'observation.images.image2'):
        gd, gs = gray(d0[k]), gray(o256[k])
        print('CHECK 256 render', k, 'corr as_is', round(corr(gd, gs), 3), 'rot180', round(corr(gd, gs.flip(0).flip(1)), 3),
              'means', [round(float(x), 3) for x in o256[k].float()[0].mean((1, 2))], flush=True)
    for k in ('observation.images.image', 'observation.images.image2'):
        print('CHECK channel means', k, 'dataset', [round(float(x), 3) for x in d0[k].float().mean((1, 2))],
              'sim', [round(float(x), 3) for x in o[k].float()[0].mean((1, 2))],
              'dtype/range', str(o[k].dtype), round(float(o[k].min()), 3), round(float(o[k].max()), 3), flush=True)

    tiles = []
    for t in (d0['observation.images.image'], o['observation.images.image'], o_raw['observation.images.image'],
              d0['observation.images.image2'], o['observation.images.image2']):
        a = t.float()
        a = a[0] if a.ndim == 4 else a
        a = torch.nn.functional.interpolate(a[None], size=(256, 256), mode='area')[0]
        tiles.append((a.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype('uint8'))
    Image.fromarray(np.concatenate(tiles, axis=1)).save(f'{OUT}/frames.png')
    print('CHECK saved frames.png: dataset img | sim img (processed) | sim img (raw) | dataset wrist | sim wrist', flush=True)

    print('CHECK state at reset: sim', [round(float(x), 3) for x in o['observation.state'][0]],
          'dataset', [round(float(x), 3) for x in d0['observation.state']], flush=True)

    T = min(40, len(ds) - 1)
    d_states = np.stack([ds[i]['observation.state'].numpy() for i in range(T + 1)])
    acts = np.stack([ds[i]['action'].numpy() for i in range(T)])
    s_states = [o['observation.state'][0].numpy()]
    for i in range(T):
        raw, *_ = env.step(acts[i][None])
        _, oi = observe(raw)
        s_states.append(oi['observation.state'][0].numpy())
    s_states = np.stack(s_states)
    dd = np.linalg.norm(np.diff(d_states[:, :3], axis=0), axis=1)
    sd = np.linalg.norm(np.diff(s_states[:, :3], axis=0), axis=1)
    print('CHECK replay: mean |d eef pos| per frame  dataset', round(float(dd.mean()), 5),
          'sim per step', round(float(sd.mean()), 5), 'ratio dataset/sim', round(float(dd.mean() / (sd.mean() + 1e-12)), 3), flush=True)
    cos = [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
           for a, b in zip(np.diff(d_states[:, :3], axis=0), np.diff(s_states[:, :3], axis=0))]
    print('CHECK replay: direction agreement (mean cosine of per-step motion)', round(float(np.mean(cos)), 3), flush=True)
    print('CHECK episode length (frames)', len(ds), ' sim max steps', env.call('_max_episode_steps')[0], flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'inner':
        return inner()
    subprocess.run('pip install -q "lerobot[smolvla,libero]"', shell=True, check=True)
    os.environ['MUJOCO_GL'] = 'egl'
    # LIBERO asks once where its files live; answer N (keep the defaults)
    r = subprocess.run(f'yes N | {sys.executable} {os.path.abspath(__file__)} inner', shell=True)
    print('DONE', r.returncode, flush=True)


if __name__ == '__main__':
    main()

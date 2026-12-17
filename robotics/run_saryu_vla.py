"""Kaggle entry: train SmolVLA-with-Saryu on LIBERO from the teacher's weights, then evaluate it.

Starts from HuggingFaceVLA/smolvla_libero (the teacher we reproduce in eval_smolvla_libero.py), swaps the
action expert's self-attention for Saryu mixers (robotics/saryu_expert.py), fine-tunes on lerobot/libero
with SmolVLA's own flow-matching loss, and scores the result with the same LIBERO protocol and seed.

Environment: START (HuggingFaceVLA/smolvla_libero, or 'input' for a checkpoint dataset), TRAIN (1),
PHASES ('' ; e.g. distill:3000,replace:3000 -- backbone conversion phases, each starting from the last),
STEPS (20000), BS (32), SUITES (libero_object), N_EP (10), BATCH (5), SEED (1000),
SAVE_FREQ (= STEPS), EVAL (1), OUT (/kaggle/working), EVAL_ARGS (''), LR / WARMUP / DECAY (checkpoint's schedule),
TRAIN_ARGS (extra lerobot-train flags, e.g. --dataset.image_transforms.enable=true),
MEASURE (0; 1 runs vla_measure.py on the final checkpoint, SWAP=1 adds per-layer swap damage)
"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = int(os.environ.get('STEPS', 20000))
BS = int(os.environ.get('BS', 32))
SUITES = os.environ.get('SUITES', 'libero_object')
N_EP, BATCH, SEED = int(os.environ.get('N_EP', 10)), int(os.environ.get('BATCH', 5)), int(os.environ.get('SEED', 1000))
SAVE_FREQ = int(os.environ.get('SAVE_FREQ', STEPS))
# extra lerobot-eval flags, e.g. "--policy.n_action_steps=10 '--env.task_ids=[0]'" (LeRobot issue #4614)
EVAL_ARGS = os.environ.get('EVAL_ARGS', '')
OUT = os.environ.get('OUT', '/kaggle/working')
T0 = time.time()


def sh(cmd):
    print(f'[{(time.time() - T0) / 60:6.1f} min] $ {cmd}', flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        print(f'FAILED ({r.returncode}): {cmd}', flush=True)
        sys.exit(r.returncode)


def schedule(steps):
    """A checkpoint carries its own schedule (warmup 1,000, decay over 30,000): restarted on a short phase it
    spends much of the phase warming up and never decays. LR / WARMUP / DECAY override it per phase
    (DECAY defaults to the phase length when WARMUP or LR is given)."""
    lr, warm = os.environ.get('LR'), os.environ.get('WARMUP')
    if not (lr or warm):
        return ''
    out = f' --policy.scheduler_decay_steps={os.environ.get("DECAY", steps)}'
    if warm:
        out += f' --policy.scheduler_warmup_steps={warm}'
    if lr:
        out += f' --policy.optimizer_lr={lr}'
    return out


def main():
    sh('pip install -q "lerobot[smolvla,libero]"')
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('SARYU_EXPERT', '1')
    run = f'{sys.executable} {HERE}/lerobot_saryu.py'
    train_dir = f'{OUT}/train'
    start = os.environ.get('START', 'HuggingFaceVLA/smolvla_libero')
    if start == 'input':             # a saved Saryu checkpoint attached as a Kaggle dataset
        start = os.path.dirname(sorted(glob.glob('/kaggle/input/**/model.safetensors', recursive=True))[-1])  # latest stage
    phases = os.environ.get('PHASES', '')    # e.g. "distill:3000,replace:3000" (SARYU_VLM_MODE:steps)
    if os.environ.get('TRAIN', '1') == '1' and phases:
        ck = []
        for i, ph in enumerate(phases.split(',')):
            mode, steps = ph.split(':')
            os.environ['SARYU_VLM_MODE'] = mode
            out = f'{train_dir}_{i}_{mode}'
            sh(f'{run} train --policy.path={start} --dataset.repo_id=lerobot/libero '
               f'--output_dir={out} --steps={steps} --batch_size={BS} --save_freq={steps} --log_freq=100 '
               f'--policy.push_to_hub=false --wandb.enable=false --seed={SEED}' + schedule(int(steps)) + ' ' + os.environ.get('TRAIN_ARGS', ''))
            ck = sorted(glob.glob(f'{out}/checkpoints/*/pretrained_model'))
            start = ck[-1]
    elif os.environ.get('TRAIN', '1') == '1':
        sh(f'{run} train --policy.path={start} --dataset.repo_id=lerobot/libero '
           f'--output_dir={train_dir} --steps={STEPS} --batch_size={BS} --save_freq={SAVE_FREQ} --log_freq=100 '
           f'--policy.push_to_hub=false --wandb.enable=false --seed={SEED}' + schedule(STEPS) + ' ' + os.environ.get('TRAIN_ARGS', ''))
        ck = sorted(glob.glob(f'{train_dir}/checkpoints/*/pretrained_model'))
    else:                            # evaluate the starting checkpoint as it is
        ck = [start]
    print('checkpoints:', ck, flush=True)
    if os.environ.get('MEASURE', '0') == '1' and ck:
        # the fidelity gate on held-out frames (robotics/vla_measure.py), before any simulator hours
        os.environ['START'] = ck[-1]
        os.environ.setdefault('SARYU_VLM_MODE', 'replace')
        sh(f'{sys.executable} {HERE}/vla_measure.py')
    if os.environ.get('EVAL', '1') == '1' and ck:
        sh(f'yes N | {run} eval --policy.path={ck[-1]} --env.type=libero --env.task={SUITES} '
           f'--eval.batch_size={BATCH} --eval.n_episodes={N_EP} --env.max_parallel_tasks=1 '
           f'--seed={SEED} --output_dir={OUT}/eval' + ' ' + EVAL_ARGS)
        for f in glob.glob(f'{OUT}/eval/**/*.json', recursive=True):
            try:
                print('RESULT', f, json.dumps(json.load(open(f)).get('overall', {}))[:1500], flush=True)
            except Exception:
                pass
    print(f'DONE in {(time.time() - T0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()

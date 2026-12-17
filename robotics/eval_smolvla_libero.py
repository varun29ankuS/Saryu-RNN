"""Reproduce the teacher: SmolVLA (HuggingFaceVLA/smolvla_libero, Apache-2.0) on the LIBERO benchmark.

This is step 1 of distilling SmolVLA onto Saryu: the number the student has to match, measured on our
own setup with LeRobot's standard protocol (4 suites x 10 tasks x N episodes, hard resets, fixed seed).
The SmolVLA paper reports 87.3% average on LIBERO (arXiv 2506.01844).

    python robotics/eval_smolvla_libero.py
Environment: POLICY (HuggingFaceVLA/smolvla_libero), SUITES (libero_spatial,libero_object,libero_goal,libero_10),
N_EP (10 per task), SEED (1000), BATCH (1), OUT (/kaggle/working/eval), EVAL_ARGS ('')
"""
import glob
import json
import os
import subprocess
import sys
import time

POLICY = os.environ.get('POLICY', 'HuggingFaceVLA/smolvla_libero')
SUITES = os.environ.get('SUITES', 'libero_spatial,libero_object,libero_goal,libero_10')
N_EP = int(os.environ.get('N_EP', 10))
SEED = int(os.environ.get('SEED', 1000))
BATCH = int(os.environ.get('BATCH', 1))   # = N_EP runs a task's episodes together, LeRobot's setting for comparing policies
# extra lerobot-eval flags, e.g. "--policy.n_action_steps=10 '--env.task_ids=[0]'" (LeRobot issue #4614)
EVAL_ARGS = os.environ.get('EVAL_ARGS', '')
OUT = os.environ.get('OUT', '/kaggle/working/eval')
T0 = time.time()


def sh(cmd):
    print(f'[{(time.time() - T0) / 60:6.1f} min] $ {cmd}', flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        print(f'FAILED ({r.returncode}): {cmd}', flush=True)
        sys.exit(r.returncode)


def main():
    sh('pip install -q "lerobot[smolvla,libero]"')
    sh('pip show lerobot 2>/dev/null | head -3 || true')
    os.environ['MUJOCO_GL'] = 'egl'
    # LIBERO asks once, interactively, where its dataset folder is; answer N (keep the defaults)
    sh(f'yes N | lerobot-eval --policy.path={POLICY} --env.type=libero --env.task={SUITES} '
       f'--eval.batch_size={BATCH} --eval.n_episodes={N_EP} --env.max_parallel_tasks=1 '
       f'--seed={SEED} --output_dir={OUT}' + ' ' + EVAL_ARGS)
    for f in glob.glob(os.path.join(OUT, '**', '*.json'), recursive=True):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        agg = d.get('overall') or d.get('aggregated') or {}
        print('RESULT', f, json.dumps(agg)[:2000], flush=True)
        for k, v in d.items():
            if isinstance(v, dict) and 'pc_success' in json.dumps(v):
                print('SUITE', k, json.dumps(v)[:600], flush=True)
    print(f'DONE in {(time.time() - T0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()

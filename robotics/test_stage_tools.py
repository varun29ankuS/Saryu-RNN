"""CPU check of the backbone-conversion tooling before any GPU hours: the wiring test (all variants, including
K/V alignment with 32 mixers created and 24 used), then vla_measure.py end to end on a few frames with
random mixers (velocity, K/V, residual by token type, swap damage, layer suggestion)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(HERE, 'test_vla_wiring.py')], check=False)
env = {**os.environ, 'SARYU_EXPERT': '1', 'SARYU_VLM': '1', 'SARYU_VLM_CREATE': 'all', 'SARYU_VLM_LAYERS': 'all',
       'START': 'HuggingFaceVLA/smolvla_libero', 'FRAMES': '16', 'BATCH': '8', 'SWAP': '1', 'SWAP_BATCHES': '1'}
r = subprocess.run([sys.executable, os.path.join(HERE, 'vla_measure.py')], env=env)
print('MEASURE TEST exit', r.returncode, flush=True)

"""Run LeRobot's own train or eval command with Saryu inside SmolVLA's action expert.

    python robotics/lerobot_saryu.py train --policy.path=HuggingFaceVLA/smolvla_libero --dataset.repo_id=lerobot/libero ...
    python robotics/lerobot_saryu.py eval  --policy.path=<checkpoint> --env.type=libero ...
The patch (robotics/saryu_expert.py) is applied before LeRobot builds the policy; everything else,
including data loading, normalisation and the LIBERO protocol, is LeRobot's unchanged.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robotics import saryu_expert  # noqa: E402

if __name__ == '__main__':
    mode = sys.argv.pop(1)
    saryu_expert.patch()
    if mode == 'train':
        from lerobot.scripts.lerobot_train import main
    elif mode == 'eval':
        from lerobot.scripts.lerobot_eval import main
    else:
        raise SystemExit(f'unknown mode {mode}')
    main()

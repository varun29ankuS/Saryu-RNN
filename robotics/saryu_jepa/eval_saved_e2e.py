"""Zero-retraining live 3D MuJoCo re-evaluator for saved Stage-5/6 Saryu-E2E-Flow checkpoints.

Mounts a completed Kaggle kernel's output checkpoint (`saryu_e2e_flow_*.pt`) and evaluates
100 live 3D MuJoCo rollouts with configurable `REPLAN`, `USE_TE`, and `FLOW_STEPS`,
recording both live success rate and exact per-plan latency / effective control Hz.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> None:
    from robotics.saryu_jepa.train_e2e_flow_libero import (
        SigLIPMaskedEncoder,
        ensure_deps,
        eval_e2e_mujoco,
        setup_hf_token,
    )

    ensure_deps()
    setup_hf_token()
    from robotics.saryu_jepa.e2e_flow_policy import SaryuE2EFlowJEPA
    from robotics.saryu_jepa.flow_policy import DINOv3PatchExtractor

    replan = int(os.environ.get("REPLAN", "6"))
    use_te = os.environ.get("USE_TE", "0") == "1"
    flow_steps = int(os.environ.get("FLOW_STEPS", "10"))
    hist_stride = int(os.environ.get("HIST_STRIDE", "4"))
    flow_layers = int(os.environ.get("FLOW_LAYERS", "6"))
    n_ep = int(os.environ.get("N_EP", "10"))
    seed = int(os.environ.get("SEED", "1000"))
    out_dir = Path(os.environ.get("OUT", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cands = sorted(glob.glob("/kaggle/input/**/saryu_e2e_flow_*.pt", recursive=True))
    if not cands:
        raise FileNotFoundError("No mounted saryu_e2e_flow_*.pt checkpoint found under /kaggle/input/")
    ckpt_path = cands[0]
    print(f"Loading checkpoint: {ckpt_path}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mem_type = ckpt["mem_type"]
    suite = ckpt["suite"]
    vision_backbone = ckpt.get("vision_backbone", os.environ.get("VISION_BACKBONE", "resnet18"))
    img_size = int(ckpt.get("img_size", os.environ.get("IMG_SIZE", "128")))
    flow_layers = int(ckpt.get("n_flow_layers", flow_layers))

    model = SaryuE2EFlowJEPA(
        hist_vis_dim=768, proprio_dim=8, text_dim=768, action_dim=7, chunk_steps=10,
        d_model=256, n_flow_layers=flow_layers, n_heads=8, mem_type=mem_type,
        mem_layers=2, mem_heads=8, mem_chunk=8, pretrained_vision=False,
        vision_backbone=vision_backbone, img_size=img_size,
        w_lex=ckpt["w_lex"], u_act=ckpt["u_act"],
    ).to(device)
    model.load_state_dict(ckpt["ema_state"], strict=True)
    model.eval()

    extractor = DINOv3PatchExtractor(pretrained=True, img_size=128).to(device).eval()
    siglip = SigLIPMaskedEncoder(device=str(device))

    t0 = time.time()
    ev = eval_e2e_mujoco(
        model, extractor, siglip, suite,
        ckpt["st_mean"], ckpt["st_std"], ckpt["ac_mean"], ckpt["ac_std"],
        n_episodes=n_ep, device=device, hist_stride=hist_stride,
        replan_every=replan, flow_steps=flow_steps, max_steps=520,
        use_te=use_te, seed=seed, img_size=img_size,
    )
    eff_hz = round(replan / max(1e-6, ev["mean_latency_ms"] / 1000.0), 1)
    ev["effective_hz"] = eff_hz
    ev["replan_every"] = replan
    ev["use_te"] = use_te
    ev["flow_steps"] = flow_steps

    res = {
        "ckpt": ckpt_path,
        "mem_type": mem_type,
        "suite": suite,
        "eval": ev,
        "eval_sec": round(time.time() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print("FINAL RE-EVAL RESULT:", json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()

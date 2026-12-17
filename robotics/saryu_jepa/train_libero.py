"""Stage 2-3 Kaggle T4 Entry: Saryu-JEPA vs Memoryless Tangent-JEPA on LIBERO.

Trains our standalone ~13M Saryu-JEPA (ResNet-18 + SpatialSoftmax + RMSNorm projector +
SIGReg + TangentBundleMorphism + 4-slot IntentActionActor + optional SaryuEpisodeMemory)
directly on `lerobot/libero` and evaluates live closed-loop 3D MuJoCo rollouts via LeRobot's
matched `LiberoEnv`.

Environment variables:
  SUITE        libero_10 | libero_spatial | libero_object | libero_goal | all (default: libero_10)
  USE_MEMORY   1 (Arm B: Saryu-JEPA) or 0 (Arm A: Memoryless control) (default: 1)
  DEMOS        train demos per task (default: 20)
  STEPS        training steps (default: 600 for smoke; 2500 for full)
  BS           batch size (default: 16; each sample is WIN=16 chunks = 80 frames)
  WIN          episode window length in chunks (default: 16)
  LR           base learning rate (default: 6e-4)
  N_EP         eval episodes per task in live MuJoCo (default: 5 for smoke; 10 for full)
  SEED         random seed (default: 0)
  OUT          output directory (default: /kaggle/working)
"""

from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def ensure_deps() -> None:
    import importlib.util

    # Check via find_spec (never import transformers before pip may upgrade it!)
    missing = [m for m in ("lerobot", "timm", "transformers") if importlib.util.find_spec(m) is None]
    pkgs = []
    if "lerobot" in missing:
        pkgs.append("lerobot[libero]")
    if "timm" in missing or os.environ.get("BACKBONE", "resnet18").startswith("dinov3"):
        pkgs.append("timm>=1.0.20")
    if pkgs:
        print(f"Installing/upgrading deps ({pkgs})...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def setup_hf_token() -> None:
    """Populate HF_TOKEN from env, local ~/.huggingface/token, or mounted private dataset."""
    if os.environ.get("HF_TOKEN"):
        return
    for cand in [Path.home() / ".huggingface" / "token"] + [
        Path(p) for p in sorted(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True))
    ]:
        if cand.exists():
            tok = cand.read_text(encoding="utf-8").strip()
            if tok:
                os.environ["HF_TOKEN"] = tok
                return


SEEN_SLOW_PREFIXES = ["slowly ", "slow down and "]
SEEN_FAST_PREFIXES = ["quickly ", "fast, "]


class SigLIPWrapper:
    """Frozen SigLIP text encoder + generic English ridge-regression lexical subspace."""

    def __init__(self, model_id: str = "google/siglip-base-patch16-224", device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        missing = sorted({t for t in texts if t not in self._cache})
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            inp = self.processor(
                text=chunk, padding="max_length", truncation=True, return_tensors="pt"
            ).to(self.device)
            out = self.model.get_text_features(**inp)
            t = out.pooler_output if hasattr(out, "pooler_output") else out
            feats = F.normalize(t.float(), dim=-1).cpu()
            for t, f in zip(chunk, feats):
                self._cache[t] = f
        return torch.stack([self._cache[t] for t in texts], dim=0)

    def build_lexical_subspace(self) -> tuple[torch.Tensor, torch.Tensor]:
        templates = [
            "box", "cup", "door", "machine", "book", "tool",
            "container", "device", "middle compartment", "top compartment",
        ]
        verb_specs = [
            ("open", ["open the {o}", "pull open the {o}"], ["close the {o}", "shut the {o}"]),
            ("power", ["switch on the {o}", "turn on the {o}"], ["switch off the {o}", "turn off the {o}"]),
            ("vert", ["pick up the {o}", "lift up the {o}"], ["put down the {o}", "set down the {o}"]),
            ("depth", ["push the {o} forward", "push the {o} to the front"], ["pull the {o} backward", "pull the {o} back"]),
            ("contain", ["put the {o} in the holder", "insert the {o} inside"], ["take the {o} out of the holder", "remove the {o} outside"]),
            ("lat", ["move the {o} to the left", "slide the {o} leftward"], ["move the {o} to the right", "slide the {o} rightward"]),
            ("tempo", ["quickly manipulate the {o}", "fast, open the {o}"], ["slowly manipulate the {o}", "slow down, open the {o}"]),
        ]
        xs, ys = [], []
        k = len(verb_specs)
        for idx, (_, pos_t, neg_t) in enumerate(verb_specs):
            for o in templates:
                for pt, nt in zip(pos_t, neg_t):
                    ep, en = self.encode([pt.format(o=o), nt.format(o=o)])
                    yp = torch.zeros(k); yp[idx] = 1.0
                    yn = torch.zeros(k); yn[idx] = -1.0
                    y0 = torch.zeros(k)
                    xs.extend([ep, en, 0.5 * (ep + en), 0.5 * (ep + en)])
                    ys.extend([yp, yn, y0, y0])
        static_scenes = [
            "a wooden cabinet", "the middle drawer of the cabinet", "a stove", "a black bowl",
            "a plate on the table", "cream cheese and bowl", "a basket", "a robot gripper",
            "a wine bottle and rack", "a cookie box and ramekin", "a microwave and mug",
        ]
        for es in self.encode(static_scenes):
            xs.extend([es, es])
            ys.extend([torch.zeros(k), torch.zeros(k)])
        X = torch.stack(xs, dim=0).float()
        Y = torch.stack(ys, dim=0).float()
        w_lex = torch.linalg.solve(X.T @ X + 0.03 * torch.eye(X.shape[1]), X.T @ Y)
        u_act, _, _ = torch.linalg.svd(w_lex, full_matrices=False)
        return w_lex, u_act


@dataclass
class Episode:
    task_str: str
    av: np.ndarray       # [L, 3, 128, 128] uint8
    wr: np.ndarray       # [L, 3, 128, 128] uint8
    state: np.ndarray    # [L, 8] float32 (normalized)
    actions: np.ndarray  # [L, 7] float32


def _norm_txt(t: str) -> str:
    return " ".join("".join(c for c in str(t).lower() if c.isalnum() or c == " ").split())


def load_libero_suite_from_lerobot(
    suite: str,
    demos_per_task: int,
    val_demos_per_task: int = 3,
) -> tuple[list[Episode], list[Episode], np.ndarray, np.ndarray, list[str]]:
    """Load episodes for `suite` from `lerobot/libero` into RAM at 128x128 uint8."""
    import pandas as pd
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from libero.libero import benchmark

    bdict = benchmark.get_benchmark_dict()
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"] if suite == "all" else [suite]
    wanted_tasks: list[str] = []
    for s in suites:
        ts = bdict[s]()
        for i in range(ts.n_tasks):
            wanted_tasks.append(ts.get_task(i).language)
    wanted_norm = {_norm_txt(t): t for t in wanted_tasks}

    meta = LeRobotDatasetMetadata("lerobot/libero")
    full = LeRobotDataset("lerobot/libero")
    tasks_df = meta.tasks
    ti_to_str: dict[int, str] = {}
    for t_str, row in tasks_df.iterrows():
        nt = _norm_txt(t_str)
        if nt in wanted_norm:
            ti_to_str[int(row.task_index)] = str(t_str).strip()

    files = sorted(glob.glob(str(full.root / "data" / "*" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in files])
    ep_task = df.groupby("episode_index")["task_index"].first()

    selected_eps: list[int] = []
    ep_is_val: dict[int, bool] = {}
    for ti in sorted(ti_to_str.keys()):
        eps = sorted(ep_task[ep_task == ti].index.tolist())
        take = eps[: demos_per_task + val_demos_per_task]
        for j, ep_id in enumerate(take):
            selected_eps.append(int(ep_id))
            ep_is_val[int(ep_id)] = j >= demos_per_task

    print(f"Loading {len(selected_eps)} episodes across {len(ti_to_str)} tasks ({suite})...", flush=True)
    ds = LeRobotDataset("lerobot/libero", episodes=selected_eps)

    # Group frames by episode_index
    by_ep: dict[int, dict[str, list]] = {}
    for idx in range(len(ds)):
        item = ds[idx]
        ep_id = int(item["episode_index"])
        if ep_id not in by_ep:
            ti = int(item["task_index"])
            by_ep[ep_id] = {"task": ti_to_str[ti], "av": [], "wr": [], "st": [], "ac": []}
        for k_src, k_dst in (("observation.images.image", "av"), ("observation.images.image2", "wr")):
            img = item[k_src].float()
            if img.shape[-2:] != (128, 128):
                img = F.interpolate(img.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=False)[0]
            u8 = (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
            by_ep[ep_id][k_dst].append(u8)
        by_ep[ep_id]["st"].append(item["observation.state"].float().numpy())
        by_ep[ep_id]["ac"].append(item["action"].float().numpy())

    train_eps, val_eps, all_states = [], [], []
    for ep_id, d in by_ep.items():
        st = np.stack(d["st"], axis=0).astype(np.float32)
        ep = Episode(
            task_str=d["task"],
            av=np.stack(d["av"], axis=0),
            wr=np.stack(d["wr"], axis=0),
            state=st,
            actions=np.stack(d["ac"], axis=0).astype(np.float32),
        )
        if ep_is_val[ep_id]:
            val_eps.append(ep)
        else:
            train_eps.append(ep)
            all_states.append(st)

    cat_st = np.concatenate(all_states, axis=0)
    st_mean = cat_st.mean(axis=0).astype(np.float32)
    st_std = np.clip(cat_st.std(axis=0), 1e-4, None).astype(np.float32)
    for ep in train_eps + val_eps:
        ep.state = ((ep.state - st_mean) / st_std).astype(np.float32)

    return train_eps, val_eps, st_mean, st_std, sorted(set(ti_to_str.values()))


def resample_chunk(actions: np.ndarray, start: int, stride: int, chunk_steps: int = 5) -> np.ndarray:
    L = len(actions)
    if stride == chunk_steps:
        idxs = np.clip(np.arange(start, start + chunk_steps), 0, L - 1)
        return actions[idxs].astype(np.float32)
    t_src = np.linspace(start, min(start + stride, L - 1), num=chunk_steps + 1)
    out = np.zeros((chunk_steps, actions.shape[1]), dtype=np.float32)
    scale = float(stride) / float(chunk_steps)
    for k in range(chunk_steps):
        idx = int(np.clip(round(0.5 * (t_src[k] + t_src[k + 1])), 0, L - 1))
        out[k, :6] = np.clip(actions[idx, :6] * scale, -1.0, 1.0)
        out[k, 6] = actions[idx, 6]
    return out


def sample_window_batch(
    episodes: list[Episode],
    text_map: dict[str, torch.Tensor],
    batch_size: int,
    win_frames: int,
    chunk_steps: int,
    rng: np.random.RandomState,
    tempo_aug: bool = True,
) -> dict[str, torch.Tensor]:
    av_b, wr_b, st_b, act_b, prev_b, rev_b, keep_b, txt_b = [], [], [], [], [], [], [], []
    for _ in range(batch_size):
        ep = episodes[rng.randint(0, len(episodes))]
        u = rng.rand()
        if (not tempo_aug) or u < 0.70:
            stride, tkey = 5, ep.task_str
        elif u < 0.85:
            stride = 2
            tkey = SEEN_SLOW_PREFIXES[rng.randint(0, len(SEEN_SLOW_PREFIXES))] + ep.task_str
        else:
            stride = 8
            tkey = SEEN_FAST_PREFIXES[rng.randint(0, len(SEEN_FAST_PREFIXES))] + ep.task_str

        L = len(ep.actions)
        # Half the time start at t=0 so Saryu sees the full episode prefix from reset!
        max_start = max(1, L - (win_frames - 1) * stride - 1)
        t0 = 0 if rng.rand() < 0.5 else int(rng.randint(0, max_start))

        idxs = []
        valid_flags = []
        for k in range(win_frames):
            fi = t0 + k * stride
            valid_flags.append(fi < L)
            idxs.append(min(fi, L - 1))

        av_b.append(ep.av[idxs])
        wr_b.append(ep.wr[idxs])
        st_b.append(ep.state[idxs])
        keep_b.append(valid_flags)
        txt_b.append(text_map[tkey])

        ac_seq, pr_seq, rv_seq = [], [], []
        for fi in idxs:
            ch = resample_chunk(ep.actions, fi, stride, chunk_steps)
            ac_seq.append(ch.reshape(-1))
            if fi - stride >= 0:
                pch = resample_chunk(ep.actions, fi - stride, stride, chunk_steps)
            else:
                pch = np.zeros((chunk_steps, 7), dtype=np.float32)
            pr_seq.append(pch.reshape(-1))
            rch = ch[::-1].copy()
            rch[:, :6] = -rch[:, :6]
            rch[:, 6] = -rch[:, 6]
            rv_seq.append(rch.reshape(-1))

        act_b.append(np.stack(ac_seq, axis=0))
        prev_b.append(np.stack(pr_seq, axis=0))
        rev_b.append(np.stack(rv_seq, axis=0))

    return {
        "av": torch.from_numpy(np.stack(av_b, axis=0)),
        "wr": torch.from_numpy(np.stack(wr_b, axis=0)),
        "st": torch.from_numpy(np.stack(st_b, axis=0)),
        "act": torch.from_numpy(np.stack(act_b, axis=0)),
        "prev_act": torch.from_numpy(np.stack(prev_b, axis=0)),
        "rev_act": torch.from_numpy(np.stack(rev_b, axis=0)),
        "keep": torch.tensor(keep_b, dtype=torch.bool),
        "txt": torch.stack(txt_b, dim=0),
    }


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion to 3D axis-angle (matches robosuite / lerobot/libero 8-D state)."""
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-6:
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def _extract_lerobot_state(obs: dict[str, Any]) -> np.ndarray:
    """8-D state matching lerobot/libero: [eef_pos(3), axisangle(3), gripper_qpos(2)]."""
    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    aa = _quat2axisangle(obs["robot0_eef_quat"])
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    return np.concatenate([pos, aa, grip], axis=0)


@torch.inference_mode()
def eval_mujoco_suite(
    model: Any,
    siglip: SigLIPWrapper,
    suite: str,
    st_mean: np.ndarray,
    st_std: np.ndarray,
    n_episodes: int,
    device: torch.device,
    seed: int = 1000,
    max_steps: int = 360,
    replan_every: int = 5,
    zero_memory: bool = False,
) -> dict[str, Any]:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    os.environ["MUJOCO_GL"] = "egl"
    model.eval()
    ts = benchmark.get_benchmark_dict()[suite]()
    per_task = {}
    total_ok, total_n = 0, 0
    latencies_ms = []

    for tid in range(ts.n_tasks):
        task = ts.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = ts.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        env.seed(seed)
        e_txt = siglip.encode([task.language.strip()]).to(device)
        task_ok = 0

        for ep_i in range(n_episodes):
            env.reset()
            obs = env.set_init_state(init_states[ep_i % len(init_states)])
            for _ in range(10):  # standard LIBERO physics settle
                obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

            mem_state = model.init_episode(1, device=device)
            prev_chunk = torch.zeros(1, 35, device=device)
            exec_buf: list[np.ndarray] = []
            act_queue: list[np.ndarray] = []
            done_ok = False

            for _ in range(max_steps):
                if len(act_queue) == 0:
                    # Rotate 180 deg to match lerobot/libero image orientation
                    av_np = obs["agentview_image"][::-1, ::-1].copy()
                    wr_np = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                    av = torch.from_numpy(np.transpose(av_np, (2, 0, 1))[None]).to(device)
                    wr = torch.from_numpy(np.transpose(wr_np, (2, 0, 1))[None]).to(device)
                    st = _extract_lerobot_state(obs)
                    st_norm = torch.from_numpy(((st - st_mean) / st_std)[None]).to(device)
                    if len(exec_buf) > 0:
                        rec = np.stack(exec_buf[-5:], axis=0)
                        pc = np.zeros((5, 7), dtype=np.float32)
                        pc[-len(rec) :] = rec
                        prev_chunk = torch.from_numpy(pc.reshape(1, 35)).to(device)

                    t0 = time.perf_counter()
                    act_flat, mem_state, _, _ = model.act_step(
                        (av, wr, st_norm), prev_chunk, e_txt,
                        mem_state=mem_state, zero_memory=zero_memory,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    chunk = act_flat[0].view(5, 7).clamp(-1.0, 1.0).cpu().numpy()
                    act_queue = [chunk[k] for k in range(replan_every)]

                a = act_queue.pop(0)
                exec_buf.append(a)
                obs, rew, done, _ = env.step(a.astype(np.float64))
                if bool(env.check_success()) or float(rew) >= 1.0:
                    done_ok = True
                    break
                if bool(done):
                    break

            task_ok += int(done_ok)
            total_ok += int(done_ok)
            total_n += 1
        env.close()
        per_task[f"task_{tid}"] = round(task_ok / n_episodes, 3)
        print(f"  [eval {suite} zero_mem={int(zero_memory)}] task {tid}: {task_ok}/{n_episodes}", flush=True)

    return {
        "suite": suite,
        "success_rate": round(total_ok / max(1, total_n), 4),
        "episodes_ok": f"{total_ok}/{total_n}",
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "per_task": per_task,
    }


def augment_video_batch(img_u8: torch.Tensor, max_shift: int = 0) -> torch.Tensor:
    """Episode-consistent brightness/contrast jitter + random spatial shift on [B, T, 3, H, W].

    Applied consistently across time T within each episode so temporal delta_z reflects real
    physical motion rather than per-frame flicker. Brightness U(0.68, 1.15) covers the ~21%
    darker MuJoCo simulator rendering measured by robotics/check_libero_frames.py.
    """
    x = img_u8.float().div_(255.0)
    b, t, c, h, w = x.shape
    # Episode-consistent brightness & mild per-channel gain
    bright = torch.empty(b, 1, 1, 1, 1, device=x.device).uniform_(0.68, 1.15)
    color = torch.empty(b, 1, c, 1, 1, device=x.device).uniform_(0.92, 1.08)
    x = (x * bright * color).clamp_(0.0, 1.0)
    if max_shift > 0:
        # Episode-consistent random crop via replicate pad
        xp = F.pad(x.reshape(b * t, c, h, w), (max_shift, max_shift, max_shift, max_shift), mode="replicate")
        xp = xp.reshape(b, t, c, h + 2 * max_shift, w + 2 * max_shift)
        dy = torch.randint(0, 2 * max_shift + 1, (b,), device=x.device)
        dx = torch.randint(0, 2 * max_shift + 1, (b,), device=x.device)
        out = torch.empty_like(x)
        for i in range(b):
            yi, xi = int(dy[i]), int(dx[i])
            out[i] = xp[i, :, :, yi : yi + h, xi : xi + w]
        x = out
    return x


def main() -> None:
    ensure_deps()
    setup_hf_token()
    from robotics.saryu_jepa.losses import SIGReg, effective_rank, tangent_hybrid_loss
    from robotics.saryu_jepa.model import SaryuJEPA
    from robotics.saryu_jepa.vision import build_vision_encoder

    suite = os.environ.get("SUITE", "libero_10")
    backbone = os.environ.get("BACKBONE", "resnet18")
    use_memory = os.environ.get("USE_MEMORY", "1") == "1"
    mem_type = os.environ.get("MEM_TYPE", "saryu" if use_memory else "none")
    use_memory = use_memory and (mem_type != "none")
    demos = int(os.environ.get("DEMOS", "20"))
    steps = int(os.environ.get("STEPS", "600"))
    bs = int(os.environ.get("BS", "16"))
    win = int(os.environ.get("WIN", "16"))
    lr = float(os.environ.get("LR", "6e-4"))
    n_ep = int(os.environ.get("N_EP", "5"))
    aug_on = os.environ.get("AUG", "1") == "1"
    seed = int(os.environ.get("SEED", "0"))
    out_dir = Path(os.environ.get("OUT", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_all = time.time()
    train_eps, val_eps, st_mean, st_std, all_tasks = load_libero_suite_from_lerobot(suite, demos_per_task=demos)

    print("Encoding frozen SigLIP instructions & lexical subspace...", flush=True)
    siglip = SigLIPWrapper(device=str(device))
    all_texts = []
    for t in all_tasks:
        all_texts.append(t)
        for p in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
            all_texts.append(p + t)
    embs = siglip.encode(all_texts)
    text_map = {t: e for t, e in zip(all_texts, embs)}
    w_lex, u_act = siglip.build_lexical_subspace()
    # Free SigLIP GPU memory during training
    siglip.model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    encoder = build_vision_encoder(backbone=backbone, proprio_dim=8, embed_dim=256, pretrained=True)
    model = SaryuJEPA(
        encoder=encoder,
        latent_dim=256,
        text_dim=768,
        action_dim=35,
        use_memory=use_memory,
        mem_type=mem_type,
        mem_dim=256,
        mem_layers=2,
        mem_heads=8,
        mem_chunk=8,
        fiber_rank=16,
        hidden_dim=512,
        n_polarity_axes=6,
        w_lex=w_lex,
        u_act=u_act,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: SaryuJEPA(backbone={backbone}, mem_type={mem_type}) | "
          f"{n_train/1e6:.2f}M trainable / {n_params/1e6:.2f}M total | device={device}", flush=True)

    sigreg = SIGReg(num_proj=512, knots=17, weight=0.08).to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    model.train()
    t0 = time.time()
    for step in range(steps):
        warm = max(30, int(0.05 * steps))
        if step < warm:
            cur_lr = lr * (step + 1) / warm
        else:
            prog = (step - warm) / max(1, steps - warm)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = sample_window_batch(train_eps, text_map, bs, win, 5, rng, tempo_aug=True)
        av = batch["av"].to(device, non_blocking=True)
        wr = batch["wr"].to(device, non_blocking=True)
        if aug_on:
            av = augment_video_batch(av)
            wr = augment_video_batch(wr)
        st = batch["st"].to(device, non_blocking=True)
        act = batch["act"].to(device, non_blocking=True)
        prev_act = batch["prev_act"].to(device, non_blocking=True)
        rev_act = batch["rev_act"].to(device, non_blocking=True)
        keep = batch["keep"].to(device, non_blocking=True)
        txt = batch["txt"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, z_seq = model.encode((av, wr, st))  # [B, T, 256]
            valid = keep[:, :-1] & keep[:, 1:]
            z_curr = z_seq[:, :-1][valid]
            z_next = z_seq[:, 1:][valid]
            a_curr = act[:, :-1][valid]
            a_prev = prev_act[:, :-1][valid]
            a_rev = rev_act[:, :-1][valid]

            z_pred = model.predictor(z_curr, a_curr)
            loss_fwd = (z_pred - z_next.float()).square().mean()
            loss_reg = sigreg(z_seq[keep])

            m_local = z_next.float() - z_curr.float()
            m_rev = z_curr.detach().float() - z_next.detach().float()

            s_curr = None
            if model.memory is not None:
                s_seq = model.memory(z_seq.detach().float(), prev_act.float(), keep=keep)
                s_curr = s_seq[:, :-1][valid]

            s_zero = torch.zeros_like(s_curr) if s_curr is not None else None
            nll_local, mae_local = model.action_loss(z_curr, m_local, a_prev, a_curr, s_t=s_zero)
            nll_rev, _ = model.action_loss(z_next.detach(), m_rev, a_curr, a_rev, s_t=s_zero)

            txt_rep = txt[:, None, :].expand(bs, win - 1, -1)[valid]
            m_hat, v_sem = model.tangent_head(z_curr, txt_rep, s_t=s_curr, detach_state=True)
            t_dict = tangent_hybrid_loss(
                pred_m=m_hat, target_dz=m_local.detach(), sem_fiber=v_sem,
                w_cos=1.0, w_l1=2.0, w_norm=1.0, w_cka=0.6, w_pair=0.5,
            )
            nll_tan, mae_tan = model.action_loss(z_curr.detach(), m_hat, a_prev, a_curr, s_t=s_curr)

            loss = loss_fwd + loss_reg + 1.0 * nll_local + 0.4 * nll_rev + 1.0 * t_dict["loss"] + 1.0 * nll_tan

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 0 or (step + 1) % 100 == 0 or step == steps - 1:
            rank = effective_rank(z_curr.detach())
            rec = {
                "step": step + 1, "loss": round(float(loss.item()), 4),
                "fwd": round(float(loss_fwd.item()), 4), "mae": round(float(mae_tan.item()), 4),
                "cos": round(float(t_dict["cos"].item()), 3), "cka": round(float(t_dict["cka"].item()), 3),
                "z_rank": round(rank, 1), "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step+1:4d}/{steps}] loss={rec['loss']:.4f} fwd={rec['fwd']:.4f} "
                  f"mae={rec['mae']:.4f} cos={rec['cos']:.3f} cka={rec['cka']:.3f} "
                  f"z_rank={rec['z_rank']:.1f} ({rec['sec']:.1f}s)", flush=True)

    ckpt_path = out_dir / f"saryu_jepa_mem{int(use_memory)}.pt"
    torch.save({
        "use_memory": use_memory, "suite": suite, "model_state": model.state_dict(),
        "st_mean": st_mean, "st_std": st_std, "w_lex": w_lex, "u_act": u_act, "history": history,
    }, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}", flush=True)

    # Live MuJoCo closed-loop evaluation
    siglip.model.to(device)
    eval_suite = "libero_10" if suite == "all" else suite
    ev = eval_mujoco_suite(model, siglip, eval_suite, st_mean, st_std, n_ep, device=device)
    res = {"use_memory": use_memory, "mem_type": mem_type, "backbone": backbone, "suite": suite,
           "params_m": round(n_params / 1e6, 2), "trainable_m": round(n_train / 1e6, 2),
           "history": history, "eval": ev, "total_sec": round(time.time() - t_all, 1)}
    if use_memory and os.environ.get("INTERVENE", "1") == "1":
        ev_zero = eval_mujoco_suite(model, siglip, eval_suite, st_mean, st_std, n_ep, device=device, zero_memory=True)
        res["eval_zero_memory"] = ev_zero
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print("FINAL RESULT:", json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()

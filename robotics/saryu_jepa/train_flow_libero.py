"""Saryu-Flow-JEPA Kaggle T4 Trainer & Live 3D MuJoCo Evaluator (Target: 90-95%+ LIBERO).

Key design choices for high accuracy + blazing T4 speed:
  1. Pre-extracts frozen DINOv3 ConvNeXt-Tiny 224x224 features ONCE (~3 min on T4):
       - spatial tokens: [L, 98, 384] fp16 (7x7 room + 7x7 wrist)
       - pooled vectors: [L, 768] fp16 (used for full-episode Saryu memory)
     Zero DINOv3 forward passes during training -> 30,000 steps @ BS=64 in ~15-20 min on 1x T4!
  2. Full-episode Saryu Householder memory (stride 2, up to 200 steps = 400 frames from t=0).
  3. Token-level frozen SigLIP language cross-attention + JEPA tangent-bundle head + SIGReg.
  4. 5-step Rectified Flow Matching over 10-step action chunks + EMA (decay=0.999).

Environment variables:
  SUITE      libero_10 | libero_spatial | libero_object | libero_goal (default: libero_10)
  MEM_TYPE   saryu | gru | none (default: saryu)
  DEMOS      demos per task (default: 50 = all available)
  STEPS      training steps (default: 25000)
  BS         batch size (default: 64)
  LR         peak learning rate (default: 4e-4)
  N_EP       live MuJoCo eval episodes per task (default: 10 = 100 rollouts)
  SEED       random seed (default: 0)
  OUT        output directory (default: /kaggle/working)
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

    missing = [m for m in ("lerobot", "timm", "transformers") if importlib.util.find_spec(m) is None]
    pkgs = []
    if "lerobot" in missing:
        pkgs.append("lerobot[libero]")
    pkgs.append("timm>=1.0.20")
    print(f"Ensuring deps ({pkgs})...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def setup_hf_token() -> None:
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


class SigLIPTokenEncoder:
    """Frozen SigLIP returning both pooled [B, 768] and token-level [B, L, 768] embeddings."""

    def __init__(self, model_id: str = "google/siglip-base-patch16-224", device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def encode(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pooled [N, 768], token_seq [N, L, 768])."""
        missing = sorted({t for t in texts if t not in self._cache})
        for i in range(0, len(missing), 32):
            chunk = missing[i : i + 32]
            inp = self.processor(
                text=chunk, padding="max_length", truncation=True, return_tensors="pt"
            ).to(self.device)
            out = self.model.text_model(**inp)
            pooled = F.normalize(out.pooler_output.float(), dim=-1).cpu()
            seq = out.last_hidden_state.float().cpu()  # [B, 64, 768]
            for t, p, s in zip(chunk, pooled, seq):
                self._cache[t] = (p, s)
        ps = torch.stack([self._cache[t][0] for t in texts], dim=0)
        ss = torch.stack([self._cache[t][1] for t in texts], dim=0)
        return ps, ss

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
                    ep, _ = self.encode([pt.format(o=o)])
                    en, _ = self.encode([nt.format(o=o)])
                    ep, en = ep[0], en[0]
                    yp = torch.zeros(k); yp[idx] = 1.0
                    yn = torch.zeros(k); yn[idx] = -1.0
                    y0 = torch.zeros(k)
                    xs.extend([ep, en, 0.5 * (ep + en), 0.5 * (ep + en)])
                    ys.extend([yp, yn, y0, y0])
        X = torch.stack(xs, dim=0).float()
        Y = torch.stack(ys, dim=0).float()
        w_lex = torch.linalg.solve(X.T @ X + 0.03 * torch.eye(X.shape[1]), X.T @ Y)
        u_act, _, _ = torch.linalg.svd(w_lex, full_matrices=False)
        return w_lex, u_act


@dataclass
class PreExtractedEpisode:
    task_str: str
    vis_tokens: np.ndarray  # [L, 98, 384] float16
    pooled: np.ndarray      # [L, 768] float16
    state: np.ndarray       # [L, 8] float32 (normalized)
    actions: np.ndarray     # [L, 7] float32


def _norm_txt(t: str) -> str:
    return " ".join("".join(c for c in str(t).lower() if c.isalnum() or c == " ").split())


def preextract_libero_suite(
    suite: str,
    extractor: Any,
    demos_per_task: int,
    device: torch.device,
) -> tuple[list[PreExtractedEpisode], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stream `lerobot/libero` episodes and pre-extract 224x224 DINOv3 fp16 tokens into RAM."""
    import pandas as pd
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from libero.libero import benchmark

    ts = benchmark.get_benchmark_dict()[suite]()
    wanted_norm = {_norm_txt(ts.get_task(i).language): ts.get_task(i).language for i in range(ts.n_tasks)}

    meta = LeRobotDatasetMetadata("lerobot/libero")
    full = LeRobotDataset("lerobot/libero")
    ti_to_str = {
        int(row.task_index): str(t_str).strip()
        for t_str, row in meta.tasks.iterrows()
        if _norm_txt(t_str) in wanted_norm
    }

    files = sorted(glob.glob(str(full.root / "data" / "*" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in files])
    ep_task = df.groupby("episode_index")["task_index"].first()

    selected_eps: list[int] = []
    for ti in sorted(ti_to_str.keys()):
        eps = sorted(ep_task[ep_task == ti].index.tolist())
        selected_eps.extend(int(e) for e in eps[:demos_per_task])

    print(f"Pre-extracting 224x224 DINOv3 features for {len(selected_eps)} episodes ({suite})...", flush=True)
    ds = LeRobotDataset("lerobot/libero", episodes=selected_eps)

    # Stream in batches of 64 frames through frozen DINOv3 on GPU
    # Apply per-episode mild brightness scaling [0.75, 1.05] to cover the ~21% darker MuJoCo sim!
    ep_bright: dict[int, float] = {}
    bright_rng = np.random.RandomState(42)
    by_ep: dict[int, dict[str, list]] = {}
    buf_av, buf_wr, buf_meta = [], [], []

    def flush_buf():
        if not buf_av:
            return
        av_t = torch.stack(buf_av, dim=0).to(device, non_blocking=True)
        wr_t = torch.stack(buf_wr, dim=0).to(device, non_blocking=True)
        scales = torch.tensor(
            [ep_bright[m[0]] for m in buf_meta], device=device, dtype=torch.float32
        ).view(-1, 1, 1, 1)
        av_t = (av_t.float() * scales).clamp(0.0, 1.0)
        wr_t = (wr_t.float() * scales).clamp(0.0, 1.0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            toks, pool = extractor(av_t, wr_t)
        toks_np = toks.to(torch.float16).cpu().numpy()
        pool_np = pool.to(torch.float16).cpu().numpy()
        for k, (ep_id, ti, st_np, ac_np) in enumerate(buf_meta):
            if ep_id not in by_ep:
                by_ep[ep_id] = {"task": ti_to_str[ti], "tok": [], "pool": [], "st": [], "ac": []}
            by_ep[ep_id]["tok"].append(toks_np[k])
            by_ep[ep_id]["pool"].append(pool_np[k])
            by_ep[ep_id]["st"].append(st_np)
            by_ep[ep_id]["ac"].append(ac_np)
        buf_av.clear(); buf_wr.clear(); buf_meta.clear()

    t0 = time.time()
    for idx in range(len(ds)):
        item = ds[idx]
        ep_id = int(item["episode_index"])
        if ep_id not in ep_bright:
            ep_bright[ep_id] = float(bright_rng.uniform(0.75, 1.05))
        buf_av.append(item["observation.images.image"])
        buf_wr.append(item["observation.images.image2"])
        buf_meta.append((
            ep_id,
            int(item["task_index"]),
            item["observation.state"].float().numpy(),
            item["action"].float().numpy(),
        ))
        if len(buf_av) >= 64:
            flush_buf()
        if (idx + 1) % 20000 == 0:
            print(f"  pre-extracted {idx+1}/{len(ds)} frames ({time.time()-t0:.1f}s)", flush=True)
    flush_buf()

    episodes, all_st, all_ac = [], [], []
    for ep_id in list(by_ep.keys()):
        d = by_ep.pop(ep_id)
        st = np.stack(d["st"], axis=0).astype(np.float32)
        ac = np.stack(d["ac"], axis=0).astype(np.float32)
        all_st.append(st)
        all_ac.append(ac)
        episodes.append(PreExtractedEpisode(
            task_str=d["task"],
            vis_tokens=np.stack(d["tok"], axis=0),
            pooled=np.stack(d["pool"], axis=0),
            state=st,
            actions=ac,
        ))

    cat_st = np.concatenate(all_st, axis=0)
    st_mean = cat_st.mean(axis=0).astype(np.float32)
    st_std = np.clip(cat_st.std(axis=0), 1e-4, None).astype(np.float32)

    cat_ac = np.concatenate(all_ac, axis=0)
    ac_mean = cat_ac.mean(axis=0).astype(np.float32)
    ac_std = np.clip(cat_ac.std(axis=0), 1e-3, None).astype(np.float32)

    for ep in episodes:
        ep.state = ((ep.state - st_mean) / st_std).astype(np.float32)
        ep.actions = ((ep.actions - ac_mean) / ac_std).astype(np.float32)

    print(
        f"Pre-extraction done: {len(episodes)} episodes in {time.time()-t0:.1f}s | "
        f"act_std={np.round(ac_std, 4).tolist()}",
        flush=True,
    )
    return episodes, st_mean, st_std, ac_mean, ac_std, sorted(set(ti_to_str.values()))


def sample_flow_batch(
    episodes: list[PreExtractedEpisode],
    txt_pool_map: dict[str, torch.Tensor],
    txt_seq_map: dict[str, torch.Tensor],
    batch_size: int,
    chunk_steps: int,
    hist_stride: int,
    max_hist: int,
    rng: np.random.RandomState,
) -> dict[str, torch.Tensor]:
    """Sample full-episode-prefix histories [0..t] (stride=2) + current 98x384 DINOv3 tokens."""
    vis_b, pool_hist_b, st_hist_b, aprev_hist_b, keep_b = [], [], [], [], []
    pool_next_b, st_next_b, act_b, tp_b, ts_b = [], [], [], [], []
    lens = []

    for _ in range(batch_size):
        ep = episodes[rng.randint(0, len(episodes))]
        L = len(ep.actions)
        t = int(rng.randint(0, max(1, L - 2)))
        # Strided full episode history from t=0 ending at t!
        h_idxs = list(range(t % hist_stride, t + 1, hist_stride))[-max_hist:]
        if not h_idxs or h_idxs[-1] != t:
            h_idxs.append(t)
        lens.append(len(h_idxs))

        vis_b.append(ep.vis_tokens[t])
        pool_hist_b.append(ep.pooled[h_idxs])
        st_hist_b.append(ep.state[h_idxs])
        ap_h = np.zeros((len(h_idxs), 7), dtype=np.float32)
        for j, fi in enumerate(h_idxs):
            if fi > 0:
                ap_h[j] = ep.actions[fi - 1]
        aprev_hist_b.append(ap_h)

        t_next = min(t + chunk_steps, L - 1)
        pool_next_b.append(ep.pooled[t_next])
        st_next_b.append(ep.state[t_next])

        a_idxs = np.clip(np.arange(t, t + chunk_steps), 0, L - 1)
        act_b.append(ep.actions[a_idxs])
        tp_b.append(txt_pool_map[ep.task_str])
        ts_b.append(txt_seq_map[ep.task_str])

    max_T = max(lens)
    B = batch_size
    ph_pad = np.zeros((B, max_T, 768), dtype=np.float16)
    sh_pad = np.zeros((B, max_T, 8), dtype=np.float32)
    ap_pad = np.zeros((B, max_T, 7), dtype=np.float32)
    keep = np.zeros((B, max_T), dtype=bool)
    for i in range(B):
        n = lens[i]
        # Right-align or left-align? Left-align + keep mask; read index = lens[i] - 1!
        ph_pad[i, :n] = pool_hist_b[i]
        sh_pad[i, :n] = st_hist_b[i]
        ap_pad[i, :n] = aprev_hist_b[i]
        keep[i, :n] = True

    return {
        "vis_tok": torch.from_numpy(np.stack(vis_b, axis=0)),            # [B, 98, 384] fp16
        "pool_hist": torch.from_numpy(ph_pad),                           # [B, T, 768] fp16
        "st_hist": torch.from_numpy(sh_pad),                             # [B, T, 8]
        "aprev_hist": torch.from_numpy(ap_pad),                          # [B, T, 7]
        "keep": torch.from_numpy(keep),                                  # [B, T] bool
        "last_idx": torch.tensor([n - 1 for n in lens], dtype=torch.long),
        "pool_next": torch.from_numpy(np.stack(pool_next_b, axis=0)),    # [B, 768] fp16
        "st_next": torch.from_numpy(np.stack(st_next_b, axis=0)),        # [B, 8]
        "act_chunk": torch.from_numpy(np.stack(act_b, axis=0)),          # [B, K, 7]
        "txt_pool": torch.stack(tp_b, dim=0),                            # [B, 768]
        "txt_seq": torch.stack(ts_b, dim=0),                             # [B, 64, 768]
    }


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-6:
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def _extract_lerobot_state(obs: dict[str, Any]) -> np.ndarray:
    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    aa = _quat2axisangle(obs["robot0_eef_quat"])
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    return np.concatenate([pos, aa, grip], axis=0)


@torch.inference_mode()
def eval_flow_mujoco(
    model: Any,
    extractor: Any,
    siglip: SigLIPTokenEncoder,
    suite: str,
    st_mean: np.ndarray,
    st_std: np.ndarray,
    ac_mean: np.ndarray,
    ac_std: np.ndarray,
    n_episodes: int,
    device: torch.device,
    hist_stride: int = 2,
    replan_every: int = 6,
    flow_steps: int = 8,
    max_steps: int = 520,
    seed: int = 1000,
) -> dict[str, Any]:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    model.eval()
    ts = benchmark.get_benchmark_dict()[suite]()
    per_task = {}
    total_ok, total_n = 0, 0
    latencies_ms = []

    for tid in range(ts.n_tasks):
        task = ts.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = ts.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
        env.seed(seed)
        e_pool, e_seq = siglip.encode([task.language.strip()])
        e_pool, e_seq = e_pool.to(device), e_seq.to(device)
        task_ok = 0

        for ep_i in range(n_episodes):
            env.reset()
            obs = env.set_init_state(init_states[ep_i % len(init_states)])
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

            mem_state = model.memory.init_state(1, device=device) if model.memory is not None else None
            prev_act = torch.zeros(1, 7, device=device)
            act_queue: list[np.ndarray] = []
            s_t = None
            done_ok = False

            for step in range(max_steps):
                need_mem = (model.memory is not None) and (step % hist_stride == 0)
                need_plan = len(act_queue) == 0

                if need_mem or need_plan:
                    av_np = obs["agentview_image"][::-1, ::-1].copy()
                    wr_np = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                    av = torch.from_numpy(np.transpose(av_np, (2, 0, 1))[None]).to(device)
                    wr = torch.from_numpy(np.transpose(wr_np, (2, 0, 1))[None]).to(device)
                    st = _extract_lerobot_state(obs)
                    st_norm = torch.from_numpy(((st - st_mean) / st_std)[None]).to(device)

                    t0 = time.perf_counter()
                    vis_tok, pooled = extractor(av, wr)
                    z_t = model.encode_compact(pooled, st_norm)
                    if need_mem:
                        s_t, mem_state = model.memory.step(z_t, prev_act, mem_state)

                    if need_plan:
                        m_hat, _ = model.tangent_head(z_t, e_pool, s_t=s_t, detach_state=True)
                        ctx, ctx_mask = model.build_context(vis_tok, e_seq, None, st_norm, s_t, m_hat)
                        cond = z_t + m_hat + (s_t if s_t is not None else 0.0)
                        chunk_norm = model.sample_chunk(ctx, ctx_mask, cond, n_steps=flow_steps)[0].cpu().numpy()
                        chunk = np.clip(chunk_norm * ac_std + ac_mean, -1.0, 1.0)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        act_queue = [chunk[k] for k in range(replan_every)]

                a = act_queue.pop(0)
                a_norm = (a.astype(np.float32) - ac_mean) / ac_std
                prev_act = torch.from_numpy(a_norm[None]).to(device)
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
        print(f"  [eval {suite}] task {tid}: {task_ok}/{n_episodes}", flush=True)

    return {
        "suite": suite,
        "success_rate": round(total_ok / max(1, total_n), 4),
        "episodes_ok": f"{total_ok}/{total_n}",
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "per_task": per_task,
    }


def main() -> None:
    ensure_deps()
    setup_hf_token()
    from robotics.saryu_jepa.flow_policy import DINOv3PatchExtractor, ModelEMA, SaryuFlowJEPA
    from robotics.saryu_jepa.losses import SIGReg, effective_rank, tangent_hybrid_loss

    suite = os.environ.get("SUITE", "libero_10")
    mem_type = os.environ.get("MEM_TYPE", "saryu")
    demos = int(os.environ.get("DEMOS", "50"))
    steps = int(os.environ.get("STEPS", "25000"))
    bs = int(os.environ.get("BS", "64"))
    lr = float(os.environ.get("LR", "4e-4"))
    n_ep = int(os.environ.get("N_EP", "10"))
    seed = int(os.environ.get("SEED", "0"))
    out_dir = Path(os.environ.get("OUT", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 13)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_all = time.time()
    extractor = DINOv3PatchExtractor(pretrained=True, img_size=224).to(device).eval()
    episodes, st_mean, st_std, ac_mean, ac_std, all_tasks = preextract_libero_suite(
        suite, extractor, demos, device
    )
    # Move frozen extractor to CPU during training to free VRAM
    extractor.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    siglip = SigLIPTokenEncoder(device=str(device))
    p_embs, s_embs = siglip.encode(all_tasks)
    txt_pool_map = {t: p for t, p in zip(all_tasks, p_embs)}
    txt_seq_map = {t: s for t, s in zip(all_tasks, s_embs)}
    w_lex, u_act = siglip.build_lexical_subspace()
    siglip.model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = SaryuFlowJEPA(
        vis_dim=384, proprio_dim=8, text_dim=768, action_dim=7, chunk_steps=10,
        d_model=256, n_flow_layers=4, n_heads=8, mem_type=mem_type,
        mem_layers=2, mem_heads=8, mem_chunk=8, w_lex=w_lex, u_act=u_act,
    ).to(device)
    ema = ModelEMA(model, decay=0.999)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: SaryuFlowJEPA(mem_type={mem_type}) | {n_train/1e6:.2f}M trainable | device={device}", flush=True)

    sigreg = SIGReg(num_proj=512, knots=17, weight=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = []
    model.train()
    t0 = time.time()
    bad_steps = 0
    for step in range(steps):
        warm = max(500, int(0.04 * steps))
        if step < warm:
            cur_lr = lr * (step + 1) / warm
        else:
            prog = (step - warm) / max(1, steps - warm)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = sample_flow_batch(episodes, txt_pool_map, txt_seq_map, bs, 10, 2, 200, rng)
        vis_tok = batch["vis_tok"].to(device, non_blocking=True).float()
        pool_hist = batch["pool_hist"].to(device, non_blocking=True).float()
        st_hist = batch["st_hist"].to(device, non_blocking=True).float()
        aprev_hist = batch["aprev_hist"].to(device, non_blocking=True).float()
        keep = batch["keep"].to(device, non_blocking=True)
        last_idx = batch["last_idx"].to(device, non_blocking=True)
        pool_next = batch["pool_next"].to(device, non_blocking=True).float()
        st_next = batch["st_next"].to(device, non_blocking=True).float()
        act_chunk = batch["act_chunk"].to(device, non_blocking=True).float()
        txt_pool = batch["txt_pool"].to(device, non_blocking=True).float()
        txt_seq = batch["txt_seq"].to(device, non_blocking=True).float()

        # Mild feature noise regularization on frozen DINOv3 tokens
        vis_tok = vis_tok + 0.02 * torch.randn_like(vis_tok)

        # Pure fp32 policy training (10M params -> fast on T4, 100% immune to fp16 NaN underflow)
        opt.zero_grad(set_to_none=True)
        z_hist = model.encode_compact(pool_hist, st_hist)  # [B, T, 256]
        b_idx = torch.arange(bs, device=device)
        z_t = z_hist[b_idx, last_idx]
        st_t = st_hist[b_idx, last_idx]
        z_next = model.encode_compact(pool_next, st_next)

        s_t = None
        if model.memory is not None:
            s_seq = model.memory(z_hist.detach(), aprev_hist, keep=keep)
            s_t = s_seq[b_idx, last_idx]

        # JEPA tangent alignment + SIGReg anti-collapse
        dz = z_next - z_t
        m_hat, v_sem = model.tangent_head(z_t, txt_pool, s_t=s_t, detach_state=True)
        t_dict = tangent_hybrid_loss(
            pred_m=m_hat, target_dz=dz.detach(), sem_fiber=v_sem,
            w_cos=1.0, w_l1=1.0, w_norm=0.5, w_cka=0.4, w_pair=0.3,
        )
        loss_reg = sigreg(z_t)

        # Rectified Flow Matching action chunk loss
        ctx, ctx_mask = model.build_context(vis_tok, txt_seq, None, st_t, s_t, m_hat)
        cond = z_t + m_hat + (s_t if s_t is not None else 0.0)
        loss_flow = model.flow_matching_loss(act_chunk, ctx, ctx_mask, cond)

        loss = loss_flow + 0.25 * t_dict["loss"] + loss_reg
        if not torch.isfinite(loss):
            bad_steps += 1
            print(f"[WARN step {step+1}] non-finite loss ({loss.item()}); skipping ({bad_steps}/5)", flush=True)
            if bad_steps >= 5:
                raise RuntimeError(f"Aborting at step {step+1}: 5 consecutive non-finite losses")
            continue
        bad_steps = 0

        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gnorm):
            opt.step()
            ema.update(model)
        else:
            print(f"[WARN step {step+1}] non-finite grad norm; skipping step", flush=True)

        if step == 0 or (step + 1) % 1000 == 0 or step == steps - 1:
            rec = {
                "step": step + 1,
                "loss_flow": round(float(loss_flow.item()), 4),
                "cos": round(float(t_dict["cos"].item()), 3),
                "cka": round(float(t_dict["cka"].item()), 3),
                "z_rank": round(effective_rank(z_t.detach()), 1),
                "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step+1:5d}/{steps}] flow={rec['loss_flow']:.4f} "
                  f"cos={rec['cos']:.3f} cka={rec['cka']:.3f} z_rank={rec['z_rank']:.1f} ({rec['sec']:.1f}s)",
                  flush=True)

    ckpt_path = out_dir / f"saryu_flow_jepa_{mem_type}.pt"
    torch.save({
        "mem_type": mem_type, "suite": suite, "ema_state": ema.shadow.state_dict(),
        "st_mean": st_mean, "st_std": st_std, "ac_mean": ac_mean, "ac_std": ac_std,
        "w_lex": w_lex, "u_act": u_act, "history": history,
    }, ckpt_path)
    print(f"Saved EMA checkpoint to {ckpt_path}", flush=True)

    # Live 3D MuJoCo closed-loop eval using EMA weights!
    extractor.to(device).eval()
    siglip.model.to(device).eval()
    ev = eval_flow_mujoco(
        ema.shadow, extractor, siglip, suite, st_mean, st_std, ac_mean, ac_std, n_ep, device=device,
    )
    res = {
        "mem_type": mem_type, "suite": suite, "trainable_m": round(n_train / 1e6, 2),
        "history": history, "eval": ev, "total_sec": round(time.time() - t_all, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print("FINAL FLOW RESULT:", json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()

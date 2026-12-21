"""Stage 5 Saryu-E2E-Flow-JEPA Kaggle T4 Trainer & Live 3D MuJoCo Evaluator.

Breaks the frozen-vision 33% ceiling by combining:
  1. End-to-end fine-tuned dual FiLM-ResNet-18 (GroupNorm) on RAM-cached 128x128 uint8
     room + wrist frames (~10 GB RAM for all 379 LIBERO-10 episodes).
  2. Full-episode Saryu Householder memory (stride 2, up to 400 frames from t=0) over
     compact frozen DINOv3 pooled embeddings (~150 MB RAM) + proprio + prev actions.
  3. Masked token-level SigLIP cross-attention + JEPA tangent head + SIGReg.
  4. 8-step Rectified Flow Matching over standardized 10-step action chunks + EMA.
"""

from __future__ import annotations

import glob
from concurrent.futures import ThreadPoolExecutor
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


class SigLIPMaskedEncoder:
    """Frozen SigLIP returning pooled [N, 768], token seq [N, L, 768], and pad mask [N, L]."""

    def __init__(self, model_id: str = "google/siglip-base-patch16-224", device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self.pad_id = getattr(self.processor.tokenizer, "pad_token_id", 1)
        if self.pad_id is None:
            self.pad_id = 1
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def encode(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        missing = sorted({t for t in texts if t not in self._cache})
        for i in range(0, len(missing), 32):
            chunk = missing[i : i + 32]
            inp = self.processor(
                text=chunk, padding="max_length", truncation=True, return_tensors="pt"
            ).to(self.device)
            out = self.model.text_model(**inp)
            pooled = F.normalize(out.pooler_output.float(), dim=-1).cpu()
            seq = out.last_hidden_state.float().cpu()
            if "attention_mask" in inp:
                pad_mask = (inp["attention_mask"] == 0).cpu()
            else:
                pad_mask = (inp["input_ids"] == self.pad_id).cpu()
            pad_mask[:, 0] = False  # never mask all tokens
            for t, p, s, m in zip(chunk, pooled, seq, pad_mask):
                self._cache[t] = (p, s, m)
        ps = torch.stack([self._cache[t][0] for t in texts], dim=0)
        ss = torch.stack([self._cache[t][1] for t in texts], dim=0)
        ms = torch.stack([self._cache[t][2] for t in texts], dim=0)
        return ps, ss, ms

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
                    ep, _, _ = self.encode([pt.format(o=o)])
                    en, _, _ = self.encode([nt.format(o=o)])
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
class CachedE2EEpisode:
    task_str: str
    av_imgs: np.ndarray    # [L, 3, 128, 128] uint8
    wr_imgs: np.ndarray    # [L, 3, 128, 128] uint8
    pooled: np.ndarray     # [L, 768] float16 (frozen DINOv3 pooled for full-episode memory)
    state: np.ndarray      # [L, 8] float32 (normalized)
    actions: np.ndarray    # [L, 7] float32 (normalized)


def _norm_txt(t: str) -> str:
    return " ".join("".join(c for c in str(t).lower() if c.isalnum() or c == " ").split())


def load_e2e_libero_suite(
    suite: str,
    extractor: Any,
    demos_per_task: int,
    device: torch.device,
    img_size: int = 128,
) -> tuple[list[CachedE2EEpisode], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Cache img_size x img_size uint8 frames + pre-extracted DINOv3 pooled vectors into RAM."""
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

    print(f"Caching {img_size}x{img_size} uint8 frames + DINOv3 pooled history for {len(selected_eps)} eps ({suite})...", flush=True)
    ds = LeRobotDataset("lerobot/libero", episodes=selected_eps)

    by_ep: dict[int, dict[str, list]] = {}
    buf_av, buf_wr, buf_meta = [], [], []

    def flush_buf():
        if not buf_av:
            return
        av_t = torch.stack(buf_av, dim=0).to(device, non_blocking=True)
        wr_t = torch.stack(buf_wr, dim=0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, pool = extractor(av_t, wr_t)
        pool_np = pool.to(torch.float16).cpu().numpy()

        av_rs = F.interpolate(av_t.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)
        wr_rs = F.interpolate(wr_t.float(), size=(img_size, img_size), mode="bilinear", align_corners=False)
        av_u8 = (av_rs.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        wr_u8 = (wr_rs.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()

        for k, (ep_id, ti, st_np, ac_np) in enumerate(buf_meta):
            if ep_id not in by_ep:
                by_ep[ep_id] = {"task": ti_to_str[ti], "av": [], "wr": [], "pool": [], "st": [], "ac": []}
            by_ep[ep_id]["av"].append(av_u8[k])
            by_ep[ep_id]["wr"].append(wr_u8[k])
            by_ep[ep_id]["pool"].append(pool_np[k])
            by_ep[ep_id]["st"].append(st_np)
            by_ep[ep_id]["ac"].append(ac_np)
        buf_av.clear(); buf_wr.clear(); buf_meta.clear()

    t0 = time.time()
    for idx in range(len(ds)):
        item = ds[idx]
        buf_av.append(item["observation.images.image"])
        buf_wr.append(item["observation.images.image2"])
        buf_meta.append((
            int(item["episode_index"]),
            int(item["task_index"]),
            item["observation.state"].float().numpy(),
            item["action"].float().numpy(),
        ))
        if len(buf_av) >= 64:
            flush_buf()
        if (idx + 1) % 20000 == 0:
            print(f"  cached {idx+1}/{len(ds)} frames ({time.time()-t0:.1f}s)", flush=True)
    flush_buf()

    episodes, all_st, all_ac = [], [], []
    for ep_id in list(by_ep.keys()):
        d = by_ep.pop(ep_id)
        st = np.stack(d["st"], axis=0).astype(np.float32)
        ac = np.stack(d["ac"], axis=0).astype(np.float32)
        all_st.append(st)
        all_ac.append(ac)
        episodes.append(CachedE2EEpisode(
            task_str=d["task"],
            av_imgs=np.stack(d["av"], axis=0),
            wr_imgs=np.stack(d["wr"], axis=0),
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
        f"Caching done: {len(episodes)} eps in {time.time()-t0:.1f}s | "
        f"act_std={np.round(ac_std, 4).tolist()}",
        flush=True,
    )
    return episodes, st_mean, st_std, ac_mean, ac_std, sorted(set(ti_to_str.values()))


def augment_live_images(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Fast GPU random shift + brightness/contrast jitter for end-to-end CNN training."""
    B, C, H, W = x.shape
    x = x.float() / 255.0
    # Brightness [0.72, 1.08] covers the ~21% darker MuJoCo sim!
    bright = torch.empty((B, 1, 1, 1), device=x.device).uniform_(0.72, 1.08)
    contrast = torch.empty((B, 1, 1, 1), device=x.device).uniform_(0.88, 1.12)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = ((x - mean) * contrast + mean) * bright
    x = x.clamp(0.0, 1.0)
    if pad > 0:
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        oy = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
        ox = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
        out = torch.empty_like(x)
        for i in range(B):
            yi, xi = int(oy[i]), int(ox[i])
            out[i] = x_pad[i, :, yi : yi + H, xi : xi + W]
        x = out
    return x


def sample_e2e_batch(
    episodes: list[CachedE2EEpisode],
    txt_pool_map: dict[str, torch.Tensor],
    txt_seq_map: dict[str, torch.Tensor],
    txt_mask_map: dict[str, torch.Tensor],
    batch_size: int,
    chunk_steps: int,
    hist_stride: int,
    max_hist: int,
    rng: np.random.RandomState,
) -> dict[str, torch.Tensor]:
    av_b, wr_b, pool_hist_b, st_hist_b, aprev_hist_b = [], [], [], [], []
    pool_curr_b, st_curr_b = [], []
    pool_next_b, st_next_b, act_b, tp_b, ts_b, tm_b = [], [], [], [], [], []
    lens = []

    for _ in range(batch_size):
        ep = episodes[rng.randint(0, len(episodes))]
        L = len(ep.actions)
        t = int(rng.randint(0, max(1, L - 2)))
        # Exact same 0, stride, 2*stride, ... cadence as eval_e2e_mujoco (step % hist_stride == 0)
        h_idxs = list(range(0, t + 1, hist_stride))[-max_hist:]
        lens.append(len(h_idxs))

        av_b.append(ep.av_imgs[t])
        wr_b.append(ep.wr_imgs[t])
        pool_curr_b.append(ep.pooled[t])
        st_curr_b.append(ep.state[t])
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
        tm_b.append(txt_mask_map[ep.task_str])

    max_T = max(lens)
    B = batch_size
    ph_pad = np.zeros((B, max_T, 768), dtype=np.float16)
    sh_pad = np.zeros((B, max_T, 8), dtype=np.float32)
    ap_pad = np.zeros((B, max_T, 7), dtype=np.float32)
    keep = np.zeros((B, max_T), dtype=bool)
    for i in range(B):
        n = lens[i]
        ph_pad[i, :n] = pool_hist_b[i]
        sh_pad[i, :n] = st_hist_b[i]
        ap_pad[i, :n] = aprev_hist_b[i]
        keep[i, :n] = True

    return {
        "av_img": torch.from_numpy(np.stack(av_b, axis=0)),            # [B, 3, S, S] uint8
        "wr_img": torch.from_numpy(np.stack(wr_b, axis=0)),            # [B, 3, S, S] uint8
        "pool_curr": torch.from_numpy(np.stack(pool_curr_b, axis=0)),  # [B, 768] fp16
        "st_curr": torch.from_numpy(np.stack(st_curr_b, axis=0)),      # [B, 8]
        "pool_hist": torch.from_numpy(ph_pad),                         # [B, T, 768] fp16
        "st_hist": torch.from_numpy(sh_pad),                           # [B, T, 8]
        "aprev_hist": torch.from_numpy(ap_pad),                        # [B, T, 7]
        "keep": torch.from_numpy(keep),                                # [B, T] bool
        "last_idx": torch.tensor([n - 1 for n in lens], dtype=torch.long),
        "pool_next": torch.from_numpy(np.stack(pool_next_b, axis=0)),
        "st_next": torch.from_numpy(np.stack(st_next_b, axis=0)),
        "act_chunk": torch.from_numpy(np.stack(act_b, axis=0)),        # [B, K, 7]
        "txt_pool": torch.stack(tp_b, dim=0),
        "txt_seq": torch.stack(ts_b, dim=0),
        "txt_mask": torch.stack(tm_b, dim=0),                          # [B, L_txt] bool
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
def eval_e2e_mujoco(
    model: Any,
    extractor: Any,
    siglip: SigLIPMaskedEncoder,
    suite: str,
    st_mean: np.ndarray,
    st_std: np.ndarray,
    ac_mean: np.ndarray,
    ac_std: np.ndarray,
    n_episodes: int,
    device: torch.device,
    hist_stride: int = 4,
    replan_every: int = 3,
    flow_steps: int = 10,
    max_steps: int = 520,
    use_te: bool = True,
    seed: int = 1000,
    img_size: int = 128,
    amp_fp16: bool = False,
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
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=img_size, camera_widths=img_size)
        env.seed(seed)
        e_pool, e_seq, e_mask = siglip.encode([task.language.strip()])
        e_pool, e_seq, e_mask = e_pool.to(device), e_seq.to(device), e_mask.to(device)
        task_ok = 0

        for ep_i in range(n_episodes):
            env.reset()
            obs = env.set_init_state(init_states[ep_i % len(init_states)])
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

            mem_state = model.memory.init_state(1, device=device) if model.memory is not None else None
            prev_act = torch.zeros(1, 7, device=device)
            # Temporal ensemble buffer: list of (remaining_chunk_array, cursor)
            active_chunks: list[tuple[np.ndarray, int]] = []
            steps_since_plan = replan_every
            s_t = None
            done_ok = False

            for step in range(max_steps):
                need_mem = (model.memory is not None) and (step % hist_stride == 0)
                need_plan = (steps_since_plan >= replan_every) or (len(active_chunks) == 0)

                if need_mem or need_plan:
                    av_np = obs["agentview_image"][::-1, ::-1].copy()
                    wr_np = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                    av = torch.from_numpy(np.transpose(av_np, (2, 0, 1))[None]).to(device)
                    wr = torch.from_numpy(np.transpose(wr_np, (2, 0, 1))[None]).to(device)
                    st = _extract_lerobot_state(obs)
                    st_norm = torch.from_numpy(((st - st_mean) / st_std)[None]).to(device)

                    t0 = time.perf_counter()
                    use_amp = amp_fp16 and device.type == "cuda"
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        _, pooled = extractor(av, wr)
                    z_t = model.encode_compact(pooled, st_norm)
                    if need_mem:
                        s_t, mem_state = model.memory.step(z_t, prev_act, mem_state)

                    if need_plan:
                        vis_tok = model.encode_live_vision(av, wr, e_pool, cnn_fp16=use_amp)
                        m_hat = (
                            model.tangent_head(z_t, e_pool, s_t=s_t, detach_state=True)[0]
                            if model.tangent_head is not None else None
                        )
                        ctx, ctx_mask = model.build_context(vis_tok, e_seq, e_mask, st_norm, s_t, m_hat)
                        cond = z_t + (m_hat if m_hat is not None else 0.0) + (s_t if s_t is not None else 0.0)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            chunk_norm = model.sample_chunk(ctx, ctx_mask, cond, n_steps=flow_steps)[0].float().cpu().numpy()
                        chunk = np.clip(chunk_norm * ac_std + ac_mean, -1.0, 1.0)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        if use_te:
                            active_chunks.append((chunk, 0))
                        else:
                            active_chunks = [(chunk, 0)]
                        steps_since_plan = 0

                # Temporal ensembling: exp-weighted average of overlapping chunks (ACT / DP trick)
                if use_te and len(active_chunks) > 1:
                    ws = np.array([math.exp(-0.5 * idx) for idx in range(len(active_chunks))], dtype=np.float32)
                    # Newer chunks are at the end -> give highest weight to newest chunk!
                    ws = ws[::-1]
                    ws = ws / ws.sum()
                    a = sum(w * ch[cur] for w, (ch, cur) in zip(ws, active_chunks))
                    # Keep gripper crisp (use newest chunk's gripper sign)
                    a[6] = active_chunks[-1][0][active_chunks[-1][1]][6]
                else:
                    ch, cur = active_chunks[-1]
                    a = ch[cur].copy()

                active_chunks = [(ch, cur + 1) for ch, cur in active_chunks if cur + 1 < len(ch)]
                steps_since_plan += 1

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

    mean_lat = round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0
    eff_hz = round((1000.0 / mean_lat) * replan_every, 1) if mean_lat > 0 else 0.0
    return {
        "suite": suite,
        "success_rate": round(total_ok / max(1, total_n), 4),
        "episodes_ok": f"{total_ok}/{total_n}",
        "mean_latency_ms": mean_lat,
        "effective_hz": eff_hz,
        "replan_every": replan_every,
        "use_te": use_te,
        "flow_steps": flow_steps,
        "per_task": per_task,
    }


def main() -> None:
    ensure_deps()
    setup_hf_token()
    from robotics.saryu_jepa.e2e_flow_policy import ModelEMA, SaryuE2EFlowJEPA
    from robotics.saryu_jepa.flow_policy import DINOv3PatchExtractor
    from robotics.saryu_jepa.losses import SADLSupplyDemandLoss, SIGReg, effective_rank, tangent_hybrid_loss

    suite = os.environ.get("SUITE", "libero_10")
    mem_type = os.environ.get("MEM_TYPE", "matrix_householder")
    vision_backbone = os.environ.get("VISION_BACKBONE", "resnet18")
    img_size = int(os.environ.get("IMG_SIZE", "128"))
    sadl_weight = float(os.environ.get("SADL_WEIGHT", "0.0"))
    cnn_fp16 = os.environ.get("CNN_FP16", "0").strip().lower() in ("1", "true", "yes")
    amp_fp16 = os.environ.get("AMP_FP16", "0").strip().lower() in ("1", "true", "yes")
    eval_fp16 = os.environ.get("EVAL_FP16", "0").strip().lower() in ("1", "true", "yes")
    freeze_early_vis = os.environ.get("FREEZE_EARLY_VIS", "0").strip().lower() in ("1", "true", "yes")
    use_te = os.environ.get("USE_TE", "1").strip().lower() in ("1", "true", "yes")
    demos = int(os.environ.get("DEMOS", "50"))
    steps = int(os.environ.get("STEPS", "45000"))
    bs = int(os.environ.get("BS", "64"))
    lr_vis = float(os.environ.get("LR_VIS", "1e-4"))
    lr_head = float(os.environ.get("LR_HEAD", "3e-4"))
    d_model = int(os.environ.get("D_MODEL", "256"))
    n_heads = int(os.environ.get("N_HEADS", "8"))
    mem_heads = int(os.environ.get("MEM_HEADS", "8"))
    use_jepa = os.environ.get("USE_JEPA", "1").strip().lower() in ("1", "true", "yes")
    xview_weight = float(os.environ.get("XVIEW_WEIGHT", "0.0"))
    flow_steps = int(os.environ.get("FLOW_STEPS", "10"))
    n_flow_layers = int(os.environ.get("FLOW_LAYERS", "6"))
    hist_stride = int(os.environ.get("HIST_STRIDE", "4"))
    replan_every = int(os.environ.get("REPLAN", "3"))
    n_ep = int(os.environ.get("N_EP", "10"))
    seed = int(os.environ.get("SEED", "0"))
    out_dir = Path(os.environ.get("OUT", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 13)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_all = time.time()
    extractor = DINOv3PatchExtractor(pretrained=True, img_size=128).to(device).eval()
    episodes, st_mean, st_std, ac_mean, ac_std, all_tasks = load_e2e_libero_suite(
        suite, extractor, demos, device, img_size=img_size
    )
    extractor.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    siglip = SigLIPMaskedEncoder(device=str(device))
    p_embs, s_embs, m_embs = siglip.encode(all_tasks)
    txt_pool_map = {t: p for t, p in zip(all_tasks, p_embs)}
    txt_seq_map = {t: s for t, s in zip(all_tasks, s_embs)}
    txt_mask_map = {t: m for t, m in zip(all_tasks, m_embs)}
    w_lex, u_act = siglip.build_lexical_subspace()
    siglip.model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = SaryuE2EFlowJEPA(
        hist_vis_dim=768, proprio_dim=8, text_dim=768, action_dim=7, chunk_steps=10,
        d_model=d_model, n_flow_layers=n_flow_layers, n_heads=n_heads, mem_type=mem_type,
        mem_layers=2, mem_heads=mem_heads, mem_chunk=8, pretrained_vision=True,
        vision_backbone=vision_backbone, img_size=img_size, use_jepa=use_jepa,
        w_lex=w_lex, u_act=u_act,
    ).to(device)
    if freeze_early_vis:
        for cam in (model.cam_av, model.cam_wr):
            for sub_name in ("stem", "layer1", "layer2"):
                sub = getattr(cam, sub_name, None)
                if sub is not None:
                    for p in sub.parameters():
                        p.requires_grad_(False)
    ema = ModelEMA(model, decay=0.999)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Model: SaryuE2EFlowJEPA(mem={mem_type}, vis={vision_backbone}@{img_size}, "
        f"flow={n_flow_layers}L, sadl={sadl_weight}, cnn_fp16={cnn_fp16}, amp_fp16={amp_fp16}, "
        f"freeze_early={freeze_early_vis}, use_te={use_te}, replan={replan_every}) "
        f"| {n_train/1e6:.2f}M trainable | device={device}",
        flush=True,
    )

    sigreg = SIGReg(num_proj=512, knots=17, weight=0.05).to(device)
    sadl = SADLSupplyDemandLoss(weight=sadl_weight).to(device) if sadl_weight > 0.0 else None
    opt = torch.optim.AdamW(model.vision_param_groups(lr_vis, lr_head), weight_decay=1e-4)
    use_amp = (cnn_fp16 or amp_fp16) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    base_lrs = [lr_vis, lr_head]

    history = []
    model.train()
    t0 = time.time()
    bad_steps = 0
    pool_exec = ThreadPoolExecutor(max_workers=1)
    next_fut = pool_exec.submit(
        sample_e2e_batch, episodes, txt_pool_map, txt_seq_map, txt_mask_map, bs, 10, hist_stride, 100, rng
    )
    for step in range(steps):
        warm = max(500, int(0.04 * steps))
        if step < warm:
            mult = (step + 1) / warm
        else:
            prog = (step - warm) / max(1, steps - warm)
            mult = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        batch = next_fut.result()
        if step + 1 < steps:
            next_fut = pool_exec.submit(
                sample_e2e_batch, episodes, txt_pool_map, txt_seq_map, txt_mask_map, bs, 10, hist_stride, 100, rng
            )
        av_img = augment_live_images(batch["av_img"].to(device, non_blocking=True), pad=4)
        wr_img = augment_live_images(batch["wr_img"].to(device, non_blocking=True), pad=4)
        pool_curr = batch["pool_curr"].to(device, non_blocking=True).float()
        st_t = batch["st_curr"].to(device, non_blocking=True).float()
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
        txt_mask = batch["txt_mask"].to(device, non_blocking=True)

        # Pure fp32 policy/memory/flow/JEPA; optional fp16 autocast ONLY on CNN vision stem
        opt.zero_grad(set_to_none=True)
        h_t, z_t = model.encode_compact_with_pre(pool_curr, st_t)
        z_next = model.encode_compact(pool_next, st_next)

        s_t = None
        if model.memory is not None:
            b_idx = torch.arange(bs, device=device)
            z_hist = model.encode_compact(pool_hist, st_hist)
            s_seq = model.memory(z_hist.detach(), aprev_hist, keep=keep)
            s_t = s_seq[b_idx, last_idx]

        # JEPA tangent alignment (when enabled) + SIGReg + optional SADL / Cross-View JEPA
        if model.tangent_head is not None:
            dz = z_next - z_t
            m_hat, v_sem = model.tangent_head(z_t, txt_pool, s_t=s_t, detach_state=True)
            t_dict = tangent_hybrid_loss(
                pred_m=m_hat, target_dz=dz.detach(), sem_fiber=v_sem,
                w_cos=1.0, w_l1=1.0, w_norm=0.5, w_cka=0.4, w_pair=0.3,
            )
            loss_jepa = 0.15 * t_dict["loss"]
        else:
            m_hat = None
            t_dict = {"cos": torch.zeros((), device=device), "cka": torch.zeros((), device=device)}
            loss_jepa = torch.zeros((), device=device)
        loss_reg = sigreg(z_t)
        loss_sadl = sadl(h_t, z_t) if sadl is not None else torch.zeros((), device=device)

        # End-to-end FiLM vision tokens + Masked SigLIP + Rectified Flow + optional Cross-View JEPA
        vis_tok = model.encode_live_vision(av_img, wr_img, txt_pool, cnn_fp16=(cnn_fp16 or amp_fp16))
        loss_xview = xview_weight * model.cross_view_jepa_loss(vis_tok) if xview_weight > 0.0 else torch.zeros((), device=device)
        ctx, ctx_mask = model.build_context(vis_tok, txt_seq, txt_mask, st_t, s_t, m_hat)
        cond = z_t + (m_hat if m_hat is not None else 0.0) + (s_t if s_t is not None else 0.0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(amp_fp16 and device.type == "cuda")):
            loss_flow = model.flow_matching_loss(act_chunk, ctx, ctx_mask, cond)

        loss = loss_flow.float() + loss_jepa + loss_reg + loss_sadl + loss_xview
        if not torch.isfinite(loss):
            bad_steps += 1
            print(f"[WARN step {step+1}] non-finite loss ({loss.item()}); skipping ({bad_steps}/5)", flush=True)
            if bad_steps >= 5:
                raise RuntimeError(f"Aborting at step {step+1}: 5 consecutive non-finite losses")
            continue
        bad_steps = 0

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gnorm):
                scaler.step(opt)
                scaler.update()
                ema.update(model)
            else:
                scaler.update()
                print(f"[WARN step {step+1}] non-finite grad norm; skipping step", flush=True)
        else:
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
                "loss_sadl": round(float(loss_sadl.item()), 4),
                "cos": round(float(t_dict["cos"].item()), 3),
                "cka": round(float(t_dict["cka"].item()), 3),
                "z_rank": round(effective_rank(z_t.detach()), 1),
                "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"[step {step+1:5d}/{steps}] flow={rec['loss_flow']:.4f} sadl={rec['loss_sadl']:.4f} "
                f"cos={rec['cos']:.3f} cka={rec['cka']:.3f} z_rank={rec['z_rank']:.1f} ({rec['sec']:.1f}s)",
                flush=True,
            )

    pool_exec.shutdown(wait=False)
    ckpt_path = out_dir / f"saryu_e2e_flow_{mem_type}.pt"
    torch.save({
        "mem_type": mem_type, "suite": suite, "vision_backbone": vision_backbone,
        "img_size": img_size, "n_flow_layers": n_flow_layers,
        "ema_state": ema.shadow.state_dict(),
        "st_mean": st_mean, "st_std": st_std, "ac_mean": ac_mean, "ac_std": ac_std,
        "w_lex": w_lex, "u_act": u_act, "history": history,
    }, ckpt_path)
    print(f"Saved EMA checkpoint to {ckpt_path}", flush=True)

    extractor.to(device).eval()
    siglip.model.to(device).eval()
    ev = eval_e2e_mujoco(
        ema.shadow, extractor, siglip, suite, st_mean, st_std, ac_mean, ac_std, n_ep,
        device=device, hist_stride=hist_stride, replan_every=replan_every,
        flow_steps=flow_steps, use_te=use_te, img_size=img_size, amp_fp16=eval_fp16,
    )
    res = {
        "mem_type": mem_type, "suite": suite, "vision_backbone": vision_backbone,
        "img_size": img_size, "sadl_weight": sadl_weight, "cnn_fp16": cnn_fp16,
        "trainable_m": round(n_train / 1e6, 2),
        "history": history, "eval": ev, "total_sec": round(time.time() - t_all, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print("FINAL E2E FLOW RESULT:", json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()

"""Stage-1 CPU Falsifier: Mini-LIBERO-10 (2D Aliased Multi-Subgoal + Speed + Reversal).

Tests three claims on laptop CPU in ~30-60 seconds before touching Kaggle GPU:
  1. Memoryless vs Saryu-JEPA on strictly aliased 2-subgoal tasks:
     Every episode starts at Center (v=0), visits landmark A, returns to Center and
     pauses 2 ticks (v=0, identical obs & a_prev!), then visits landmark B.
     Arm A (memoryless) cannot distinguish start-at-Center from after-A-at-Center.
     Arm B (Saryu-JEPA) tracks subgoal history in its Householder state s_t.
  2. Causal intervention: zeroing s_t in Arm B collapses it back to Arm A's level.
  3. Zero-shot unseen speed scaling & counterfactual motor reversal via the orthogonal
     tangent-bundle head + time-reversed physical supervision.

Run:
    python robotics/saryu_jepa/mini_libero.py --steps 700 --seed 0
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from robotics.saryu_jepa.losses import SIGReg, effective_rank, tangent_hybrid_loss  # noqa: E402
from robotics.saryu_jepa.model import SaryuJEPA, VectorObsEncoder  # noqa: E402


# 3 colored landmarks + center hub in [-1, 1]^2
LANDMARKS = {
    "red": np.array([-0.70, 0.55], dtype=np.float32),
    "blue": np.array([0.70, 0.55], dtype=np.float32),
    "green": np.array([0.00, -0.70], dtype=np.float32),
}
CENTER = np.array([0.0, 0.0], dtype=np.float32)

# All 6 ordered 2-subgoal tasks (A != B)
TASKS = [
    ("red", "blue"),
    ("blue", "red"),
    ("red", "green"),
    ("green", "red"),
    ("blue", "green"),
    ("green", "blue"),
]


class SyntheticSigLIP:
    """Mimics frozen SigLIP geometry: ~95% static noun/task energy + linear polarity & tempo axes.

    Constructs (W_lex, U_act) via closed-form ridge regression on generic templates
    (identical algebra to `open_solved_jepa/src/dataset.py`), never touching test prompts.
    """

    def __init__(self, text_dim: int = 32, seed: int = 42) -> None:
        self.text_dim = text_dim
        rng = np.random.RandomState(seed)
        # Orthonormal basis: first 3 axes = [pol_0 (forward/reverse), pol_1 (alt), tempo],
        # remaining (text_dim - 3) axes = static object/task noun subspace.
        q, _ = np.linalg.qr(rng.randn(text_dim, text_dim).astype(np.float32))
        self.e_pol0 = q[:, 0]
        self.e_pol1 = q[:, 1]
        self.e_tempo = q[:, 2]
        self.noun_basis = q[:, 3:]  # [D, D-3]

        # Each of the 6 tasks gets a distinct static noun vector (high energy = 1.0)
        self.task_nouns = {}
        for i, task in enumerate(TASKS):
            v = self.noun_basis @ rng.randn(text_dim - 3).astype(np.float32)
            v = v / (np.linalg.norm(v) + 1e-8)
            self.task_nouns[task] = v

        self.w_lex, self.u_act = self._fit_lexical_subspace(rng)

    def encode(
        self,
        task: tuple[str, str],
        polarity: float = 1.0,
        tempo: float = 0.0,
        noise_std: float = 0.0,
        rng: Optional[np.random.RandomState] = None,
    ) -> torch.Tensor:
        """95% noun energy + small (~0.22) polarity & tempo components -> ~0.95+ antonym cosine."""
        vec = (
            1.00 * self.task_nouns[task]
            + (0.22 * polarity) * self.e_pol0
            + (0.22 * tempo) * self.e_tempo
        )
        if noise_std > 0.0 and rng is not None:
            vec = vec + rng.randn(self.text_dim).astype(np.float32) * noise_std
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        return torch.from_numpy(vec.astype(np.float32))

    def _fit_lexical_subspace(self, rng: np.random.RandomState) -> tuple[torch.Tensor, torch.Tensor]:
        """Ridge regression on generic object templates (never seeing the 6 task nouns)."""
        xs, ys = [], []
        for _ in range(12):
            noun = self.noun_basis @ rng.randn(self.text_dim - 3).astype(np.float32)
            noun = noun / (np.linalg.norm(noun) + 1e-8)
            for axis_idx, axis_vec in enumerate([self.e_pol0, self.e_pol1, self.e_tempo]):
                ep = noun + 0.22 * axis_vec
                en = noun - 0.22 * axis_vec
                ep = ep / np.linalg.norm(ep)
                en = en / np.linalg.norm(en)
                yp = np.zeros(3, dtype=np.float32); yp[axis_idx] = 1.0
                yn = np.zeros(3, dtype=np.float32); yn[axis_idx] = -1.0
                y0 = np.zeros(3, dtype=np.float32)
                xs.extend([ep, en, 0.5 * (ep + en)])
                ys.extend([yp, yn, y0])
        X = torch.from_numpy(np.stack(xs, axis=0))
        Y = torch.from_numpy(np.stack(ys, axis=0))
        reg = 1e-3 * torch.eye(self.text_dim)
        w_lex = torch.linalg.solve(X.T @ X + reg, X.T @ Y)  # [D, 3]
        u_act, _, _ = torch.linalg.svd(w_lex, full_matrices=False)  # [D, 3]
        return w_lex, u_act


def make_obs(pos: np.ndarray) -> np.ndarray:
    """8-D observation: [gripper_x, gripper_y, red_xy, blue_xy, green_xy]. NO progress flag!"""
    return np.concatenate(
        [pos, LANDMARKS["red"], LANDMARKS["blue"], LANDMARKS["green"]], axis=0
    ).astype(np.float32)


def generate_demo(
    task: tuple[str, str],
    speed_scale: float = 1.0,
    rng: Optional[np.random.RandomState] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one expert trajectory: Center (pause) -> A -> Center (pause 2 ticks!) -> B.

    Returns (obs [T, 8], actions [T, 2]).
    """
    rng = rng or np.random.RandomState(0)
    a_name, b_name = task
    pA, pB = LANDMARKS[a_name], LANDMARKS[b_name]

    step_size = 0.14 * speed_scale
    pos = CENTER + rng.uniform(-0.02, 0.02, size=(2,)).astype(np.float32)

    obs_list = []
    act_list = []

    def move_to(target: np.ndarray, tol: float = 0.05, max_ticks: int = 24):
        nonlocal pos
        for _ in range(max_ticks):
            diff = target - pos
            dist = float(np.linalg.norm(diff))
            if dist <= tol:
                break
            vel = diff / max(dist, 1e-6) * min(dist, step_size)
            vel = np.clip(vel, -0.30, 0.30).astype(np.float32)
            obs_list.append(make_obs(pos))
            act_list.append(vel)
            pos = np.clip(pos + vel, -1.0, 1.0).astype(np.float32)

    def pause(ticks: int):
        for _ in range(ticks):
            obs_list.append(make_obs(pos))
            act_list.append(np.zeros(2, dtype=np.float32))

    # 1. Start at Center (1 tick pause so a_prev == 0)
    pause(1)
    # 2. Go to landmark A
    move_to(pA)
    # 3. Return to Center
    move_to(CENTER, tol=0.04)
    # 4. Pause 2 ticks at Center so BOTH obs_t AND a_prev_t are 100% aliased with start!
    pause(2)
    # 5. Go to landmark B
    move_to(pB)
    # 6. Hold at B
    pause(2)

    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


@dataclass
class EpisodeBatch:
    obs: torch.Tensor       # [B, T, 8]
    act: torch.Tensor       # [B, T, 2]
    prev_act: torch.Tensor  # [B, T, 2]
    keep: torch.Tensor      # [B, T] bool
    text_emb: torch.Tensor  # [B, D_txt]


def sample_batch(
    siglip: SyntheticSigLIP,
    batch_size: int,
    rng: np.random.RandomState,
    tempo_aug: bool = True,
) -> EpisodeBatch:
    obs_all, act_all, prev_all, lens, txts = [], [], [], [], []
    for _ in range(batch_size):
        task = TASKS[rng.randint(0, len(TASKS))]
        u = rng.rand()
        if (not tempo_aug) or u < 0.60:
            speed, tempo = 1.0, 0.0
        elif u < 0.80:
            speed, tempo = 0.60, -1.0  # "slowly"
        else:
            speed, tempo = 1.45, 1.0   # "quickly"
        obs, act = generate_demo(task, speed_scale=speed, rng=rng)
        prev = np.zeros_like(act)
        prev[1:] = act[:-1]
        obs_all.append(obs)
        act_all.append(act)
        prev_all.append(prev)
        lens.append(len(obs))
        txts.append(siglip.encode(task, polarity=1.0, tempo=tempo))

    max_T = max(lens)
    B = batch_size
    obs_pad = np.zeros((B, max_T, 8), dtype=np.float32)
    act_pad = np.zeros((B, max_T, 2), dtype=np.float32)
    prev_pad = np.zeros((B, max_T, 2), dtype=np.float32)
    keep = np.zeros((B, max_T), dtype=bool)
    for i in range(B):
        L = lens[i]
        obs_pad[i, :L] = obs_all[i]
        obs_pad[i, L:] = obs_all[i][-1]
        act_pad[i, :L] = act_all[i]
        prev_pad[i, :L] = prev_all[i]
        keep[i, :L] = True

    return EpisodeBatch(
        obs=torch.from_numpy(obs_pad),
        act=torch.from_numpy(act_pad),
        prev_act=torch.from_numpy(prev_pad),
        keep=torch.from_numpy(keep),
        text_emb=torch.stack(txts, dim=0),
    )


def train_arm(
    use_memory: bool,
    siglip: SyntheticSigLIP,
    steps: int = 600,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 0,
) -> tuple[SaryuJEPA, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 100)

    encoder = VectorObsEncoder(obs_dim=8, embed_dim=48)
    model = SaryuJEPA(
        encoder=encoder,
        latent_dim=48,
        text_dim=siglip.text_dim,
        action_dim=2,
        use_memory=use_memory,
        mem_dim=48,
        mem_layers=2,
        mem_heads=4,
        mem_chunk=8,
        fiber_rank=8,
        hidden_dim=128,
        n_polarity_axes=2,
        w_lex=siglip.w_lex,
        u_act=siglip.u_act,
    )
    sigreg = SIGReg(num_proj=128, knots=17, weight=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    last_metrics: dict[str, float] = {}
    model.train()

    for step in range(steps):
        # Cosine LR
        progress = step / max(1, steps - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = sample_batch(siglip, batch_size, rng, tempo_aug=True)
        B, T, _ = batch.obs.shape

        h_seq, z_seq = model.encode(batch.obs)  # [B, T, D]

        # Valid transition mask: both t and t+1 are real steps
        valid = batch.keep[:, :-1] & batch.keep[:, 1:]  # [B, T-1]
        z_curr = z_seq[:, :-1][valid]                   # [N, D]
        z_next = z_seq[:, 1:][valid]                    # [N, D]
        a_curr = batch.act[:, :-1][valid]               # [N, 2]
        a_prev = batch.prev_act[:, :-1][valid]          # [N, 2]

        # 1. Forward JEPA dynamics + SIGReg anti-collapse
        z_pred = model.predictor(z_curr, a_curr)
        loss_fwd = (z_pred - z_next).square().mean()
        loss_reg = sigreg(z_seq[batch.keep])

        # 2. Physical local tangent & time-reversed tangent (zero text labels!)
        m_local = z_next - z_curr
        m_rev = z_curr.detach() - z_next.detach()
        a_rev = -a_curr

        # 3. Optional Saryu episode memory over the full sequence (detached z so memory
        #    cannot distort the physical JEPA manifold M_z)
        s_curr = None
        if model.memory is not None:
            s_seq = model.memory(z_seq.detach(), batch.prev_act, keep=batch.keep)
            s_curr = s_seq[:, :-1][valid]

        # 4. Action losses on physical tangent + time-reversed tangent
        #    (actor gets s_curr=None on local/rev physical inversion so reversing m_t works
        #    purely from (z_t, m_t), while tangent_head uses s_curr to choose WHICH subgoal!)
        nll_local, mae_local = model.action_loss(
            z_curr, m_local, a_prev, a_curr,
            s_t=torch.zeros_like(s_curr) if s_curr is not None else None,
        )
        nll_rev, _ = model.action_loss(
            z_next.detach(), m_rev, a_curr, a_rev,
            s_t=torch.zeros_like(s_curr) if s_curr is not None else None,
        )

        # 5. Tangent-bundle language grounding conditioned on (sg(z_t), s_t, e_locus)
        txt_rep = batch.text_emb[:, None, :].expand(B, T - 1, -1)[valid]
        m_hat, v_sem = model.tangent_head(z_curr, txt_rep, s_t=s_curr, detach_state=True)
        t_dict = tangent_hybrid_loss(
            pred_m=m_hat,
            target_dz=m_local.detach(),
            sem_fiber=v_sem,
            w_cos=1.0,
            w_l1=2.0,
            w_norm=1.0,
            w_cka=0.5,
            w_pair=0.5,
        )
        nll_tan, mae_tan = model.action_loss(z_curr.detach(), m_hat, a_prev, a_curr, s_t=s_curr)

        loss = (
            loss_fwd
            + loss_reg
            + 1.0 * nll_local
            + 0.4 * nll_rev
            + 1.0 * t_dict["loss"]
            + 1.0 * nll_tan
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == steps - 1:
            last_metrics = {
                "train_sec": round(time.perf_counter() - t0, 1),
                "loss": float(loss.item()),
                "mae_tan": float(mae_tan.item()),
                "tangent_cos": float(t_dict["cos"].item()),
                "tangent_cka": float(t_dict["cka"].item()),
                "z_eff_rank": round(effective_rank(z_curr), 2),
            }

    return model, last_metrics


@torch.inference_mode()
def eval_closed_loop(
    model: SaryuJEPA,
    siglip: SyntheticSigLIP,
    episodes_per_task: int = 10,
    tempo: float = 0.0,
    zero_memory: bool = False,
    seed: int = 999,
) -> dict[str, float]:
    """Live closed-loop rollout on all 6 aliased 2-subgoal tasks.

    Success requires visiting A -> returning to Center -> visiting B in strict order!
    """
    model.eval()
    rng = np.random.RandomState(seed)
    successes = 0
    stage1_hits = 0
    total = 0
    speeds = []

    for task in TASKS:
        a_name, b_name = task
        pA, pB = LANDMARKS[a_name], LANDMARKS[b_name]
        # Add tiny unseen locus noise when tempo != 0 to test unseen adverb generalization
        e_txt = siglip.encode(
            task, polarity=1.0, tempo=tempo,
            noise_std=0.02 if tempo != 0.0 else 0.0, rng=rng,
        ).unsqueeze(0)

        for _ in range(episodes_per_task):
            pos = CENTER + rng.uniform(-0.02, 0.02, size=(2,)).astype(np.float32)
            a_prev = torch.zeros(1, 2)
            mem_state = model.init_episode(1, device=torch.device("cpu"))

            stage = 0  # 0: need A, 1: need Center, 2: need B, 3: done
            for _ in range(55):
                obs_t = torch.from_numpy(make_obs(pos)).unsqueeze(0)
                act_t, mem_state, _, _ = model.act_step(
                    obs_t, a_prev, e_txt, mem_state=mem_state, zero_memory=zero_memory,
                )
                vel = act_t[0].clamp(-0.30, 0.30).numpy()
                speeds.append(float(np.linalg.norm(vel)))
                pos = np.clip(pos + vel, -1.0, 1.0).astype(np.float32)
                a_prev = torch.from_numpy(vel).unsqueeze(0)

                if stage == 0 and np.linalg.norm(pos - pA) < 0.14:
                    stage = 1
                elif stage == 1 and np.linalg.norm(pos - CENTER) < 0.14:
                    stage = 2
                elif stage == 2 and np.linalg.norm(pos - pB) < 0.14:
                    stage = 3
                    break

            if stage >= 1:
                stage1_hits += 1
            if stage == 3:
                successes += 1
            total += 1

    return {
        "success_rate": successes / total,
        "stage1_rate": stage1_hits / total,
        "mean_speed": float(np.mean(speeds)),
    }


@torch.inference_mode()
def eval_counterfactual_reversal(
    model: SaryuJEPA,
    siglip: SyntheticSigLIP,
    seed: int = 777,
) -> dict[str, float]:
    """Test zero-shot verb polarity flip (polarity +1 -> -1) on identical states."""
    model.eval()
    rng = np.random.RandomState(seed)
    latent_cos_list = []
    action_cos_list = []

    for task in TASKS:
        obs, act = generate_demo(task, speed_scale=1.0, rng=rng)
        # Pick active moving interior ticks
        moving = np.linalg.norm(act, axis=-1) > 0.05
        idxs = np.where(moving)[0]
        obs_t = torch.from_numpy(obs[idxs])
        a_prev = torch.zeros_like(torch.from_numpy(act[idxs]))
        e_pos = siglip.encode(task, polarity=1.0, tempo=0.0).unsqueeze(0).expand(len(idxs), -1)
        e_neg = siglip.encode(task, polarity=-1.0, tempo=0.0).unsqueeze(0).expand(len(idxs), -1)

        _, z_t = model.encode(obs_t)
        s_zero = torch.zeros(len(idxs), model.mem_dim) if model.mem_dim > 0 else None

        m_pos, _ = model.tangent_head(z_t, e_pos, s_t=s_zero, detach_state=True)
        m_neg, _ = model.tangent_head(z_t, e_neg, s_t=s_zero, detach_state=True)
        a_pos, _ = model.actor(z_t, m_pos, a_prev, s_t=s_zero)
        a_neg, _ = model.actor(z_t, m_neg, a_prev, s_t=s_zero)

        latent_cos_list.extend(F.cosine_similarity(m_pos, m_neg, dim=-1).tolist())
        action_cos_list.extend(F.cosine_similarity(a_pos, a_neg, dim=-1).tolist())

    l_cos = np.array(latent_cos_list)
    a_cos = np.array(action_cos_list)
    return {
        "latent_reversal_cos": float(l_cos.mean()),
        "latent_reversal_pct": float((l_cos < 0.0).mean()),
        "action_reversal_cos": float(a_cos.mean()),
        "action_reversal_pct": float((a_cos < 0.0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    siglip = SyntheticSigLIP(text_dim=32, seed=42)
    print("=== Stage-1 CPU Falsifier: Mini-LIBERO-10 (Aliased 2-Subgoal + Speed + Reversal) ===")

    for label, use_mem in [("Arm A (Memoryless Tangent-JEPA)", False), ("Arm B (Saryu-JEPA)", True)]:
        model, tr = train_arm(
            use_memory=use_mem, siglip=siglip,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        )
        n_params = sum(p.numel() for p in model.parameters())
        ev_norm = eval_closed_loop(model, siglip, episodes_per_task=10, tempo=0.0)
        ev_slow = eval_closed_loop(model, siglip, episodes_per_task=5, tempo=-1.2)
        ev_fast = eval_closed_loop(model, siglip, episodes_per_task=5, tempo=1.2)
        rev = eval_counterfactual_reversal(model, siglip)

        print(f"\n[{label}] params={n_params/1e3:.1f}k | train={tr['train_sec']}s "
              f"| tan_cos={tr['tangent_cos']:.3f} | cka={tr['tangent_cka']:.3f} | rank={tr['z_eff_rank']}")
        print(f"  2-Subgoal Full Success : {ev_norm['success_rate']*100:5.1f}%  (Stage-1 hit: {ev_norm['stage1_rate']*100:5.1f}%)")
        print(f"  Unseen Speed Control   : slow={ev_slow['mean_speed']:.3f}  normal={ev_norm['mean_speed']:.3f}  "
              f"fast={ev_fast['mean_speed']:.3f}  (ratio {ev_fast['mean_speed']/max(ev_slow['mean_speed'],1e-6):.2f}x)")
        print(f"  Counterfactual Reversal: latent={rev['latent_reversal_pct']*100:5.1f}% (cos={rev['latent_reversal_cos']:+.3f})  "
              f"action={rev['action_reversal_pct']*100:5.1f}% (cos={rev['action_reversal_cos']:+.3f})")

        if use_mem:
            ev_abl = eval_closed_loop(model, siglip, episodes_per_task=10, tempo=0.0, zero_memory=True)
            print(f"  Intervention (zero s_t): {ev_abl['success_rate']*100:5.1f}%  (causal drop: "
                  f"{(ev_norm['success_rate'] - ev_abl['success_rate'])*100:+.1f} pts)")


if __name__ == "__main__":
    main()

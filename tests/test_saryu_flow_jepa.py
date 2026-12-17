"""Unit tests for Saryu-Flow-JEPA: shapes, flow matching loss/sampling, EMA, and memory."""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from robotics.saryu_jepa.flow_policy import ModelEMA, SaryuFlowJEPA


def test_saryu_flow_jepa_forward_and_sample():
    torch.manual_seed(0)
    B, T_hist, L_txt = 2, 19, 12
    for mem_type in ("saryu", "gru", "none"):
        model = SaryuFlowJEPA(
            vis_dim=64, proprio_dim=8, text_dim=64, action_dim=7, chunk_steps=10,
            d_model=64, n_flow_layers=2, n_heads=4, mem_type=mem_type,
            mem_layers=2, mem_heads=4, mem_chunk=8,
        )
        pooled_hist = torch.randn(B, T_hist, 128)
        prop_hist = torch.randn(B, T_hist, 8)
        aprev_hist = torch.randn(B, T_hist, 7)
        keep = torch.ones(B, T_hist, dtype=torch.bool)
        keep[0, -3:] = False

        z_hist = model.encode_compact(pooled_hist, prop_hist)  # [B, T, 64]
        z_t = z_hist[:, -1]
        s_t = None
        if model.memory is not None:
            s_seq = model.memory(z_hist.detach(), aprev_hist, keep=keep)
            s_t = s_seq[:, -1]

        e_pool = torch.randn(B, 64)
        txt_toks = torch.randn(B, L_txt, 64)
        txt_pad = torch.zeros(B, L_txt, dtype=torch.bool)
        txt_pad[:, -2:] = True

        m_hat, _ = model.tangent_head(z_t, e_pool, s_t=s_t, detach_state=True)
        vis_toks = torch.randn(B, 98, 64)
        ctx, ctx_mask = model.build_context(vis_toks, txt_toks, txt_pad, prop_hist[:, -1], s_t, m_hat)
        cond = z_t + m_hat + (s_t if s_t is not None else 0.0)

        a_tgt = torch.randn(B, 10, 7).clamp(-1.0, 1.0)
        loss = model.flow_matching_loss(a_tgt, ctx, ctx_mask, cond)
        assert torch.isfinite(loss), f"Non-finite flow loss for {mem_type}"

        ema = ModelEMA(model, decay=0.99)
        ema.update(model)

        a_sample = ema.shadow.sample_chunk(ctx, ctx_mask, cond, n_steps=5)
        assert a_sample.shape == (B, 10, 7)
        assert a_sample.min() >= -5.0 and a_sample.max() <= 5.0

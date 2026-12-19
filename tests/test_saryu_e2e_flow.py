"""Unit tests for Stage 5 Saryu-E2E-Flow-JEPA (Dual FiLM-ResNet-18 + Saryu + Flow Matching)."""

from __future__ import annotations

import torch
import torch.nn as nn

from robotics.saryu_jepa.e2e_flow_policy import ModelEMA, SaryuE2EFlowJEPA


def test_saryu_e2e_flow_jepa_all_arms_and_groupnorm():
    torch.manual_seed(0)
    B, T_hist, L_txt = 2, 13, 12
    for mem_type in ("saryu", "gru", "tri_stream", "nested_tri_stream", "none"):
        model = SaryuE2EFlowJEPA(
            hist_vis_dim=64, proprio_dim=8, text_dim=64, action_dim=7, chunk_steps=10,
            d_model=64, n_flow_layers=2, n_heads=4, mem_type=mem_type,
            mem_layers=2, mem_heads=4, mem_chunk=8, pretrained_vision=False,
        )
        # Verify zero BatchNorm2d layers remain (all replaced with GroupNorm)
        for m in model.modules():
            assert not isinstance(m, nn.BatchNorm2d), "BatchNorm2d must be replaced with GroupNorm"

        av_img = torch.rand(B, 3, 128, 128)
        wr_img = torch.rand(B, 3, 128, 128)
        pooled_hist = torch.randn(B, T_hist, 64)
        prop_hist = torch.randn(B, T_hist, 8)
        aprev_hist = torch.randn(B, T_hist, 7)
        keep = torch.ones(B, T_hist, dtype=torch.bool)
        keep[0, -2:] = False

        e_pool = torch.randn(B, 64)
        txt_toks = torch.randn(B, L_txt, 64)
        txt_mask = torch.zeros(B, L_txt, dtype=torch.bool)
        txt_mask[:, -4:] = True

        z_hist = model.encode_compact(pooled_hist, prop_hist)
        z_t = z_hist[:, -1]
        s_t = None
        if model.memory is not None:
            s_seq = model.memory(z_hist.detach(), aprev_hist, keep=keep)
            s_t = s_seq[:, -1]

        vis_tok = model.encode_live_vision(av_img, wr_img, e_pool)
        assert vis_tok.shape == (B, 130, 64)

        m_hat, _ = model.tangent_head(z_t, e_pool, s_t=s_t, detach_state=True)
        ctx, ctx_mask = model.build_context(vis_tok, txt_toks, txt_mask, prop_hist[:, -1], s_t, m_hat)
        cond = z_t + m_hat + (s_t if s_t is not None else 0.0)

        a_tgt = torch.randn(B, 10, 7)
        loss = model.flow_matching_loss(a_tgt, ctx, ctx_mask, cond)
        assert torch.isfinite(loss), f"Non-finite loss for {mem_type}"

        ema = ModelEMA(model, decay=0.99)
        ema.update(model)
        a_sample = ema.shadow.sample_chunk(ctx, ctx_mask, cond, n_steps=5)
        assert a_sample.shape == (B, 10, 7)
        assert torch.isfinite(a_sample).all()


def test_saryu_stage7_resnet34_160_and_sadl():
    """Stage-7 160x160 Dual FiLM-ResNet-34 + Matrix Householder + SADL pre-projector guard."""
    from robotics.saryu_jepa.losses import SADLSupplyDemandLoss

    torch.manual_seed(7)
    B, T_hist, L_txt = 4, 9, 10
    model = SaryuE2EFlowJEPA(
        hist_vis_dim=64, proprio_dim=8, text_dim=64, action_dim=7, chunk_steps=10,
        d_model=64, n_flow_layers=2, n_heads=4, mem_type="matrix_householder",
        mem_layers=2, mem_heads=4, mem_chunk=8, pretrained_vision=False,
        vision_backbone="resnet34", img_size=160,
    )
    for m in model.modules():
        assert not isinstance(m, nn.BatchNorm2d), "BatchNorm2d must be replaced with GroupNorm"

    av_img = torch.rand(B, 3, 160, 160)
    wr_img = torch.rand(B, 3, 160, 160)
    pooled_hist = torch.randn(B, T_hist, 64)
    prop_hist = torch.randn(B, T_hist, 8)
    aprev_hist = torch.randn(B, T_hist, 7)
    keep = torch.ones(B, T_hist, dtype=torch.bool)
    e_pool = torch.randn(B, 64)
    txt_toks = torch.randn(B, L_txt, 64)
    txt_mask = torch.zeros(B, L_txt, dtype=torch.bool)

    h_hist, z_hist = model.encode_compact_with_pre(pooled_hist, prop_hist)
    h_t, z_t = h_hist[:, -1], z_hist[:, -1]
    sadl = SADLSupplyDemandLoss(weight=0.05)
    loss_sadl = sadl(h_t, z_t)
    assert torch.isfinite(loss_sadl)

    s_seq = model.memory(z_hist.detach(), aprev_hist, keep=keep)
    s_t = s_seq[:, -1]
    vis_tok = model.encode_live_vision(av_img, wr_img, e_pool)
    assert vis_tok.shape == (B, 202, 64), f"Expected 202 tokens at 160x160, got {vis_tok.shape}"

    m_hat, _ = model.tangent_head(z_t, e_pool, s_t=s_t, detach_state=True)
    ctx, ctx_mask = model.build_context(vis_tok, txt_toks, txt_mask, prop_hist[:, -1], s_t, m_hat)
    cond = z_t + m_hat + s_t
    loss = model.flow_matching_loss(torch.randn(B, 10, 7), ctx, ctx_mask, cond) + loss_sadl
    assert torch.isfinite(loss)
    loss.backward()


def test_e2e_memory_history_train_eval_parity():
    """Training sample_e2e_batch history cadence (0, stride, 2*stride, ...) must match eval step() bit-for-bit."""
    import numpy as np
    from robotics.saryu_jepa.train_e2e_flow_libero import CachedE2EEpisode, sample_e2e_batch

    torch.manual_seed(11)
    L, hist_stride = 23, 4
    ep = CachedE2EEpisode(
        task_str="pick up the cup",
        av_imgs=np.zeros((L, 3, 16, 16), dtype=np.uint8),
        wr_imgs=np.zeros((L, 3, 16, 16), dtype=np.uint8),
        pooled=np.random.RandomState(0).randn(L, 768).astype(np.float16),
        state=np.random.RandomState(1).randn(L, 8).astype(np.float32),
        actions=np.random.RandomState(2).randn(L, 7).astype(np.float32),
    )
    txt_pool_map = {"pick up the cup": torch.zeros(64)}
    txt_seq_map = {"pick up the cup": torch.zeros(4, 64)}
    txt_mask_map = {"pick up the cup": torch.zeros(4, dtype=torch.bool)}

    batch = sample_e2e_batch(
        [ep], txt_pool_map, txt_seq_map, txt_mask_map,
        batch_size=6, chunk_steps=10, hist_stride=hist_stride, max_hist=100,
        rng=np.random.RandomState(42),
    )
    model = SaryuE2EFlowJEPA(
        hist_vis_dim=768, proprio_dim=8, text_dim=64, action_dim=7, chunk_steps=10,
        d_model=64, n_flow_layers=1, n_heads=4, mem_type="matrix_householder",
        mem_layers=2, mem_heads=4, mem_chunk=8, pretrained_vision=False,
    ).eval()

    with torch.no_grad():
        z_hist = model.encode_compact(batch["pool_hist"].float(), batch["st_hist"].float())
        s_par = model.memory(z_hist, batch["aprev_hist"].float(), keep=batch["keep"])
        b_idx = torch.arange(6)
        s_par_last = s_par[b_idx, batch["last_idx"]]

        # Simulate eval_e2e_mujoco step-by-step on the exact valid prefix for each batch item
        for i in range(6):
            n = int(batch["last_idx"][i].item()) + 1
            st = model.memory.init_state(1, device=z_hist.device)
            for j in range(n):
                s_step, st = model.memory.step(z_hist[i : i + 1, j], batch["aprev_hist"][i : i + 1, j].float(), st)
            err = (s_par_last[i] - s_step[0]).abs().max().item()
            assert err < 1e-4, f"Train vs eval matrix memory mismatch on item {i}: max_err={err}"



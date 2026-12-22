#!/usr/bin/env python3
"""2026 SRAM-Resident Flagship pf-Loop-2 Architecture (n_blocks in {1, 2}, max_loops=8).

Unifies the 2026 hardware-locked SRAM-resident core design with multi-block recurrent depth:
  - PreludeNanoNoDil (dw k=5 + dw k=7 stride-1 + SwiGLUCanon): Direct-ANE k=0 ultra tier
  - FactoredEngramGate (72 -> 64 / C, signed-sqrt scaling + dw k=5 + nGPT lerp)
  - n_blocks x shared GatedAttnCanonBlock (Canon-A/B/C/D + Qwen Gated Attention d_head=64
    + per-block Loop-0 Value Residuals + nGPT hypersphere residual updates)
  - DeltaAttnResMixer over [h0, d1, ..., dk] (Luo et al., arXiv:2605.18855)
  - JevaFactoredHead + Ouro Exit Gate + LinearChainCRF33
  - Stage-2 end-to-end frozen-KV sparse-halting pretraining across k in {0, 1, 2, 4, 6, 8}
  - Optional return_hmix for Stage-3 SpanDecisionRefiner (0.26M)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pf_loop_model import (
    RMSNorm4DUnit,
    JevaFactoredHead,
    LinearChainCRF33,
    l2_unit_norm_4d,
    D_MEM,
    N_SDET,
    D_MEM_TOTAL,
    ENGRAM_SLOTS,
    INV_SQRT8,
)
from pf_loop_nano_model import (
    Canon1D,
    FactoredEngramGate,
    SwiGLUCanon,
    PreludeNanoNoDil,
    GatedAttnCanonBlock,
    DeltaAttnResMixer,
)


class PfLoopV2Core(nn.Module):
    """Exportable (ANE k=0 + Native Metal k=0..8) 2026 SRAM-Resident Flagship Core."""
    def __init__(self, c: int = 384, ff: int = 1024, nheads: int = 6,
                 n_blocks: int = 2, max_loops: int = 8, max_w: int = 256):
        super().__init__()
        assert c % nheads == 0 and (c // nheads) == 64, "d_head must be 64 for exact SIMD/ANE alignment"
        self.c = c
        self.ff = ff
        self.nheads = nheads
        self.n_blocks = n_blocks
        self.max_loops = max_loops

        self.prelude = PreludeNanoNoDil(c, ff)
        self.pre_gate = FactoredEngramGate(c, D_MEM_TOTAL, r=64)
        self.blocks = nn.ModuleList([
            GatedAttnCanonBlock(c, ff, nheads, max_w=max_w)
            for _ in range(n_blocks)
        ])
        self.gate = FactoredEngramGate(c, D_MEM_TOTAL, r=64)
        self.step_shift = nn.Parameter(torch.zeros(max_loops, 1, c, 1, 1))
        self.delta_res = DeltaAttnResMixer(c)
        self.head = JevaFactoredHead(c)

    def _run_one_loop(self, h: torch.Tensor, v0s: list, e_mem: torch.Tensor,
                      vmask: torch.Tensor, amask: torch.Tensor, k_idx: int,
                      active_mask: torch.Tensor = None):
        """Execute one recurrent loop step k_idx.
        When active_mask [B, 1, 1, W] is provided (Stage-2 frozen-KV sparse halting),
        frozen tokens keep their state h unchanged (while still supplying K/V in attention!).
        """
        h_prev = h
        h_in = l2_unit_norm_4d(h + self.step_shift[k_idx]) * vmask
        cur = h_in
        new_v0s = []
        for bi, blk in enumerate(self.blocks):
            cur, v0_b = blk(cur, v0s[bi], vmask, amask)
            new_v0s.append(v0_b)
        cur = self.gate(cur, e_mem, vmask)
        if active_mask is not None:
            # Frozen tokens stay exactly on h_prev (exact frozen-KV sparse halting semantics)
            h_next = h_prev * (1.0 - active_mask) + cur * active_mask
        else:
            h_next = cur
        return h_next, new_v0s

    def forward(self, x: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor,
                amask: torch.Tensor = None, n_loops: int = 4, readout_ks=None,
                drop_k2_prefix: bool = False, drop_k4_prefix: bool = False,
                sparse_halt_tau: float = 0.0, return_hmix: bool = False):
        """
        x:     [B, C, 1, W]
        e_mem: [B, 72, 1, W]
        vmask: [B, 1, 1, W]
        amask: [B, 1, W, W] (unused when n_loops == 0)
        """
        e_mem = e_mem * vmask
        h = l2_unit_norm_4d(x) * vmask
        h = self.prelude(h, vmask)
        h = self.pre_gate(h, e_mem, vmask)

        if n_loops == 0 and readout_ks is None:
            out = self.head(h, vmask)
            return (out, h) if return_hmix else out

        # Never combine prefix depth dropout with frozen-token sparse halting (snaps halted tokens to h0!)
        if sparse_halt_tau > 0.0:
            drop_k2_prefix = False
            drop_k4_prefix = False

        deltas = [h]
        v0s = [None] * self.n_blocks
        outs = {}
        hmix_map = {}

        if readout_ks is not None and 0 in readout_ks:
            outs[0] = self.head(h, vmask)
            if return_hmix:
                hmix_map[0] = h

        active_mask = None
        for k in range(n_loops):
            h_prev = h
            h, v0s = self._run_one_loop(h, v0s, e_mem, vmask, amask, k, active_mask=active_mask)
            deltas.append(h - h_prev)
            step = k + 1

            # Optional sparse halting: wrap exit check in no_grad() to avoid duplicate autograd graph!
            if sparse_halt_tau > 0.0 and step in (1, 2) and step < n_loops:
                with torch.no_grad():
                    hm_cur = self.delta_res(deltas, vmask)
                    _, _, _, z_ex_cur, _ = self.head(hm_cur, vmask)
                    p_ex = torch.sigmoid(z_ex_cur)
                    still_act = (p_ex < sparse_halt_tau).to(h.dtype) * vmask
                    active_mask = still_act if active_mask is None else (active_mask * still_act)

            if readout_ks is not None and step in readout_ks:
                if step == 2 and drop_k2_prefix and len(deltas) >= 3:
                    d_use = [deltas[0], deltas[2]]
                elif step >= 4 and drop_k4_prefix and len(deltas) >= 5:
                    # Drop only early loop deltas (d1, d2), preserving h0 + deeper deltas (d3..dk) for k in {4,6,8}
                    d_use = [deltas[0]] + deltas[3:]
                else:
                    d_use = deltas
                hm = self.delta_res(d_use, vmask)
                outs[step] = self.head(hm, vmask)
                if return_hmix:
                    hmix_map[step] = hm

        if readout_ks is not None:
            res = [outs[k] for k in readout_ks]
            if return_hmix:
                return res, [hmix_map[k] for k in readout_ks]
            return res

        hm = self.delta_res(deltas, vmask)
        out = self.head(hm, vmask)
        return (out, hm) if return_hmix else out


class PfLoopV2TrainModel(nn.Module):
    """Full trainable pf-Loop-2 model with frozen teacher embedding projection + Engram + CRF33."""
    def __init__(self, emb_f32: torch.Tensor, ortho_f32: torch.Tensor,
                 c: int = 384, ff: int = 1024, nheads: int = 6,
                 n_blocks: int = 2, max_loops: int = 8):
        super().__init__()
        e_t = torch.from_numpy(emb_f32) if not isinstance(emb_f32, torch.Tensor) else emb_f32
        e_o = torch.from_numpy(ortho_f32) if not isinstance(ortho_f32, torch.Tensor) else ortho_f32
        self.register_buffer("emb_base", e_t.half())
        self.register_buffer("ortho_base", e_o.half())
        self.emb_proj = nn.Linear(e_t.shape[1], c, bias=False)
        self.ortho_proj = nn.Linear(e_o.shape[1], c, bias=True)
        self.engram = nn.Embedding(ENGRAM_SLOTS, D_MEM)
        nn.init.normal_(self.engram.weight, std=0.02)
        self.core = PfLoopV2Core(c=c, ff=ff, nheads=nheads, n_blocks=n_blocks, max_loops=max_loops)
        self.crf = LinearChainCRF33()

    def build_inputs(self, ids: torch.Tensor, h_idx: torch.Tensor, sdet: torch.Tensor,
                     vmask: torch.Tensor = None):
        """ids [B,W], h_idx [B,8,W], sdet [B,W,8] -> x [B,C,1,W], e_mem [B,72,1,W]."""
        e_t = F.embedding(ids, self.emb_base).to(self.emb_proj.weight.dtype)
        e_o = F.embedding(ids, self.ortho_base).to(self.ortho_proj.weight.dtype)
        x = self.emb_proj(e_t) + self.ortho_proj(e_o)
        x = x.transpose(1, 2).unsqueeze(2)
        # h_idx is [B, 8, W] (heads on dim 1 -> sum(dim=1) * INV_SQRT8!)
        eng_h = self.engram(h_idx)  # [B, 8, W, 64]
        if self.training:
            # 15% per-head dropout + 10% per-token Engram dropout prevents over-reliance on memorized n-grams
            B, H, W, _ = eng_h.shape
            h_keep = (torch.rand((B, H, 1, 1), device=eng_h.device) >= 0.15).to(eng_h.dtype) * (1.0 / 0.85)
            t_keep = (torch.rand((B, 1, W, 1), device=eng_h.device) >= 0.10).to(eng_h.dtype) * (1.0 / 0.90)
            eng_h = eng_h * h_keep * t_keep
        e_eng = eng_h.sum(dim=1) * INV_SQRT8  # [B, W, 64]
        e_mem = torch.cat([e_eng, sdet.to(e_eng.dtype)], dim=-1).transpose(1, 2).unsqueeze(2)  # [B, 72, 1, W]
        if vmask is not None:
            e_mem = e_mem * vmask
        return x, e_mem

    def forward(self, ids: torch.Tensor, h_idx: torch.Tensor, sdet: torch.Tensor,
                vmask: torch.Tensor, amask: torch.Tensor = None, n_loops: int = 4,
                readout_ks=None, depth_dropout: bool = False,
                sparse_halt_tau: float = 0.0, return_hmix: bool = False,
                return_all: bool = False):
        x, e_mem = self.build_inputs(ids, h_idx, sdet, vmask=vmask)
        # Sample dropout booleans OUTSIDE torch.compile'd core to avoid Dynamo graph breaks;
        # guard by n_loops so k=2 doesn't trigger spurious drop_k4 specializations!
        use_dd = bool(depth_dropout and self.training and sparse_halt_tau <= 0.0)
        drop_k2 = bool(use_dd and n_loops >= 2 and torch.rand(1).item() < 0.15)
        drop_k4 = bool(use_dd and n_loops >= 4 and torch.rand(1).item() < 0.25)
        if return_all and readout_ks is None:
            readout_ks = (0,) if n_loops == 0 else tuple(range(1, n_loops + 1))
        return self.core(
            x, e_mem, vmask, amask,
            n_loops=n_loops, readout_ks=readout_ks,
            drop_k2_prefix=drop_k2, drop_k4_prefix=drop_k4,
            sparse_halt_tau=sparse_halt_tau, return_hmix=return_hmix,
        )

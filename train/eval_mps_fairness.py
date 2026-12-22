#!/usr/bin/env python3
"""Option 2 Fairness Benchmark (Batched FP16 PyTorch MPS) + Single-Doc Latency (p50/p95/p99).

Isolates pure architectural speedup from native Metal/ANE/SME2 runtime engineering:
  1. OpenAI privacy-filter (1.5B MoE, 8L, 128E top-4) in batched FP16 PyTorch MPS (bs=32)
  2. pf-Loop-2 (5.52M core, k in {0, 1, 2, 4}) in batched FP16 PyTorch MPS (bs=32)
  Both scored with the exact same 5-gold harness (train/eval_competitors.py) used for
  Horizon, Piiranha, GLiNER, and GLiNER2.
  3. Uncontended single-doc p50/p95/p99 latency for native ./pf across ultra/turbo/fast/strict/deep
     and --no-loop --no-screen (OpenAI 1.5B MoE native SME2).
"""
import argparse
import http.client
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gold_suite import BENCHMARKS, GOLD_DIR, CATS
from eval_all_benchmarks import score_dataset
from eval_competitors import load_eval_sets, finalize_macro
from screener_v2 import load_teacher_embedding, W_WIN
import screener_v4 as sv4
from screener_v4 import build_vocab_tables_v4
from s_det import compute_sdet_for_tokens
from pf_loop_model import LinearChainCRF33, l2_unit_norm_4d, INV_SQRT8
from pf_loop_v2_model import PfLoopV2TrainModel
from file_scope_prefix import PREFIX_TOK, PREFIX_SLOTS


def _u64_to_i64(u: int) -> int:
    return int(np.uint64(u).view(np.int64))


_M1_I64 = _u64_to_i64(sv4.M1)
_M2_I64 = _u64_to_i64(sv4.M2)
_M3_I64 = _u64_to_i64(sv4.M3)
_SEEDS_I64 = [_u64_to_i64(s) for s in sv4.SEEDS]
_SEED_BP_I64 = _u64_to_i64(sv4.SEED_BYTE_POLY)
_SEED_BR_I64 = _u64_to_i64(sv4.SEED_BYTE_R)
_SEED_SH_I64 = _u64_to_i64(sv4.SEED_SHAPE_TRI)
_ENG_MASK_I = int(sv4.ENGRAM_MASK)


@torch.no_grad()
def compute_engram_hashes_mps(ids_t: torch.Tensor, seg_t: torch.Tensor,
                              canon_t: torch.Tensor, pref3_t: torch.Tensor,
                              suff3_t: torch.Tensor, shape_t: torch.Tensor) -> torch.Tensor:
    """100% bit-exact GPU Engram 8-head hashing directly on MPS (eliminates CPU hash + 38MB H2D copy)."""
    ids_c = ids_t.clamp(0, canon_t.shape[0] - 1)
    c0 = canon_t[ids_c]
    p0 = pref3_t[ids_c]
    s0 = suff3_t[ids_c]
    sh0 = shape_t[ids_c]

    def sl(arr, fv, k):
        out = torch.full_like(arr, fv)
        out[:, k:] = torch.where(seg_t[:, k:] == seg_t[:, :-k], arr[:, :-k], out[:, k:])
        return out

    def sr(arr, fv, k):
        out = torch.full_like(arr, fv)
        out[:, :-k] = torch.where(seg_t[:, :-k] == seg_t[:, k:], arr[:, k:], out[:, :-k])
        return out

    cm1 = sl(c0, int(sv4.BOS_CANON), 1); cm2 = sl(c0, int(sv4.BOS_CANON), 2)
    cp1 = sr(c0, int(sv4.EOS_CANON), 1); cp2 = sr(c0, int(sv4.EOS_CANON), 2)
    sm1 = sl(s0, int(sv4.BOS_BYTE), 1);  pp1 = sr(p0, int(sv4.EOS_BYTE), 1)
    shm1 = sl(sh0, int(sv4.BOS_SHAPE), 1); shp1 = sr(sh0, int(sv4.EOS_SHAPE), 1)

    s30, s31 = 0x3FFFFFFFF, 0x1FFFFFFFF

    def mix2(seed_i, a, b):
        h = seed_i ^ (a * _M1_I64) ^ (b * _M2_I64)
        h = (h ^ ((h >> 30) & s30)) * _M3_I64
        return ((h ^ ((h >> 31) & s31)) & _ENG_MASK_I).to(torch.int32)

    def mix3(seed_i, a, b, c):
        h = seed_i ^ (a * _M1_I64) ^ (b * _M2_I64) ^ (c * _M3_I64)
        h = (h ^ ((h >> 30) & s30)) * _M2_I64
        return ((h ^ ((h >> 31) & s31)) & _ENG_MASK_I).to(torch.int32)

    hb_l = _SEED_BP_I64 ^ (sm1 * _M1_I64) ^ (p0 * _M2_I64) ^ (s0 * _M3_I64)
    hb_r = _SEED_BR_I64 ^ (s0 * _M1_I64) ^ (pp1 * _M2_I64)
    hb = hb_l ^ hb_r
    hb = (hb ^ ((hb >> 30) & s30)) * _M2_I64
    h6 = ((hb ^ ((hb >> 31) & s31)) & _ENG_MASK_I).to(torch.int32)

    return torch.stack([
        mix2(_SEEDS_I64[0], cm1, c0), mix2(_SEEDS_I64[1], c0, cp1),
        mix3(_SEEDS_I64[2], cm2, cm1, c0), mix3(_SEEDS_I64[3], cm1, c0, cp1),
        mix3(_SEEDS_I64[4], c0, cp1, cp2), mix2(_SEEDS_I64[5], cm1, cp1),
        h6, mix3(_SEED_SH_I64, shm1, sh0, shp1),
    ], dim=1)


class PfLoopV2MPSFast(nn.Module):
    """Exact zero-retraining inference-optimized pure-PyTorch MPS wrapper for PfLoopV2Core:
      - Pre-folds all 3+5k already-unit-norm RMSNorms (Prelude.n1/n2, PreGate.nh, Block.n1/n2, Gate.nh)
      - Pre-folds +1.0 identity into Canon-A/B/C/D and gate.dw center taps + pre-clamps scalars
      - Pre-scales Q/K by 1/sqrt(30) and hoists (alibi + am) outside loop + in-place tanh/mul/add
      - Hoists loop-invariant FactoredEngramGate K/V projections outside for k
      - Zero-5D in-place DeltaAttnResMixer + optional want_exit to skip unread Ouro exit gate
    """

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
        self.c = core.c
        self.ff = core.ff
        self.nh = core.nheads
        self.dh = core.c // core.nheads
        self.n_blocks = core.n_blocks
        self.q_scale = (1.0 / math.sqrt(self.dh)) / math.sqrt(30.0)
        self.k_scale = 1.0 / math.sqrt(30.0)

        with torch.no_grad():
            def _fold_dw(conv: nn.Conv2d, norm_w: torch.Tensor = None, add_id: bool = False):
                w = conv.weight.float().clone()  # [C, 1, 1, K]
                K = w.shape[-1]
                if add_id:
                    w[:, 0, 0, K // 2] += 1.0
                if norm_w is not None:
                    w *= norm_w.float().view(-1, 1, 1, 1)
                conv.weight.copy_(w.to(conv.weight.dtype))

            def _fold_pw_in(conv: nn.Conv2d, norm_w: torch.Tensor):
                w = conv.weight.float().clone()  # [Out, In, 1, 1]
                w *= norm_w.float().view(1, -1, 1, 1)
                conv.weight.copy_(w.to(conv.weight.dtype))

            pre = core.prelude
            _fold_dw(pre.dw1, pre.n1.weight, add_id=False)
            _fold_dw(pre.dw2, pre.n1.weight, add_id=False)
            _fold_dw(pre.ffn.canon_c.dw, pre.n2.weight, add_id=True)
            _fold_dw(pre.ffn.canon_d, None, add_id=True)
            self.pre_a1 = pre.a1.detach().clamp(0.01, 0.50).half().to("mps")
            self.pre_a2 = pre.a2.detach().clamp(0.01, 0.50).half().to("mps")

            pg = core.pre_gate
            _fold_pw_in(pg.wq, pg.nh.weight)
            _fold_dw(pg.dw, None, add_id=True)
            self.pg_a = pg.alpha.detach().clamp(0.01, 0.50).half().to("mps")

            gt = core.gate
            _fold_pw_in(gt.wq, gt.nh.weight)
            _fold_dw(gt.dw, None, add_id=True)
            self.gt_a = gt.alpha.detach().clamp(0.01, 0.50).half().to("mps")

            self.blk_a1, self.blk_a2, self.blk_vb = [], [], []
            for blk in core.blocks:
                _fold_dw(blk.canon_a.dw, blk.n1.weight, add_id=True)
                _fold_dw(blk.canon_b, None, add_id=True)
                _fold_dw(blk.ffn.canon_c.dw, blk.n2.weight, add_id=True)
                _fold_dw(blk.ffn.canon_d, None, add_id=True)
                self.blk_a1.append(blk.a1.detach().clamp(0.01, 0.50).half().to("mps"))
                self.blk_a2.append(blk.a2.detach().clamp(0.01, 0.50).half().to("mps"))
                self.blk_vb.append(blk.v_res_beta.detach().clamp(0.0, 0.5).half().to("mps"))

            self.alibi_f16 = core.blocks[0].alibi.detach().half().to("mps")
            self.step_shift = core.step_shift.detach().half().to("mps")

    @staticmethod
    def _swiglu_folded(ffn, x: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
        x = ffn.canon_c.dw(x) * vm
        u, v = torch.split(ffn.w12(x), ffn.ff, dim=1)
        u = ffn.canon_d(u) * vm
        return ffn.wo(F.silu(u) * v)

    @staticmethod
    def _gate_with_kv(gate_mod, h: torch.Tensor, k_mem: torch.Tensor, v_mem: torch.Tensor,
                      alpha: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
        dot = (gate_mod.wq(h) * k_mem).sum(dim=1, keepdim=True) * gate_mod.inv_sqrtr
        g = torch.sigmoid(torch.sign(dot) * torch.sqrt(torch.abs(dot) + 1e-5))
        v = gate_mod.dw(v_mem * g)
        return l2_unit_norm_4d(h + alpha * (l2_unit_norm_4d(v) - h)) * vm

    def _head_fast(self, h: torch.Tensor, vm: torch.Tensor, want_exit: bool = False):
        hd = self.core.head
        ctx = hd.pw(F.silu(hd.dw(h)))
        u = hd.norm(h + ctx) * vm
        z_null = 30.0 * torch.tanh(hd.null_head(u) / 30.0)
        z_cond = 30.0 * torch.tanh(hd.cond_head(u) / 30.0)
        abs_zn = z_null.abs()
        l1p = torch.log1p(torch.exp(-abs_zn))
        lp_o = (-z_null).clamp(max=0.0) - l1p
        lp_pii = z_null.clamp(max=0.0) - l1p
        lp_c = F.log_softmax(z_cond.float(), dim=1).to(u.dtype)
        lp33 = torch.cat([lp_o, lp_pii + lp_c], dim=1) * vm
        if not want_exit:
            return lp33, z_null, None
        pc = torch.exp(lp_c)
        max_pc = pc.max(dim=1, keepdim=True).values
        ent_c = -(pc * lp_c.clamp(min=-9.21034)).sum(dim=1, keepdim=True)
        ez = torch.cat([u, z_null * 0.1, torch.sigmoid(z_null), max_pc, ent_c], dim=1)
        eu = F.silu(hd.exit_p1(ez)) * vm
        eu = eu + F.silu(hd.exit_dw(eu))
        z_exit = 15.0 * torch.tanh(hd.exit_out(eu) / 15.0)
        return lp33, z_null, z_exit

    def _delta_res_inplace(self, deltas: list, vm: torch.Tensor) -> torch.Tensor:
        dr = self.core.delta_res
        sc = torch.cat([dr.q(d) for d in deltas], dim=1)  # [B, K, 1, W]
        w = torch.softmax(sc.float(), dim=1).to(deltas[0].dtype)
        mixed = deltas[0] * w[:, 0:1]
        for i in range(1, len(deltas)):
            mixed.addcmul_(deltas[i], w[:, i:i + 1])
        return l2_unit_norm_4d(mixed) * vm

    @torch.no_grad()
    def run_k0_body(self, x_unit: torch.Tensor, e_mem: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
        pre = self.core.prelude
        p = pre.pw(F.silu(pre.dw1(x_unit)) + F.silu(pre.dw2(x_unit)))
        h = l2_unit_norm_4d(x_unit + self.pre_a1 * (l2_unit_norm_4d(p) - x_unit)) * vm
        f = self._swiglu_folded(pre.ffn, h, vm)
        h = l2_unit_norm_4d(h + self.pre_a2 * (l2_unit_norm_4d(f) - h)) * vm
        pg = self.core.pre_gate
        mn = pg.nm(e_mem) * vm
        return self._gate_with_kv(pg, h, pg.wk(mn), pg.wv(mn), self.pg_a, vm)

    @torch.no_grad()
    def run_loops(self, h: torch.Tensor, deltas: list, v0s: list,
                  k_mem: torch.Tensor, v_mem: torch.Tensor,
                  vm: torch.Tensor, attn_bias: torch.Tensor,
                  k_start: int, k_end: int, want_exit: bool = False):
        B, _, _, W = h.shape
        gt = self.core.gate
        for k in range(k_start, k_end):
            h_prev = h
            cur = l2_unit_norm_4d(h + self.step_shift[k]) * vm
            for bi, blk in enumerate(self.core.blocks):
                x = blk.canon_a.dw(cur) * vm
                qkvg = blk.wqkvg(x)
                qkv = blk.canon_b(qkvg[:, :3 * self.c]) * vm
                gate = torch.sigmoid(qkvg[:, 3 * self.c:])
                q, kk, vv = torch.split(qkv, self.c, dim=1)
                q = q.view(B, self.nh, self.dh, W)
                kk = kk.view(B, self.nh, self.dh, W)
                vv = vv.view(B, self.nh, self.dh, W)
                q = q * torch.rsqrt((q * q).mean(dim=2, keepdim=True) + 1e-5)
                kk = kk * torch.rsqrt((kk * kk).mean(dim=2, keepdim=True) + 1e-5)
                vv = vv * torch.rsqrt((vv * vv).mean(dim=2, keepdim=True) + 1e-5)
                if v0s[bi] is not None:
                    vb = self.blk_vb[bi]
                    vv = (1.0 - vb) * vv + vb * v0s[bi]
                else:
                    v0s[bi] = vv
                # Pre-scale Q & K by 1/sqrt(30) (4x smaller than 50MB sc!) + in-place tanh/mul/add
                sc = torch.matmul((q * self.q_scale).transpose(-2, -1), kk * self.k_scale)
                sc.tanh_().mul_(30.0).add_(attn_bias)
                aw = torch.softmax(sc.float(), dim=-1).to(q.dtype)
                ao = torch.matmul(vv, aw.transpose(-2, -1)).reshape(B, self.c, 1, W) * gate
                y = blk.wo(ao)
                cur = l2_unit_norm_4d(cur + self.blk_a1[bi] * (l2_unit_norm_4d(y) - cur)) * vm
                f = self._swiglu_folded(blk.ffn, cur, vm)
                cur = l2_unit_norm_4d(cur + self.blk_a2[bi] * (l2_unit_norm_4d(f) - cur)) * vm
            h = self._gate_with_kv(gt, cur, k_mem, v_mem, self.gt_a, vm)
            deltas.append(h - h_prev)
        hm = self._delta_res_inplace(deltas, vm)
        lp33, z_null, z_exit = self._head_fast(hm, vm, want_exit=want_exit)
        return h, lp33, z_null, z_exit


def trim_secret_delims(text_bytes: bytes, spans: list) -> list:
    """Exact port of pf.c:2974-2990 secret BPE delimiter trimming (o200k_base glued quotes/equals)."""
    LEAD = b'=:"\'`'
    TRAIL = b'"\'`,;'
    out = []
    for sp in spans:
        if sp["label"] != "secret":
            out.append(sp)
            continue
        s, e = sp["start"], sp["end"]
        while s < e and text_bytes[s:s + 1] in LEAD:
            s += 1
        while e > s and text_bytes[e - 1:e] in TRAIL:
            e -= 1
        if e > s:
            out.append({"start": s, "end": e, "label": "secret"})
    return out


def pack_windows_ffd(docs, W: int = 256, stride: int = 208, gap_tok: int = 5):
    """First-Fit Decreasing (FFD) bin packing with 16-slot File-Scope Header Prefix (exact match to pf.c)."""
    raw_segs = []
    for d_i, (ids, sdet) in enumerate(docs):
        T = len(ids)
        if T == 0:
            continue
        has_pfx = T > W
        off = 0
        while off < T:
            use_pfx = (off > 0 and has_pfx)
            slot_pfx = PREFIX_SLOTS if use_pfx else 0
            cap = W - slot_pfx
            L = min(cap, T - off)
            if off > 0 and off + cap >= T:
                off = max(0, T - cap)
                L = T - off
            raw_segs.append((slot_pfx + L, use_pfx, d_i, off, L))
            if off + L >= T:
                break
            off += min(stride, max(cap - 32, 1))

    raw_segs.sort(key=lambda x: (-x[0], x[2], x[3]))
    bins_pos, bins_sid, bins_items = [], [], []
    rem_buckets = [[] for _ in range(W + 1)]
    for total_span, use_pfx, d_i, off, L in raw_segs:
        need = gap_tok + total_span
        chosen = -1
        for r in range(need, W + 1):
            if rem_buckets[r]:
                chosen = rem_buckets[r].pop()
                break
        if chosen < 0:
            chosen = len(bins_pos)
            bins_pos.append(0)
            bins_sid.append(1)
            bins_items.append([])
            pos = 0
        else:
            pos = bins_pos[chosen] + gap_tok
        sid = bins_sid[chosen]
        bins_items[chosen].append((pos, use_pfx, d_i, off, L, sid))
        new_pos = pos + total_span
        bins_pos[chosen] = new_pos
        bins_sid[chosen] = sid + 1
        rem = W - new_pos
        if rem >= gap_tok + 1:
            rem_buckets[rem].append(chosen)

    NW = len(bins_pos)
    ids_arr = np.zeros((NW, W), dtype=np.int32)
    sd_arr = np.zeros((NW, W, 8), dtype=np.uint8)
    seg_arr = np.zeros((NW, W), dtype=np.int32)
    segs = []
    for wi, items in enumerate(bins_items):
        for pos, use_pfx, d_i, off, L, sid in items:
            ids, sdet = docs[d_i]
            if use_pfx:
                P = min(PREFIX_TOK, len(ids))
                ids_arr[wi, pos:pos + P] = ids[:P]
                sd_arr[wi, pos:pos + P] = sdet[:P]
                seg_arr[wi, pos:pos + P] = sid
                pos += PREFIX_SLOTS
            st, en = pos, pos + L
            ids_arr[wi, st:en] = ids[off:off + L]
            sd_arr[wi, st:en] = sdet[off:off + L]
            seg_arr[wi, st:en] = sid
            segs.append((wi, st, en, d_i, off))
    return ids_arr, seg_arr, sd_arr, segs


@torch.no_grad()
def viterbi_window_mps(lp_f16: torch.Tensor, seg_t: torch.Tensor,
                       trans: torch.Tensor, start: torch.Tensor, end: torch.Tensor,
                       all_o_margin: float = 12.0) -> np.ndarray:
    """Zero-roundtrip segment-isolated exact 33-state BIOES Viterbi directly on MPS GPU.
    - Provably exact all-O fast-skip before Viterbi (zero work on guaranteed clean windows!)
    - Contiguous time-major [W, M, 33] layout for fast MPS step indexing
    Returns int8 [NW, W] tag paths on CPU."""
    NW, W, C = lp_f16.shape
    em_all = lp_f16.float()
    vm_all = seg_t > 0
    # Provably exact all-O window check: if max_{t,c>0} (em[t,c] - em[t,0]) + margin < 0 -> global argmax is all-O!
    non_o_diff = (em_all[:, :, 1:].max(dim=-1).values - em_all[:, :, 0]).masked_fill(~vm_all, -1e9)
    need_vit = (non_o_diff.max(dim=1).values + all_o_margin) >= 0.0
    act_idx = torch.nonzero(need_vit, as_tuple=False).squeeze(-1)
    M = int(act_idx.shape[0])
    if M == 0:
        return np.zeros((NW, W), dtype=np.int8)

    em = em_all[act_idx].transpose(0, 1).contiguous()  # [W, M, 33]
    seg_a = seg_t[act_idx]                             # [M, W]
    is_start = ((seg_a[:, 1:] > 0) & (seg_a[:, 1:] != seg_a[:, :-1])).transpose(0, 1).contiguous()
    is_end = ((seg_a[:, :-1] > 0) & (seg_a[:, 1:] != seg_a[:, :-1])).transpose(0, 1).contiguous()
    trans_u = trans.unsqueeze(0)
    start_u = start.unsqueeze(0)
    end_u = end.unsqueeze(0)
    dp = start_u + em[0]
    bp = torch.empty((W, M, C), dtype=torch.int8, device=lp_f16.device)
    end_argmax = torch.zeros((W, M), dtype=torch.int8, device=lp_f16.device)
    for t in range(1, W):
        ea = (dp + end_u).argmax(dim=1).to(torch.int8)
        end_argmax[t - 1] = torch.where(is_end[t - 1], ea, end_argmax[t - 1])
        best_sc, best_i = (dp.unsqueeze(2) + trans_u).max(dim=1)
        dp = torch.where(is_start[t - 1].unsqueeze(1), start_u + em[t], best_sc + em[t])
        bp[t] = best_i.to(torch.int8)
    ea_last = (dp + end_u).argmax(dim=1).to(torch.int8)
    end_argmax[W - 1] = torch.where(seg_a[:, W - 1] > 0, ea_last, end_argmax[W - 1])

    paths_t = torch.empty((W, M), dtype=torch.int8, device=lp_f16.device)
    cur = end_argmax[W - 1].long()
    paths_t[W - 1] = cur.to(torch.int8)
    b_idx = torch.arange(M, device=lp_f16.device)
    for t in range(W - 1, 0, -1):
        prev = bp[t, b_idx, cur].long()
        cur = torch.where(is_end[t - 1], end_argmax[t - 1].long(), prev)
        paths_t[t - 1] = cur.to(torch.int8)

    if M == NW:
        return paths_t.transpose(0, 1).contiguous().cpu().numpy()
    out = np.zeros((NW, W), dtype=np.int8)
    out[act_idx.cpu().numpy()] = paths_t.transpose(0, 1).contiguous().cpu().numpy()
    return out


@torch.no_grad()
def viterbi_batch_mps(lp: torch.Tensor, lens: list,
                      trans: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> np.ndarray:
    """Zero-roundtrip batched exact 33-state BIOES Viterbi on MPS GPU for variable-length docs [B, T, 33]."""
    B, T, C = lp.shape
    em = lp.float()
    trans_u = trans.unsqueeze(0)
    end_u = end.unsqueeze(0)
    dp = start.unsqueeze(0) + em[:, 0]
    bp = torch.empty((T, B, C), dtype=torch.int8, device=lp.device)
    lens_t = torch.tensor(lens, dtype=torch.int32, device=lp.device).unsqueeze(1)
    end_dp = torch.where(lens_t == 1, dp + end_u, torch.zeros_like(dp))
    for t in range(1, T):
        best_sc, best_i = (dp.unsqueeze(2) + trans_u).max(dim=1)
        dp = best_sc + em[:, t]
        bp[t] = best_i.to(torch.int8)
        end_dp = torch.where(lens_t == (t + 1), dp + end_u, end_dp)
    last = end_dp.argmax(dim=1)
    paths = torch.empty((B, T), dtype=torch.int8, device=lp.device)
    cur = last.clone()
    b_idx = torch.arange(B, device=lp.device)
    lens_1d = lens_t.squeeze(1)
    for t in range(T - 1, -1, -1):
        cur = torch.where(lens_1d - 1 == t, last, cur)
        paths[:, t] = cur.to(torch.int8)
        if t > 0:
            cur = bp[t, b_idx, cur].long()
    return paths.cpu().numpy()


def decode_bioes_argmax(labels: np.ndarray, tok_spans: list):
    """Exact BIOES span decoder with sparse nonzero fast-path (10-20x faster on clean/sparse docs)."""
    nz = np.flatnonzero(labels)
    if nz.size == 0:
        return []
    spans = []
    cur_cat = -1
    cur_s = 0
    cur_e = 0
    prev_i = -2
    for i in nz.tolist():
        if cur_cat >= 0 and i != prev_i + 1:
            spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
            cur_cat = -1
        lab = int(labels[i])
        cat = (lab - 1) // 4
        tag = (lab - 1) % 4  # 0=B, 1=I, 2=E, 3=S
        bs, be = tok_spans[i]
        if tag == 3:  # S
            if cur_cat >= 0:
                spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
                cur_cat = -1
            spans.append({"start": bs, "end": be, "label": CATS[cat]})
        elif tag == 0:  # B
            if cur_cat >= 0:
                spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
            cur_cat = cat
            cur_s = bs
            cur_e = be
        elif tag == 1:  # I
            if cur_cat == cat:
                cur_e = be
            else:
                if cur_cat >= 0:
                    spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
                cur_cat = cat
                cur_s = bs
                cur_e = be
        elif tag == 2:  # E
            if cur_cat == cat:
                cur_e = be
                spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
                cur_cat = -1
            else:
                if cur_cat >= 0:
                    spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
                spans.append({"start": bs, "end": be, "label": CATS[cat]})
                cur_cat = -1
        prev_i = i
    if cur_cat >= 0:
        spans.append({"start": cur_s, "end": cur_e, "label": CATS[cur_cat]})
    return spans


class OpenAIPrivacyFilterMPS(nn.Module):
    """Exact PyTorch FP16 MPS implementation of openai/privacy-filter (8L, 128E top-4, 1.5B MoE)."""

    def __init__(self, st_path: str = "model/model.safetensors", device: str = "mps", dtype=torch.float16):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.D = 640
        self.NL = 8
        self.NH = 14
        self.NKV = 2
        self.HD = 64
        self.NE = 128
        self.TOPK = 4
        self.FF = 640
        self.BAND = 128

        with safe_open(st_path, framework="pt", device="cpu") as f:
            self.emb = f.get_tensor("embedding.weight").to(self.device, dtype=dtype)
            self.fnorm = f.get_tensor("norm.scale").to(self.device, dtype=dtype)
            self.unemb = f.get_tensor("unembedding.weight").to(self.device, dtype=dtype)
            self.layers = []
            for l in range(self.NL):
                p = f"block.{l}."
                self.layers.append({
                    "an": f.get_tensor(p + "attn.norm.scale").to(self.device, dtype=dtype),
                    "qkv_w": f.get_tensor(p + "attn.qkv.weight").to(self.device, dtype=dtype),
                    "qkv_b": f.get_tensor(p + "attn.qkv.bias").to(self.device, dtype=dtype),
                    "sinks": (f.get_tensor(p + "attn.sinks").float() * math.log(2.0)).to(self.device),
                    "ao_w": f.get_tensor(p + "attn.out.weight").to(self.device, dtype=dtype),
                    "ao_b": f.get_tensor(p + "attn.out.bias").to(self.device, dtype=dtype),
                    "mn": f.get_tensor(p + "mlp.norm.scale").to(self.device, dtype=dtype),
                    "gw": f.get_tensor(p + "mlp.gate.weight").to(self.device, dtype=dtype),
                    "gb": f.get_tensor(p + "mlp.gate.bias").to(self.device, dtype=dtype),
                    "w1": f.get_tensor(p + "mlp.swiglu.weight").to(self.device, dtype=dtype),
                    "b1": f.get_tensor(p + "mlp.swiglu.bias").to(self.device, dtype=dtype),
                    "w2": f.get_tensor(p + "mlp.out.weight").to(self.device, dtype=dtype),
                    "b2": f.get_tensor(p + "mlp.out.bias").to(self.device, dtype=dtype),
                })

        # Precompute YaRN RoPE up to max_len=2048
        max_len = 2048
        conc = 0.1 * math.log(32.0) + 1.0
        d_half = self.HD / 2.0
        low = d_half * math.log(4096.0 / (32.0 * 2.0 * math.pi)) / math.log(150000.0)
        high = d_half * math.log(4096.0 / (1.0 * 2.0 * math.pi)) / math.log(150000.0)
        inv = np.zeros(self.HD // 2, dtype=np.float64)
        for i in range(self.HD // 2):
            freq = 150000.0 ** ((2.0 * i) / self.HD)
            interp = 1.0 / (32.0 * freq)
            extrap = 1.0 / freq
            ramp = (i - low) / (high - low)
            mask = 1.0 - min(max(ramp, 0.0), 1.0)
            inv[i] = interp * (1.0 - mask) + extrap * mask
        pos = np.arange(max_len, dtype=np.float64)[:, None]
        ang = pos * inv[None, :]
        self.rc = torch.from_numpy((np.cos(ang) * conc).astype(np.float32)).to(self.device, dtype=dtype)
        self.rs = torch.from_numpy((np.sin(ang) * conc).astype(np.float32)).to(self.device, dtype=dtype)

    @staticmethod
    def _rms_norm(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        return (xf * r).to(x.dtype) * scale

    def _apply_rope(self, t: torch.Tensor, rc: torch.Tensor, rs: torch.Tensor) -> torch.Tensor:
        # t: [B, T, H, 64], rc/rs: [1, T, 1, 32]
        x1 = t[..., 0::2]
        x2 = t[..., 1::2]
        y1 = x1 * rc - x2 * rs
        y2 = x2 * rc + x1 * rs
        return torch.stack((y1, y2), dim=-1).flatten(-2)

    @torch.no_grad()
    def forward_batch(self, ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """ids: [B, T] int64, pad_mask: [B, T] bool (True = valid)."""
        B, T = ids.shape
        x = F.embedding(ids, self.emb)  # [B, T, D]
        rc = self.rc[:T][None, :, None, :]
        rs = self.rs[:T][None, :, None, :]
        scale = 1.0 / math.sqrt(self.HD)

        # Banded + padding attention mask: [B, 1, T, T]
        idx = torch.arange(T, device=self.device)
        band = (idx[:, None] - idx[None, :]).abs() <= self.BAND  # [T, T]
        valid = band[None, None, :, :] & pad_mask[:, None, None, :]  # [B, 1, T, T]

        for ly in self.layers:
            # 1. Attention
            h = self._rms_norm(x, ly["an"])
            qkv = F.linear(h, ly["qkv_w"], ly["qkv_b"])
            q, k, v = torch.split(qkv, [self.NH * self.HD, self.NKV * self.HD, self.NKV * self.HD], dim=-1)
            q = self._apply_rope(q.view(B, T, self.NH, self.HD), rc, rs).transpose(1, 2)  # [B, NH, T, HD]
            k = self._apply_rope(k.view(B, T, self.NKV, self.HD), rc, rs).transpose(1, 2)
            v = v.view(B, T, self.NKV, self.HD).transpose(1, 2)
            k = k.repeat_interleave(self.NH // self.NKV, dim=1)
            v = v.repeat_interleave(self.NH // self.NKV, dim=1)

            scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale  # [B, NH, T, T]
            scores = scores.masked_fill(~valid, -1e9)
            # Attention sinks (append virtual sink logit per head, drop weight after softmax)
            sink_col = ly["sinks"][None, :, None, None].expand(B, self.NH, T, 1)
            probs = F.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1].to(self.dtype)
            ao = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, self.NH * self.HD)
            x = x + F.linear(ao, ly["ao_w"], ly["ao_b"])

            # 2. Sparse MoE (top-4 of 128 experts, dispatch only valid tokens)
            h = self._rms_norm(x, ly["mn"])
            flat_mask = pad_mask.view(-1)
            h_flat = h.view(-1, self.D)
            valid_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
            hv = h_flat[valid_idx]  # [N, D]
            N = hv.shape[0]
            g_logits = F.linear(hv, ly["gw"], ly["gb"]).float()  # [N, 128]
            top_v, top_e = torch.topk(g_logits, self.TOPK, dim=-1)
            top_w = F.softmax(top_v, dim=-1).to(self.dtype)  # [N, 4]

            # Group by expert for batched GEMM
            flat_e = top_e.reshape(-1)
            flat_tok = torch.arange(N, device=self.device).unsqueeze(1).expand(N, self.TOPK).reshape(-1)
            flat_w = top_w.reshape(-1, 1)
            order = torch.argsort(flat_e)
            se = flat_e[order]
            st = flat_tok[order]
            sw = flat_w[order]
            # Find unique experts present in this batch
            uniq_e, counts = torch.unique_consecutive(se, return_counts=True)
            moe_out = torch.zeros((N, self.D), device=self.device, dtype=self.dtype)
            hv_s = hv[st]
            w1_all, b1_all, w2_all, b2_all = ly["w1"], ly["b1"], ly["w2"], ly["b2"]
            off = 0
            for e_id, cnt in zip(uniq_e.tolist(), counts.tolist()):
                xi = hv_s[off:off + cnt]  # [cnt, D]
                h1 = torch.matmul(xi, w1_all[e_id]) + b1_all[e_id]
                glu = h1[:, :self.FF].clamp(max=7.0)
                lin = h1[:, self.FF:].clamp(-7.0, 7.0)
                act = (glu * torch.sigmoid(1.702 * glu.float()).to(self.dtype)) * (lin + 1.0)
                yi = (torch.matmul(act, w2_all[e_id]) + b2_all[e_id]) * sw[off:off + cnt]
                moe_out.index_add_(0, st[off:off + cnt], yi)
                off += cnt
            x_flat = x.view(-1, self.D)
            x_flat[valid_idx] = x_flat[valid_idx] + moe_out
            x = x_flat.view(B, T, self.D)

        h = self._rms_norm(x, self.fnorm)
        logits = F.linear(h, self.unemb)  # [B, T, 33]
        return logits


def tokenize_with_byte_spans(enc, texts):
    all_ids, all_spans = [], []
    for txt in texts:
        ids = enc.encode(txt, disallowed_special=())
        spans = []
        pos = 0
        for tid in ids:
            bl = len(enc.decode_single_token_bytes(tid))
            spans.append((pos, pos + bl))
            pos += bl
        all_ids.append(ids)
        all_spans.append(spans)
    return all_ids, all_spans


def eval_openai_mps(sets, batch_size: int = 32):
    enc = tiktoken.get_encoding("o200k_base")
    print(f"\n[Option 2 Fairness] Loading OpenAI privacy-filter (1.5B MoE) on MPS FP16 (bs={batch_size})...", flush=True)
    mdl = OpenAIPrivacyFilterMPS("model/model.safetensors", device="mps", dtype=torch.float16)
    bioes_crf = LinearChainCRF33().cpu().eval()
    T_oa, S_oa, E_oa = [t.detach().to("mps") for t in bioes_crf.effective_params()]
    res = {"model_id": "openai/privacy-filter (1.5B MoE, PyTorch MPS FP16)", "params": 1_500_000_000, "benchmarks": {}}

    # Warmup
    w_ids = torch.ones((4, 64), dtype=torch.long, device="mps")
    w_msk = torch.ones((4, 64), dtype=torch.bool, device="mps")
    w_lp = F.log_softmax(mdl.forward_batch(w_ids, w_msk).float(), dim=-1)
    _ = viterbi_batch_mps(w_lp, [64, 64, 64, 64], T_oa, S_oa, E_oa)
    torch.mps.synchronize()

    for bname, texts, golds, tot_tok in sets:
        all_ids, all_spans = tokenize_with_byte_spans(enc, texts)
        # Sort by length for minimal padding waste (same standard batching as HF TokenCls)
        order = sorted(range(len(texts)), key=lambda i: len(all_ids[i]))
        preds = [None] * len(texts)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(order), batch_size):
            batch_idx = order[start:start + batch_size]
            max_l = max(1, max(len(all_ids[i]) for i in batch_idx))
            # Split very long docs (>1536) if any
            if max_l > 1536:
                for i in batch_idx:
                    ids_i = all_ids[i]
                    if not ids_i:
                        preds[i] = []
                        continue
                    out_lp = np.zeros((len(ids_i), 33), dtype=np.float32)
                    for st in range(0, len(ids_i), 1024):
                        chunk = ids_i[st:st + 1024]
                        t_ids = torch.tensor([chunk], dtype=torch.long, device="mps")
                        t_msk = torch.ones((1, len(chunk)), dtype=torch.bool, device="mps")
                        lg = F.log_softmax(mdl.forward_batch(t_ids, t_msk)[0].float(), dim=-1).cpu().numpy()
                        out_lp[st:st + len(chunk)] = lg
                    path = bioes_crf.viterbi_decode_np(out_lp)
                    preds[i] = decode_bioes_argmax(path, all_spans[i])
                continue
            B = len(batch_idx)
            id_mat = np.zeros((B, max_l), dtype=np.int64)
            mk_mat = np.zeros((B, max_l), dtype=bool)
            lens = []
            for bi, i in enumerate(batch_idx):
                L = len(all_ids[i])
                lens.append(max(1, L))
                if L > 0:
                    id_mat[bi, :L] = all_ids[i]
                    mk_mat[bi, :L] = True
            t_ids = torch.from_numpy(id_mat).to("mps")
            t_msk = torch.from_numpy(mk_mat).to("mps")
            lps = F.log_softmax(mdl.forward_batch(t_ids, t_msk).float(), dim=-1)
            paths_np = viterbi_batch_mps(lps, lens, T_oa, S_oa, E_oa)
            for bi, i in enumerate(batch_idx):
                L = len(all_ids[i])
                if L > 0:
                    preds[i] = decode_bioes_argmax(paths_np[bi, :L], all_spans[i])
                else:
                    preds[i] = []
        torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        sc = score_dataset(texts, golds, preds, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        res["benchmarks"][bname] = sc
        print(f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
              f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.1f}s)", flush=True)
    return finalize_macro(res)


def eval_pf_loop_v2_mps(sets, ks=(0, 1, 2, 4), batch_size: int = 64,
                         adaptive_modes=(("fast", 0, 2, 0.12, 0.65), ("strict", 1, 4, 0.12, 0.65))):
    enc = tiktoken.get_encoding("o200k_base")
    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    emb_f32 = load_teacher_embedding("model/model.safetensors")

    print(f"\n[Option 2 Fairness] Loading pf-Loop-2 (5.52M core, folded) on MPS FP16 (bs={batch_size})...", flush=True)
    model = PfLoopV2TrainModel(emb_f32, ortho_f32, c=384, ff=1024, nheads=6, n_blocks=2, max_loops=8).eval()
    sd = torch.load("train/checkpoints/pf_loop_v2_final.pt", map_location="cpu", weights_only=True)
    sd = {k: v.float() if k == "engram.weight" else v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    # Pre-fold embedding unit-norm, Engram INV_SQRT8, and all 3+5k already-unit-norm RMSNorms once at load
    with torch.no_grad():
        emb_raw = model.emb_proj(model.emb_base.float()) + model.ortho_proj(model.ortho_base.float())
        emb_unit = emb_raw * torch.rsqrt((emb_raw * emb_raw).mean(dim=-1, keepdim=True) + 1e-6)
        folded_emb = emb_unit.half().to("mps")
        eng_w = (model.engram.weight.detach().float() * INV_SQRT8).half().to("mps")
        T_eff, S_eff, E_eff = [t.detach().to("mps") for t in model.crf.effective_params()]
        # Provably exact all-O Viterbi margin: max possible CRF transition/start/end bonus over all-O
        all_o_margin = float(
            max(0.0, float((T_eff - T_eff[0, 0]).max().item()))
            + max(0.0, float((S_eff - S_eff[0]).max().item()))
            + max(0.0, float((E_eff - E_eff[0]).max().item()))
        )
        canon_t = torch.from_numpy(canon_id.astype(np.int64)).to("mps")
        pref3_t = torch.from_numpy(pref3.astype(np.int64)).to("mps")
        suff3_t = torch.from_numpy(suff3.astype(np.int64)).to("mps")
        shape_t = torch.from_numpy(shape.astype(np.int64)).to("mps")
    core_mps = PfLoopV2MPSFast(model.core.half().to("mps").eval()).eval()
    zero_f16 = torch.zeros((), dtype=torch.float16, device="mps")
    neg1e4_f16 = torch.full((), -1e4, dtype=torch.float16, device="mps")

    def _build_inputs_mps(t_ids_b, t_seg_b, t_sd_b):
        t_vm = (t_seg_b > 0).to(torch.float16)
        vm4 = t_vm[:, None, None, :]
        x = F.embedding(t_ids_b, folded_emb).transpose(1, 2).unsqueeze(2) * vm4
        t_hi = compute_engram_hashes_mps(t_ids_b, t_seg_b, canon_t, pref3_t, suff3_t, shape_t)
        eng = F.embedding(t_hi, eng_w).sum(dim=1)
        em = torch.cat([eng, t_sd_b], dim=-1).transpose(1, 2).unsqueeze(2) * vm4
        return x, em, vm4

    def _make_attn_bias(t_seg_b):
        valid_pair = (t_seg_b.unsqueeze(2) == t_seg_b.unsqueeze(1)) & (t_seg_b.unsqueeze(2) > 0)
        am = torch.where(valid_pair, zero_f16, neg1e4_f16).unsqueeze(1)
        return core_mps.alibi_f16 + am

    def _run_suite_fixed(bname, texts, golds, tot_tok, k_loops):
        all_ids, all_spans = tokenize_with_byte_spans(enc, texts)
        text_bytes = [t.encode("utf-8") for t in texts]
        torch.mps.synchronize()
        t0 = time.perf_counter()
        docs = []
        for di, ids in enumerate(all_ids):
            sd_u8 = np.clip(np.round(compute_sdet_for_tokens(texts[di], all_spans[di]) * 255.0), 0, 255).astype(np.uint8)
            docs.append((np.asarray(ids, np.int32), sd_u8))
        ids_np, seg_np, sd_u8_np, segs = pack_windows_ffd(docs)
        W_tot = ids_np.shape[0]
        with torch.no_grad():
            t_ids_all = torch.from_numpy(ids_np).int().to("mps")
            t_sd_all = torch.from_numpy(sd_u8_np).to("mps", dtype=torch.float16) * (1.0 / 255.0)
            t_seg_all = torch.from_numpy(seg_np).to("mps")
            outs = []
            for s in range(0, W_tot, batch_size):
                e = min(W_tot, s + batch_size)
                t_seg = t_seg_all[s:e]
                x, em, vm4 = _build_inputs_mps(t_ids_all[s:e], t_seg, t_sd_all[s:e])
                h0 = core_mps.run_k0_body(x, em, vm4)
                if k_loops == 0:
                    lp33, _, _ = core_mps._head_fast(h0, vm4, want_exit=False)
                else:
                    gt = core_mps.core.gate
                    mn = gt.nm(em) * vm4
                    k_mem, v_mem = gt.wk(mn), gt.wv(mn)
                    attn_bias = _make_attn_bias(t_seg)
                    _, lp33, _, _ = core_mps.run_loops(
                        h0, [h0], [None] * core_mps.n_blocks, k_mem, v_mem, vm4, attn_bias,
                        0, k_loops, want_exit=False,
                    )
                outs.append(lp33[:, :, 0, :].transpose(1, 2))
            lp_all = torch.cat(outs, dim=0)
            win_paths = viterbi_window_mps(lp_all, t_seg_all, T_eff, S_eff, E_eff, all_o_margin=all_o_margin)

        doc_paths = [np.zeros(len(ids), dtype=np.int8) for ids in all_ids]
        for w_i, st, en, d_i, off in segs:
            L = en - st
            T_doc = doc_paths[d_i].shape[0]
            skip = 0 if off == 0 else min(16, L // 4)
            p0 = off + skip
            take = min(L - skip, T_doc - p0)
            if take > 0:
                doc_paths[d_i][p0:p0 + take] = win_paths[w_i, st + skip:st + skip + take]

        preds = [trim_secret_delims(text_bytes[di], decode_bioes_argmax(doc_paths[di], all_spans[di])) if all_ids[di] else []
                 for di in range(len(texts))]
        torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        sc = score_dataset(texts, golds, preds, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        print(f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
              f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.2f}s)", flush=True)
        return sc

    def _run_suite_adaptive(bname, texts, golds, tot_tok, t1_loops, t2_loops, clean_thr, exit_thr):
        all_ids, all_spans = tokenize_with_byte_spans(enc, texts)
        text_bytes = [t.encode("utf-8") for t in texts]
        clean_logit = math.log(clean_thr / (1.0 - clean_thr))
        exit_logit = math.log(exit_thr / (1.0 - exit_thr))
        clean_e_thr = min(0.80 if t1_loops == 0 else 0.85, exit_thr)
        clean_e_logit = math.log(clean_e_thr / (1.0 - clean_e_thr))
        torch.mps.synchronize()
        t0 = time.perf_counter()
        docs = []
        for di, ids in enumerate(all_ids):
            sd_u8 = np.clip(np.round(compute_sdet_for_tokens(texts[di], all_spans[di]) * 255.0), 0, 255).astype(np.uint8)
            docs.append((np.asarray(ids, np.int32), sd_u8))
        ids_np, seg_np, sd_u8_np, segs = pack_windows_ffd(docs)
        W_tot = ids_np.shape[0]
        with torch.no_grad():
            t_ids_all = torch.from_numpy(ids_np).int().to("mps")
            t_sd_all = torch.from_numpy(sd_u8_np).to("mps", dtype=torch.float16) * (1.0 / 255.0)
            t_seg_all = torch.from_numpy(seg_np).to("mps")
            lp_all = torch.zeros((W_tot, W_WIN, 33), dtype=torch.float16, device="mps")
            clean_mask_all = torch.zeros(W_tot, dtype=torch.bool, device="mps")
            for s in range(0, W_tot, batch_size):
                e = min(W_tot, s + batch_size)
                t_seg = t_seg_all[s:e]
                x, em, vm4 = _build_inputs_mps(t_ids_all[s:e], t_seg, t_sd_all[s:e])
                h0 = core_mps.run_k0_body(x, em, vm4)
                if t1_loops == 0:
                    lp1, zn1, ze1 = core_mps._head_fast(h0, vm4, want_exit=True)
                    h_cur, deltas, v0s, k_mem, v_mem = h0, [h0], [None] * core_mps.n_blocks, None, None
                else:
                    gt = core_mps.core.gate
                    mn = gt.nm(em) * vm4
                    k_mem, v_mem = gt.wk(mn), gt.wv(mn)
                    attn_bias = _make_attn_bias(t_seg)
                    deltas = [h0]
                    v0s = [None] * core_mps.n_blocks
                    h_cur, lp1, zn1, ze1 = core_mps.run_loops(
                        h0, deltas, v0s, k_mem, v_mem, vm4, attn_bias, 0, t1_loops, want_exit=True,
                    )
                vm_b = t_seg > 0
                max_z = zn1[:, 0, 0, :].float().masked_fill(~vm_b, -1e9).max(dim=1).values
                min_e = ze1[:, 0, 0, :].float().masked_fill(~vm_b, 1e9).min(dim=1).values
                is_clean = (max_z < clean_logit) & (min_e >= clean_e_logit)
                is_exit = is_clean | (min_e >= exit_logit)
                lp_all[s:e] = lp1[:, :, 0, :].transpose(1, 2)
                clean_mask_all[s:e] = is_clean
                esc_idx = torch.nonzero(~is_exit, as_tuple=False).squeeze(-1)
                if esc_idx.numel() > 0:
                    em_e = em[esc_idx]
                    vm_e = vm4[esc_idx]
                    seg_e = t_seg[esc_idx]
                    attn_e = _make_attn_bias(seg_e)
                    if t1_loops == 0:
                        gt = core_mps.core.gate
                        mn_e = gt.nm(em_e) * vm_e
                        km_e, vm_kv = gt.wk(mn_e), gt.wv(mn_e)
                        h_e = h0[esc_idx]
                        _, lp2, _, _ = core_mps.run_loops(
                            h_e, [h_e], [None] * core_mps.n_blocks, km_e, vm_kv, vm_e, attn_e,
                            0, t2_loops, want_exit=False,
                        )
                    else:
                        d_e = [d[esc_idx] for d in deltas]
                        v0_e = [v[esc_idx] for v in v0s]
                        _, lp2, _, _ = core_mps.run_loops(
                            h_cur[esc_idx], d_e, v0_e, k_mem[esc_idx], v_mem[esc_idx], vm_e, attn_e,
                            t1_loops, t2_loops, want_exit=False,
                        )
                    lp_all[s + esc_idx] = lp2[:, :, 0, :].transpose(1, 2)
            # Mask clean windows out of Viterbi completely!
            seg_vit = torch.where(clean_mask_all.unsqueeze(1), torch.zeros_like(t_seg_all), t_seg_all)
            win_paths = viterbi_window_mps(lp_all, seg_vit, T_eff, S_eff, E_eff, all_o_margin=all_o_margin)

        doc_paths = [np.zeros(len(ids), dtype=np.int8) for ids in all_ids]
        for w_i, st, en, d_i, off in segs:
            L = en - st
            T_doc = doc_paths[d_i].shape[0]
            skip = 0 if off == 0 else min(16, L // 4)
            p0 = off + skip
            take = min(L - skip, T_doc - p0)
            if take > 0:
                doc_paths[d_i][p0:p0 + take] = win_paths[w_i, st + skip:st + skip + take]

        preds = [trim_secret_delims(text_bytes[di], decode_bioes_argmax(doc_paths[di], all_spans[di])) if all_ids[di] else []
                 for di in range(len(texts))]
        torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        sc = score_dataset(texts, golds, preds, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        print(f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
              f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.2f}s)", flush=True)
        return sc

    # Warmup GPU pipelines
    w_ids = torch.ones((batch_size, W_WIN), dtype=torch.int32, device="mps")
    w_seg = torch.ones((batch_size, W_WIN), dtype=torch.int32, device="mps")
    w_sd = torch.zeros((batch_size, W_WIN, 8), dtype=torch.float16, device="mps")
    with torch.no_grad():
        wx, wem, wvm = _build_inputs_mps(w_ids, w_seg, w_sd)
        wh0 = core_mps.run_k0_body(wx, wem, wvm)
        wlp0, _, _ = core_mps._head_fast(wh0, wvm, want_exit=True)
        gt = core_mps.core.gate
        wmn = gt.nm(wem) * wvm
        _, wlp1, _, _ = core_mps.run_loops(wh0, [wh0], [None] * core_mps.n_blocks, gt.wk(wmn), gt.wv(wmn), wvm, _make_attn_bias(w_seg), 0, 1, want_exit=True)
        _ = viterbi_window_mps(wlp0[:, :, 0, :].transpose(1, 2), w_seg, T_eff, S_eff, E_eff, all_o_margin=all_o_margin)
    torch.mps.synchronize()

    out_by_k = {}
    for k_loops in ks:
        print(f"\n--- pf-Loop-2 PyTorch MPS FP16 (k={k_loops}, bs={batch_size}) ---", flush=True)
        res = {"model_id": f"pf-Loop-2 (5.52M core, k={k_loops}, PyTorch MPS FP16 bs={batch_size})",
               "params": 5_516_000, "benchmarks": {}}
        for bname, texts, golds, tot_tok in sets:
            res["benchmarks"][bname] = _run_suite_fixed(bname, texts, golds, tot_tok, k_loops)
        out_by_k[f"pf_loop_v2_mps_k{k_loops}"] = finalize_macro(res)

    for mname, t1, t2, cthr, ethr in adaptive_modes:
        print(f"\n--- pf-Loop-2 PyTorch MPS FP16 ({mname} k={t1}->{t2}, bs={batch_size}) ---", flush=True)
        res = {"model_id": f"pf-Loop-2 (5.52M core, {mname} k={t1}->{t2}, PyTorch MPS FP16 bs={batch_size})",
               "params": 5_516_000, "benchmarks": {}}
        for bname, texts, golds, tot_tok in sets:
            res["benchmarks"][bname] = _run_suite_adaptive(bname, texts, golds, tot_tok, t1, t2, cthr, ethr)
        out_by_k[f"pf_loop_v2_mps_{mname}"] = finalize_macro(res)
    return out_by_k


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def bench_single_doc_latency(n_docs: int = 200):
    """Uncontended single-doc latency (p50, p95, p99) via native ./pf --serve HTTP keep-alive (--linger 0)."""
    rows = [json.loads(l) for l in open("train/data/loop_calib.jsonl") if l.strip()][:n_docs]
    texts = [r["text"].replace("\r", " ").replace("\n", " ") for r in rows]
    enc = tiktoken.get_encoding("o200k_base")
    lens = [len(enc.encode(t, disallowed_special=())) for t in texts]
    print(f"\n=== Single-Doc Uncontended Latency ({n_docs} docs, median={int(np.median(lens))} tok, mean={np.mean(lens):.1f} tok) ===", flush=True)

    modes = [
        ("pf-Loop-2 ultra (ANE k=0)",   ["--model", "model/pf_loop_v2", "--screen-mode", "ultra"]),
        ("pf-Loop-2 turbo (k=1)",       ["--model", "model/pf_loop_v2", "--screen-mode", "turbo"]),
        ("pf-Loop-2 fast (k=0->2)",     ["--model", "model/pf_loop_v2", "--screen-mode", "fast"]),
        ("pf-Loop-2 strict (k=1->4)",   ["--model", "model/pf_loop_v2", "--screen-mode", "strict"]),
        ("pf-Loop-2 deep (k=1->8)",     ["--model", "model/pf_loop_v2", "--screen-mode", "deep"]),
        ("OpenAI 1.5B MoE (SME2)",      ["--no-loop", "--no-screen"]),
    ]
    payloads = [json.dumps({"text": t}).encode("utf-8") for t in texts]
    lat_res = {}
    for name, extra in modes:
        port = _free_port()
        proc = subprocess.Popen(
            ["./pf", "--serve", str(port), "--linger", "0", "--ane-linger", "0", "--workers", "1"] + extra,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            # Wait for port ready
            for _ in range(200):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            hdrs = {"Content-Type": "application/json", "Connection": "keep-alive"}
            # Warmup 10 docs
            for body in payloads[:10]:
                conn.request("POST", "/redact", body=body, headers=hdrs)
                resp = conn.getresponse()
                _ = resp.read()
                assert resp.status == 200, f"{name} warmup HTTP {resp.status}"
            times_ms = []
            for body in payloads:
                t0 = time.perf_counter()
                conn.request("POST", "/redact", body=body, headers=hdrs)
                resp = conn.getresponse()
                _ = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert resp.status == 200
                times_ms.append(dt_ms)
            conn.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        arr = np.asarray(times_ms, dtype=np.float64)
        st = {
            "n_docs": len(times_ms),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "mean_ms": round(float(arr.mean()), 3),
        }
        lat_res[name] = st
        print(f"  {name:28s} | p50={st['p50_ms']:6.3f} ms | p95={st['p95_ms']:6.3f} ms | p99={st['p99_ms']:6.3f} ms | mean={st['mean_ms']:6.3f} ms", flush=True)
    return lat_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--v2-batch-size", type=int, default=64)
    ap.add_argument("--out-json", default="train/data/mps_fairness_and_latency.json")
    ap.add_argument("--skip-openai", action="store_true")
    ap.add_argument("--skip-v2", action="store_true")
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args()

    sets = load_eval_sets(include_creddata=False)  # 5 frozen gold benchmarks
    out = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, "r", encoding="utf-8") as f:
                out = json.load(f)
        except Exception:
            out = {}
    if not args.skip_openai:
        out["openai_pf_mps_fp16"] = eval_openai_mps(sets, batch_size=args.batch_size)
    if not args.skip_v2:
        out.update(eval_pf_loop_v2_mps(sets, ks=(0, 1, 2, 4), batch_size=args.v2_batch_size))
    if not args.skip_latency:
        out["single_doc_latency_ms"] = bench_single_doc_latency(n_docs=200)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved fairness & latency results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

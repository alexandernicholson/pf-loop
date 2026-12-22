#!/usr/bin/env python3
"""Flagship 1,000,000-Doc Trainer for pf-Loop-2 (2026 SRAM-Resident Multi-Block Core).

Features:
  - Multi-shard weighted epoch sampler over PFLP0001 buckets (keeps >=40-50% real-world + ArtRL window mix!)
  - Phase-4 16-slot File-Scope Header Prefix on all continuation windows (>256 tok)
  - Warm-starts 1M x 64 Engram + 33x33 CRF from converged teacher with --eng-lr <= 2e-4 (prevents Clean FPR inflation!)
  - Stage 1: Full 4-part anti-collapse across k in {0, 1, 2, 4} (residual-error + entropy boost, monotonic hinge,
    Delta-AttnRes prefix depth dropout, step_shift symmetry breaking + conditional anti-stagnation)
  - Stage 2 (--stage2): End-to-end frozen-KV sparse-halting pretraining + stochastic k in {6, 8} deep tail
    + 4x upweighted Round-2 ArtRL mined against Stage-1 flagship!
  - Per-epoch validation on BOTH loop_calib.jsonl and an optional user-supplied real-world dev JSONL
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v4 import build_vocab_tables_v4
from train_screener import build_amask_batch
from train_pf_loop import (
    load_pflp_bin,
    pf_loop_step_loss,
    clean_state_dict,
    prefetch_batches,
    predict_rows_pf_loop,
)
from file_scope_prefix import pack_windows_with_filescope
from pf_loop_v2_model import PfLoopV2TrainModel
from eval_gold_suite import score_predictions


def warm_start_v2(model: PfLoopV2TrainModel, teacher_ckpt: str):
    if not teacher_ckpt or not os.path.exists(teacher_ckpt):
        print("  [No teacher checkpoint; training Engram & CRF from scratch]", flush=True)
        return
    sd = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
    copied = []
    with torch.no_grad():
        if "engram.weight" in sd and sd["engram.weight"].shape == model.engram.weight.shape:
            model.engram.weight.copy_(sd["engram.weight"].float())
            copied.append("engram.weight")
        pdict = dict(model.named_parameters())
        for k in ("crf.trans", "crf.start", "crf.end"):
            if k in sd and k in pdict and sd[k].shape == pdict[k].shape:
                pdict[k].copy_(sd[k].float())
                copied.append(k)
        # Also warm-start emb_proj / ortho_proj if matching width!
        for k in ("emb_proj.weight", "ortho_proj.weight", "ortho_proj.bias"):
            if k in sd and k in pdict and sd[k].shape == pdict[k].shape:
                pdict[k].copy_(sd[k].float())
                copied.append(k)
    print(f"  [Warm-started from {teacher_ckpt}: {', '.join(copied)}]", flush=True)


def concat_packed_shards(shard_specs: list, seed: int = 42, max_windows: int = 0):
    """Load and pack each PFLP0001 shard with File-Scope prefix, returning list of (name, pk, weight)."""
    packed = []
    for spec in shard_specs:
        if ":" in spec:
            path, w_s = spec.rsplit(":", 1)
            weight = float(w_s)
        else:
            path, weight = spec, 1.0
        if not os.path.exists(path):
            print(f"  [WARN] Missing shard skipped: {path}", flush=True)
            continue
        t0 = time.time()
        docs = load_pflp_bin(path)
        pk = pack_windows_with_filescope(docs)
        # Free raw doc list immediately
        del docs
        nw = pk["ids"].shape[0]
        print(f"  [Shard] {os.path.basename(path):34s} | wins={nw:7,d} | weight={weight:4.2f} ({time.time()-t0:.1f}s)", flush=True)
        packed.append((os.path.basename(path), pk, weight))
    return packed


def build_epoch_pool(packed_shards: list, ep: int, target_wins: int):
    """Sample a domain-balanced epoch pool of windows from packed shards according to weights."""
    rng = np.random.default_rng(20261220 + ep * 1337)
    tot_w = sum(pk["ids"].shape[0] * w for _, pk, w in packed_shards)
    scale = (float(target_wins) / max(tot_w, 1.0)) if target_wins > 0 else 1.0

    ids_l, tags_l, sdet_l, vm_l, lm_l, seg_l = [], [], [], [], [], []
    summary = []
    for name, pk, w in packed_shards:
        nw = pk["ids"].shape[0]
        take = max(1, int(round(nw * w * scale)))
        if take <= nw:
            # Deterministic epoch-rotating stride + shuffle so 100% of large shards are covered across epochs!
            perm = rng.permutation(nw)
            idx = perm[:take]
        else:
            # Exact full copies + random remainder
            full = take // nw
            rem = take % nw
            parts = [np.arange(nw) for _ in range(full)]
            if rem > 0:
                parts.append(rng.permutation(nw)[:rem])
            idx = np.concatenate(parts)
        ids_l.append(pk["ids"][idx])
        tags_l.append(pk["tags"][idx])
        sdet_l.append(pk["sdet"][idx])
        vm_l.append(pk["vmask"][idx])
        lm_l.append(pk["loss_mask"][idx])
        seg_l.append(pk["seg"][idx])
        summary.append(f"{name.replace('.pflp','')}={len(idx):,}")

    pool = {
        "ids": np.concatenate(ids_l, axis=0),
        "tags": np.concatenate(tags_l, axis=0),
        "sdet": np.concatenate(sdet_l, axis=0),
        "vmask": np.concatenate(vm_l, axis=0),
        "loss_mask": np.concatenate(lm_l, axis=0),
        "seg": np.concatenate(seg_l, axis=0),
    }
    print(f"  [Epoch {ep} Pool] total_wins={pool['ids'].shape[0]:,} | {' | '.join(summary)}", flush=True)
    return pool


def eval_hard_real_quick(model, rows, tables, device, n_loops: int = 2):
    """Fast PyTorch evaluation on a held-out dev JSONL returning (micro_sf1, macro_sf1, clean_fpr)."""
    preds = predict_rows_pf_loop(model, rows, tables, device, n_loops=n_loops, batch_size=128, file_scope=True)
    ov = score_predictions(rows, preds)
    by_dom = {}
    for i, r in enumerate(rows):
        by_dom.setdefault(r["domain"], []).append(i)
    dom_f1s = []
    for dom, idxs in by_dom.items():
        sc = score_predictions([rows[i] for i in idxs], [preds[i] for i in idxs])
        dom_f1s.append(sc["strict_f1"])
    return ov["strict_f1"], float(np.mean(dom_f1s)), ov["clean_fpr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=int, default=384)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--nheads", type=int, default=6)
    ap.add_argument("--n-blocks", type=int, default=2)
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--windows-per-epoch", type=int, default=550000, help="Target domain-balanced windows per epoch (0=sum of weighted shards)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--eng-lr", type=float, default=2.0e-4)
    ap.add_argument("--teacher-ckpt", default="train/checkpoints/pf_loop_c384_final.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--shard", action="append", required=True, help="path.pflp[:weight] (repeatable)")
    ap.add_argument("--stage2", action="store_true", help="Stage-2 k in {6,8} deep-tail + Round-2 ArtRL pretraining")
    ap.add_argument("--sparse-halt-tau", type=float, default=0.0, help="Optional per-token halting tau (0.0 = dense compiled windows matching pf_loop_nano_metal.m)")
    ap.add_argument("--deep-tail-prob", type=float, default=0.18, help="Fraction of Stage-2 steps unrolled to k=8 (supervising k=0,1,2,4,6,8)")
    ap.add_argument("--dev-jsonl", default="", help="Disjoint real-world dev set for checkpoint selection (NEVER test eval!)")
    ap.add_argument("--out", default="train/checkpoints/pf_loop_v2.pt")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (cuts 67M engram AdamW updates!)")
    ap.add_argument("--prog-depth", action="store_true", help="Progressive depth warmup: Stage-1 ep 1 unrolls k in {0,1,2} (~1.8x faster), ep 2+ full k in {0,1,2,4}")
    args = ap.parse_args()

    assert args.eng_lr <= 2.5e-4 or not args.teacher_ckpt, f"eng_lr={args.eng_lr} too high for warm-started Engram! Keep <= 2e-4."

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    t_all = time.time()

    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    tables = (canon_id, pref3, suff3, shape)
    emb_f32 = load_teacher_embedding("model/model.safetensors")

    model = PfLoopV2TrainModel(
        emb_f32, ortho_f32,
        c=args.c, ff=args.ff, nheads=args.nheads,
        n_blocks=args.n_blocks, max_loops=args.max_loops,
    )
    if args.resume and os.path.exists(args.resume):
        sd_r = torch.load(args.resume, map_location="cpu", weights_only=True)
        sd_r = {k: v.float() if k == "engram.weight" else v for k, v in sd_r.items()}
        miss, unexp = model.load_state_dict(sd_r, strict=False)
        bad_miss = [k for k in miss if k not in ("emb_base", "ortho_base")]
        assert not bad_miss, f"Missing keys on resume {args.resume}: {bad_miss}"
        print(f"  [Resumed full pf-Loop-2 weights from {args.resume} (unexpected={len(unexp)})]", flush=True)
    else:
        warm_start_v2(model, args.teacher_ckpt)
        with torch.no_grad():
            g = torch.Generator().manual_seed(20261220)
            for kk in range(args.max_loops):
                noise = torch.randn(model.core.step_shift[kk].shape, generator=g) * (0.020 * (kk + 1))
                model.core.step_shift[kk].add_(noise)
    model = model.to(device)

    n_core = sum(p.numel() for p in model.core.parameters())
    n_k0 = (
        sum(p.numel() for p in model.core.prelude.parameters())
        + sum(p.numel() for p in model.core.pre_gate.parameters())
        + sum(p.numel() for p in model.core.head.parameters())
    )
    print(f"Initialized pf-Loop-2 (C={args.c}, FF={args.ff}, nh={args.nheads}, n_blocks={args.n_blocks}, max_loops={args.max_loops}) | "
          f"core={n_core/1e6:.3f}M ({n_core*2/1e6:.2f} MB FP16) | k=0={n_k0/1e6:.3f}M ({n_k0*2/1e6:.2f} MB)", flush=True)

    # Compile strategy:
    #   - CUDA (Colab A100/L4/H100): whole-core torch.compile works across k=4 and k=8 (no Metal 31-buffer cap!)
    #   - MPS Stage-1 (k<=4): whole-core torch.compile (~34k tok/s on M4 Max)
    #   - MPS Stage-2 (k=8): per-block torch.compile (avoids Metal's 31-buffer argument cap on 9-delta k=8 backward!)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if device.type in ("mps", "cuda") and not args.no_compile and args.sparse_halt_tau <= 0.0:
        torch._dynamo.config.cache_size_limit = 32
        if device.type == "mps" and args.stage2:
            model.core.prelude = torch.compile(model.core.prelude)
            model.core.pre_gate = torch.compile(model.core.pre_gate)
            for bi in range(len(model.core.blocks)):
                model.core.blocks[bi] = torch.compile(model.core.blocks[bi])
            model.core.gate = torch.compile(model.core.gate)
            model.core.head = torch.compile(model.core.head)
            model.crf.neg_log_likelihood = torch.compile(model.crf.neg_log_likelihood)
            print("Enabled per-block torch.compile + BF16 autocast on MPS (Stage-2 k=4/k=8 safe)", flush=True)
        else:
            model.core = torch.compile(model.core)
            model.crf.neg_log_likelihood = torch.compile(model.crf.neg_log_likelihood)
            print(f"Enabled whole-core torch.compile fusion + BF16 autocast on {device.type.upper()} (FP32 CRF/loss)", flush=True)
    elif device.type in ("mps", "cuda"):
        model.crf.neg_log_likelihood = torch.compile(model.crf.neg_log_likelihood)
        print(f"Enabled BF16 autocast + compiled FP32 CRF on {device.type.upper()} (dynamic sparse-halting core)", flush=True)

    packed_shards = concat_packed_shards(args.shard)
    assert packed_shards, "No valid shards loaded!"

    calib_rows = [json.loads(l) for l in open("train/data/loop_calib.jsonl") if l.strip()]
    dev_path = args.dev_jsonl
    dev_low = dev_path.lower()
    assert "eval_v2" not in dev_low and "raw_eval" not in dev_low and "gold_eval" not in dev_low, \
        f"Refusing to use frozen test set {dev_path} for checkpoint selection!"
    dev_rows = [json.loads(l) for l in open(dev_path) if l.strip()] if (dev_path and os.path.exists(dev_path)) else []
    print(f"Validation sets (leak-free): loop_calib={len(calib_rows):,} | real_dev={len(dev_rows):,}", flush=True)

    bs = args.batch_size
    ga = max(1, args.grad_accum)
    eng_p = [model.engram.weight]
    crf_p = list(model.crf.parameters())
    decay_p, no_decay_p = [], []
    no_decay_tokens = ("bias", "norm", ".n1.", ".n2.", ".nh.", ".nm.", "a1", "a2", "alpha", "v_res_beta", "step_shift")
    for n, p in model.named_parameters():
        if not p.requires_grad or "engram" in n or n.startswith("crf."):
            continue
        if p.ndim <= 1 or any(tok in n for tok in no_decay_tokens):
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    adam_kw = {"fused": True} if device.type == "cuda" else {}
    opt = torch.optim.AdamW([
        {"params": decay_p,    "lr": args.lr, "weight_decay": 1e-2},
        {"params": no_decay_p, "lr": args.lr, "weight_decay": 0.0},
        {"params": eng_p,      "lr": args.eng_lr, "weight_decay": 0.0},
        {"params": crf_p,      "lr": min(4.0e-3, args.lr * 3.0), "weight_decay": 0.0},
    ], **adam_kw)
    print(f"AdamW groups: decay={sum(p.numel() for p in decay_p)/1e6:.2f}M (wd=1e-2) | "
          f"no_decay={sum(p.numel() for p in no_decay_p)/1e3:.1f}k (wd=0) | "
          f"engram={eng_p[0].numel()/1e6:.2f}M (wd=0, lr={args.eng_lr:.1e}) | grad_accum={ga}", flush=True)

    est_wins_ep = args.windows_per_epoch if args.windows_per_epoch > 0 else int(sum(pk["ids"].shape[0] * w for _, pk, w in packed_shards))
    tot_steps = max(1, math.ceil((est_wins_ep // bs) / ga) * args.epochs)
    min_ratio = 2e-5 / max(args.lr, 1e-5)
    warmup_st = 250 if args.resume else 400

    def lr_lambda(st: int) -> float:
        if st < warmup_st:
            return float(st + 1) / float(warmup_st)
        prog = min(1.0, float(st - warmup_st) / max(float(tot_steps - warmup_st), 1.0))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    best_score = -1.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng_py = np.random.default_rng(20261220)

    for ep in range(1, args.epochs + 1):
        pk_tr = build_epoch_pool(packed_shards, ep, args.windows_per_epoch)
        N = pk_tr["ids"].shape[0]
        perm = np.random.permutation(N)
        model.train()
        t0 = time.time()
        tot_l = 0.0
        n_st = 0
        n_deep = 0

        opt.zero_grad(set_to_none=True)
        for ids_np, h_np, sdet_np, tags_np, vm_np, lm_np, seg_np in prefetch_batches(
            pk_tr, perm, bs, canon_id, pref3, suff3, shape, return_lm=True
        ):
            ids = torch.from_numpy(ids_np).long().to(device, non_blocking=True)
            h_idx = torch.from_numpy(h_np).long().to(device, non_blocking=True)
            sdet = torch.from_numpy(sdet_np).to(device, non_blocking=True)
            tags = torch.from_numpy(tags_np).long().to(device, non_blocking=True)
            vm = torch.from_numpy(vm_np).to(device, non_blocking=True)
            lm = torch.from_numpy(lm_np).to(device, non_blocking=True)
            seg = torch.from_numpy(seg_np).to(device, non_blocking=True)
            am = build_amask_batch(seg)

            do_deep = bool(args.stage2 and args.max_loops >= 8 and (rng_py.random() < args.deep_tail_prob))
            use_sparse = bool(args.stage2 and args.sparse_halt_tau > 0.0 and (rng_py.random() < 0.50))
            if do_deep:
                n_loops = 8
                readout_ks = (0, 1, 2, 4, 6, 8)
                w_ks = (0.10, 0.14, 0.16, 0.20, 0.20, 0.20)
                n_deep += 1
            elif (not args.stage2) and args.prog_depth and ep == 1:
                n_loops = 2
                readout_ks = (0, 1, 2)
                w_ks = (0.24, 0.34, 0.42)
            else:
                n_loops = 4
                readout_ks = (0, 1, 2, 4)
                w_ks = (0.16, 0.22, 0.26, 0.36)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type in ("mps", "cuda"))):
                outs_raw = model(
                    ids, h_idx, sdet, vm.unsqueeze(1).unsqueeze(2), am,
                    n_loops=n_loops, readout_ks=readout_ks, depth_dropout=(not use_sparse),
                    sparse_halt_tau=(args.sparse_halt_tau if use_sparse else 0.0),
                )
            outs = [tuple(t.float() for t in o) for o in outs_raw]

            # Consistent CRF + class-weighted NLL across all k >= 1 (prevents k=4 O-prior drift!)
            loss = w_ks[0] * pf_loop_step_loss(*outs[0][:4], tags, lm, seg, model.crf, use_crf=False)
            prev_lp = outs[0][0][:, :, 0, :]
            n_r = len(readout_ks)
            for idx_k in range(1, n_r):
                k_val = readout_ks[idx_k]
                if args.stage2:
                    b_err = 1.5 if k_val <= 1 else (2.5 if k_val <= 2 else 3.5)
                    b_ent = 0.8 if k_val <= 1 else (1.2 if k_val <= 2 else 1.5)
                    m_w   = 0.25 if k_val <= 1 else (0.35 if k_val <= 2 else 0.45)
                else:
                    b_err = 1.8 if k_val <= 1 else (2.8 if k_val <= 2 else 4.0)
                    b_ent = 0.8 if k_val <= 1 else (1.2 if k_val <= 2 else 1.6)
                    m_w   = 0.20 if k_val <= 1 else (0.30 if k_val <= 2 else 0.40)
                lk = pf_loop_step_loss(
                    *outs[idx_k][:4], tags, lm, seg, model.crf, use_crf=True,
                    prev_lp=prev_lp, boost_err=b_err, boost_ent=b_ent, mono_w=m_w,
                )
                loss = loss + w_ks[idx_k] * lk
                prev_lp = outs[idx_k][0][:, :, 0, :]

            # Conditional anti-stagnation on hard k=2 tokens (u_last vs u_2, only when n_loops > 2)
            if n_loops > 2:
                lp2 = outs[2][0][:, :, 0, :].detach()
                p2_d = torch.exp(lp2).clamp_min(1e-6)
                ent2 = -(p2_d * lp2).sum(dim=1) / 3.4965
                act_m = torch.ones_like(lm)
                if use_sparse:
                    p_ex1 = torch.sigmoid(outs[1][3][:, 0, 0, :].detach())
                    p_ex2 = torch.sigmoid(outs[2][3][:, 0, 0, :].detach())
                    act_m = ((p_ex1 < args.sparse_halt_tau) & (p_ex2 < args.sparse_halt_tau)).float()
                hard_m = (((lp2.argmax(dim=1) != tags) | (ent2 > 0.25)) & (lm > 0.5) & (act_m > 0.5)).float()
                u2 = outs[2][4][:, :, 0, :].detach()
                u_last = outs[-1][4][:, :, 0, :]
                cos24 = F.cosine_similarity(u_last, u2, dim=1)
                loss = loss + 0.04 * (F.relu(cos24 - 0.85) * hard_m).sum() / hard_m.sum().clamp_min(1.0)

            # Masked exit distribution entropy regularizer (lm-masked so pad/prefix slots don't pollute)
            lm_den = lm.sum(dim=1).clamp_min(1.0)
            ex_stack = torch.stack([(o[3][:, 0, 0, :] * lm).sum(dim=1) / lm_den for o in outs], dim=1)
            p_ex = F.softmax(ex_stack, dim=1)
            ent_ex = -(p_ex * torch.log(p_ex.clamp_min(1e-6))).sum(dim=1).mean()
            loss = loss - 0.005 * ent_ex

            n_micro = N // bs
            rem_tail = n_micro % ga
            div_ga = rem_tail if (rem_tail > 0 and n_st >= (n_micro - rem_tail)) else ga
            (loss / div_ga).backward()
            tot_l += float(loss.item())
            n_st += 1
            if (n_st % ga == 0) or (n_st == n_micro):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if n_st % 500 == 0 or n_st == (N // bs):
                dt = time.time() - t0
                tps = (n_st * bs * W_WIN) / max(dt, 1e-3) / 1e3
                cur_lr = opt.param_groups[0]["lr"]
                print(f"  [ep {ep}/{args.epochs} step {n_st:5d}/{N//bs:5d}] loss={tot_l/n_st:.4f} "
                      f"lr={cur_lr:.2e} deep={n_deep} ({tps:.1f}k tok/s)", flush=True)

        # Free epoch pool and save epoch snapshot BEFORE validation (crash-proof!)
        del pk_tr
        sd_save = clean_state_dict(model)
        sd_save["engram.weight"] = sd_save["engram.weight"].half()
        ep_path = args.out.replace(".pt", f"_ep{ep}.pt")
        torch.save(sd_save, ep_path)
        print(f"  [Saved epoch snapshot -> {ep_path}]", flush=True)

        # End-of-epoch validation on loop_calib AND leak-free real dev split across k in {0, 1, 2, 4} (+ 8 in Stage 2)
        model.eval()
        eval_ks = (0, 1, 2, 4, 8) if args.stage2 else (0, 1, 2, 4)
        cal_f1s = {}
        for k in eval_ks:
            preds_c = predict_rows_pf_loop(model, calib_rows, tables, device, n_loops=k, batch_size=128, file_scope=True)
            sc = score_predictions(calib_rows, preds_c)
            cal_f1s[k] = (sc["strict_f1"], sc["relax_f1"], sc["clean_fpr"])
        cal_str = " | ".join(f"k={k}:{cal_f1s[k][0]:.2f}%(FPR={cal_f1s[k][2]:.1f}%)" for k in eval_ks)

        hr_str = ""
        hr_macro = 0.0
        hr_micro = 0.0
        if dev_rows:
            hr_micro, hr_macro, hr_fpr = eval_hard_real_quick(model, dev_rows, tables, device, n_loops=2)
            hr_str = f" || RealDev(k=2): Micro={hr_micro:.2f}% Macro={hr_macro:.2f}% FPR={hr_fpr:.1f}%"
            if args.stage2:
                hr_m4, hr_M4, hr_f4 = eval_hard_real_quick(model, dev_rows, tables, device, n_loops=4)
                hr_m8, hr_M8, hr_f8 = eval_hard_real_quick(model, dev_rows, tables, device, n_loops=8)
                hr_str += f" | (k=4): Micro={hr_m4:.2f}% Macro={hr_M4:.2f}% FPR={hr_f4:.1f}%"
                hr_str += f" | (k=8): Micro={hr_m8:.2f}% Macro={hr_M8:.2f}% FPR={hr_f8:.1f}%"
                hr_micro = 0.5 * (hr_micro + hr_m4)
                hr_macro = 0.5 * (hr_macro + hr_M4)

        print(f"==> Epoch {ep}/{args.epochs} ({(time.time()-t0)/60:.1f}m) | Calib: {cal_str}{hr_str}", flush=True)

        # Save best checkpoint strictly on leak-free dev + calib composite!
        comp = (0.35 * hr_macro + 0.25 * hr_micro + 0.40 * cal_f1s[2][0]) if dev_rows else cal_f1s[2][0]
        if comp > best_score:
            best_score = comp
            torch.save(sd_save, args.out)
            print(f"  [Saved BEST -> {args.out} (composite={comp:.2f})]", flush=True)

    print(f"Training complete in {(time.time()-t_all)/60:.1f}m! Best checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

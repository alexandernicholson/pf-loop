#!/usr/bin/env python3
"""Measure empirical loop-refinement dynamics for pf-Loop (paper Figure 1b).

Computes on loop_calib.jsonl (4,094 docs across 6 EU langs + CredData):
  - Mean AttnRes depth weights w[0..4] overall, on PII tokens, and per category (O + 8 classes)
  - Mean cosine update 1 - cos(h_k, h_{k-1}) per loop k=1..4 by category
  - Span-level k=1 -> k=2 -> k=4 FIXED vs BROKEN counts (exact strict CRF-decoded spans)
  - Side-by-side comparison against the prior uniform-loss checkpoint (pf_loop_c384_prev_final.pt)
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pf_loop_model import PfLoopTrainModel, l2_unit_norm_4d, INV_SQRT8
from screener_v2 import load_teacher_embedding, W_WIN
from screener_v4 import build_vocab_tables_v4, compute_engram_hashes_v4_np
from train_screener import build_amask_batch, CATS
from s_det import compute_sdet_for_tokens
from train_pf_loop import pack_pflp_windows


def load_model(ckpt_path: str, emb_f32, ortho_f32, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    sd = {k.replace("._orig_mod.", "."): v for k, v in sd.items()}
    m = PfLoopTrainModel(emb_f32, ortho_f32, c=384, ff=1024, nheads=6, n_blocks=2, max_loops=4)
    m.load_state_dict(sd, strict=False)
    m.to(device).eval()
    return m


def encode_calib_jsonl(jsonl_path: str, max_docs: int = 2000):
    enc = tiktoken.get_encoding("o200k_base")
    cat2idx = {c: i for i, c in enumerate(CATS)}
    docs = []
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            txt = row["text"].replace("\r", " ").replace("\n", " ")
            ids = enc.encode(txt, disallowed_special=())
            T = len(ids)
            if T == 0:
                continue
            tok_spans = []
            bo = 0
            for tid in ids:
                bl = len(enc.decode_single_token_bytes(tid))
                tok_spans.append((bo, bo + bl))
                bo += bl
            b = txt.encode("utf-8")
            c2b = [0] * (len(txt) + 1)
            pos = 0
            for ci, ch in enumerate(txt):
                c2b[ci] = pos
                pos += len(ch.encode("utf-8"))
            c2b[len(txt)] = len(b)

            tags = np.zeros(T, dtype=np.uint8)
            for sp in row.get("spans", []):
                if isinstance(sp, dict):
                    cs, ce, lb = int(sp["start"]), int(sp["end"]), sp["label"]
                else:
                    cs, ce, lb = int(sp[0]), int(sp[1]), sp[2]
                if lb not in cat2idx:
                    continue
                ci = cat2idx[lb]
                bs = c2b[max(0, min(cs, len(txt)))]
                be = c2b[max(0, min(ce, len(txt)))]
                t_idxs = [ti for ti, (ts, te) in enumerate(tok_spans) if te > bs and ts < be]
                if not t_idxs:
                    continue
                if len(t_idxs) == 1:
                    tags[t_idxs[0]] = 1 + 4 * ci + 3
                else:
                    tags[t_idxs[0]] = 1 + 4 * ci + 0
                    for ti in t_idxs[1:-1]:
                        tags[ti] = 1 + 4 * ci + 1
                    tags[t_idxs[-1]] = 1 + 4 * ci + 2
            sdet_u8 = np.clip(np.round(compute_sdet_for_tokens(txt, tok_spans) * 255.0), 0, 255).astype(np.uint8)
            docs.append((np.asarray(ids, np.int32), tags, sdet_u8))
            if max_docs > 0 and len(docs) >= max_docs:
                break
    return docs


def decode_spans(tags):
    spans = []
    i, T = 0, len(tags)
    while i < T:
        v = int(tags[i])
        if v == 0:
            i += 1
            continue
        cat = (v - 1) // 4
        st = (v - 1) % 4
        if st == 3:
            j = i + 1
        elif st == 0:
            j = i + 1
            while j < T and int(tags[j]) > 0 and (int(tags[j]) - 1) // 4 == cat and (int(tags[j]) - 1) % 4 in (1, 2):
                j += 1
                if (int(tags[j - 1]) - 1) % 4 == 2:
                    break
        else:
            j = i + 1
        spans.append((i, j, cat))
        i = j
    return set(spans)


@torch.no_grad()
def diagnose_checkpoint(model, docs, tables, device, batch_size=64):
    canon_id, pref3, suff3, shape = tables
    pk = pack_pflp_windows(docs)
    N = pk["ids"].shape[0]
    ndoc = len(docs)
    core = model.core

    attn_w_by_k = {k: np.zeros((9, k + 1), dtype=np.float64) for k in (1, 2, 4)}
    attn_w_cnt = np.zeros(9, dtype=np.float64)
    shift_sum = np.zeros((9, 4), dtype=np.float64)
    shift_cnt = np.zeros(9, dtype=np.float64)

    doc_lp = {k: [np.zeros((len(docs[d][0]), 33), dtype=np.float32) for d in range(ndoc)] for k in (1, 2, 4)}
    win_to_segs = [[] for _ in range(N)]
    for w_i, st, en, d_i, off in pk["segs"]:
        win_to_segs[w_i].append((st, en, d_i, off))

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        B = i1 - i0
        ids_np = pk["ids"][i0:i1]
        seg_np = pk["seg"][i0:i1]
        tg_np = pk["tags"][i0:i1]
        vm_np = pk["vmask"][i0:i1]
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)

        ids = torch.from_numpy(ids_np).long().to(device)
        h_idx = torch.from_numpy(h_np).long().to(device)
        sdet = torch.from_numpy(pk["sdet"][i0:i1].astype(np.float32) * (1.0 / 255.0)).to(device)
        vm = torch.from_numpy(vm_np).to(device).unsqueeze(1).unsqueeze(2)
        am = build_amask_batch(torch.from_numpy(seg_np).to(device))

        x = model.proj(F.embedding(ids, model.emb_frozen)) + model.ortho_mlp(F.embedding(ids, model.ortho_frozen))
        x = x.transpose(1, 2).unsqueeze(2)
        em = model.engram(h_idx)
        e_eng = (em.sum(dim=1) * INV_SQRT8).transpose(1, 2).unsqueeze(2)
        e_det = sdet.transpose(1, 2).unsqueeze(2)
        e_mem = torch.cat([e_eng, e_det], dim=1) * vm

        h = l2_unit_norm_4d(x) * vm
        h = core.prelude(h, vm)
        h, _ = core.pre_gate(h, e_mem, vm)
        h0 = h
        states = [h0]

        for k in range(4):
            h = core.loop_gate(h, h0, k, vm)
            for blk, gt in zip(core.blocks, core.gates):
                h = blk(h, vm, am, B)
                h, _ = gt(h, e_mem, vm)
            states.append(h)

            # Cosine shift between states[k+1] and states[k]
            cos_sim = F.cosine_similarity(states[k + 1][:, :, 0, :], states[k][:, :, 0, :], dim=1).cpu().numpy()
            sh = 1.0 - cos_sim  # [B, W]
            valid = vm_np > 0.5
            cats_arr = np.where(tg_np == 0, 0, ((tg_np.astype(np.int32) - 1) // 4) + 1)
            for c_i in range(9):
                m_c = valid & (cats_arr == c_i)
                if m_c.any():
                    shift_sum[c_i, k] += float(sh[m_c].sum())
                    if k == 0:
                        shift_cnt[c_i] += float(m_c.sum())

            k1 = k + 1
            if k1 in (1, 2, 4):
                scores = torch.cat([core.attn_res.q_proj(s) for s in states], dim=1)  # [B, k1+1, 1, W]
                w_ar = F.softmax(scores, dim=1)
                stacked = torch.stack(states, dim=1)
                h_mix = l2_unit_norm_4d((stacked * w_ar.unsqueeze(2)).sum(dim=1)) * vm
                lp33, _, _, _, _ = core.head(h_mix, vm)
                lp_np = lp33.float()[:, :, 0, :].transpose(1, 2).cpu().numpy()
                for bi, w_i in enumerate(range(i0, i1)):
                    for st, en, d_i, off in win_to_segs[w_i]:
                        L = en - st
                        T_doc = doc_lp[k1][d_i].shape[0]
                        skip = 0 if off == 0 else min(16, L // 4)
                        p0 = off + skip
                        take = min(L - skip, T_doc - p0)
                        if take > 0:
                            doc_lp[k1][d_i][p0:p0 + take] = lp_np[bi, st + skip:st + skip + take]
                w_np = w_ar[:, :, 0, :].cpu().numpy()  # [B, k1+1, W]
                for c_i in range(9):
                    m_c = valid & (cats_arr == c_i)
                    if m_c.any():
                        for s_i in range(k1 + 1):
                            attn_w_by_k[k1][c_i, s_i] += float(w_np[:, s_i, :][m_c].sum())
                        if k1 == 4:
                            attn_w_cnt[c_i] += float(m_c.sum())

    fixed = {"k1_k2": 0, "k2_k4": 0, "k1_k4": 0}
    broken = {"k1_k2": 0, "k2_k4": 0, "k1_k4": 0}
    for d in range(ndoc):
        gold_sp = decode_spans(docs[d][1])
        s1 = decode_spans(model.crf.viterbi_decode_np(doc_lp[1][d]))
        s2 = decode_spans(model.crf.viterbi_decode_np(doc_lp[2][d]))
        s4 = decode_spans(model.crf.viterbi_decode_np(doc_lp[4][d]))

        def delta(sa, sb):
            tpa, tpb = sa & gold_sp, sb & gold_sp
            fpa, fpb = sa - gold_sp, sb - gold_sp
            return len(tpb - tpa) + len(fpa - fpb), len(tpa - tpb) + len(fpb - fpa)

        for key, (sa, sb) in [("k1_k2", (s1, s2)), ("k2_k4", (s2, s4)), ("k1_k4", (s1, s4))]:
            fx, br = delta(sa, sb)
            fixed[key] += fx
            broken[key] += br

    attn_w_sum = attn_w_by_k[4]
    cat_names = ["O"] + list(CATS)
    attn_res_by_k = {}
    for kk in (1, 2, 4):
        arr = attn_w_by_k[kk]
        attn_res_by_k[str(kk)] = {
            "overall": [round(float(x), 4) for x in arr.sum(axis=0) / max(attn_w_cnt.sum(), 1.0)],
            "by_cat": {
                c: [round(float(x / max(attn_w_cnt[i], 1.0)), 4) for x in arr[i]]
                for i, c in enumerate(cat_names)
            },
        }
    return {
        "n_docs": ndoc,
        "attn_res_overall": [round(float(x), 4) for x in attn_w_sum.sum(axis=0) / max(attn_w_cnt.sum(), 1.0)],
        "attn_res_pii": [round(float(x), 4) for x in attn_w_sum[1:].sum(axis=0) / max(attn_w_cnt[1:].sum(), 1.0)],
        "attn_res_by_cat": {
            c: [round(float(x / max(attn_w_cnt[i], 1.0)), 4) for x in attn_w_sum[i]]
            for i, c in enumerate(cat_names)
        },
        "attn_res_by_k": attn_res_by_k,
        "cos_shift_by_cat": {
            c: [round(float(x / max(shift_cnt[i], 1.0)), 5) for x in shift_sum[i]]
            for i, c in enumerate(cat_names)
        },
        "span_deltas": {
            k: {"fixed": fixed[k], "broken": broken[k], "net": fixed[k] - broken[k]}
            for k in ("k1_k2", "k2_k4", "k1_k4")
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prev-ckpt", default="train/checkpoints/pf_loop_c384_prev_final.pt")
    ap.add_argument("--calib", default="train/data/loop_calib.jsonl")
    ap.add_argument("--max-docs", type=int, default=2000)
    ap.add_argument("--out", default="train/data/loop_diagnostics.json")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    tables = (canon_id, pref3, suff3, shape)
    emb_f32 = load_teacher_embedding("model/model.safetensors")
    docs = encode_calib_jsonl(args.calib, max_docs=args.max_docs)
    print(f"Encoded {len(docs)} calib docs for loop diagnostics.", flush=True)

    out = {}
    m_cur = load_model(args.ckpt, emb_f32, ortho_f32, device)
    out["current"] = diagnose_checkpoint(m_cur, docs, tables, device)
    print("CURRENT:", json.dumps({k: v for k, v in out["current"].items() if k not in ("attn_res_by_cat", "cos_shift_by_cat")}, indent=2))

    if args.prev_ckpt and os.path.exists(args.prev_ckpt):
        m_prev = load_model(args.prev_ckpt, emb_f32, ortho_f32, device)
        out["previous_collapsed"] = diagnose_checkpoint(m_prev, docs, tables, device)
        print("PREVIOUS:", json.dumps({k: v for k, v in out["previous_collapsed"].items() if k not in ("attn_res_by_cat", "cos_shift_by_cat")}, indent=2))

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

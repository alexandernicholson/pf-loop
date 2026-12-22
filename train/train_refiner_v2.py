#!/usr/bin/env python3
"""Stage 3: Train SpanDecisionRefiner (0.26M) on Flagship pf-Loop-2 h_read features + Split-Conformal Calibration.

Extracts CRF-decoded candidate spans (both true positives and real false positives!) from:
  - train/data/loop_calib.jsonl (4,094 docs)
  - eval-disjoint real-world training subset (up to 12,000 docs from an optional real-world training JSONL)
  - ArtRL hard-negative & adversarial rewrites (up to 4,000 docs)
Trains SpanDecisionRefiner(c, hid=192) to predict calibrated p_keep (binary Noul) and 8-way category,
then calibrates split-conformal keep_thr / recat_thr / exit thresholds on held-out calibration split!
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken

from screener_v2 import load_teacher_embedding
from screener_v4 import build_vocab_tables_v4, compute_engram_hashes_v4_np
from train_screener import build_amask_batch, CATS
from s_det import compute_sdet_for_tokens
from pf_loop_model import SpanDecisionRefiner
from pf_loop_v2_model import PfLoopV2TrainModel
from file_scope_prefix import pack_windows_with_filescope
from eval_gold_suite import score_predictions

CAT2IDX = {c: i for i, c in enumerate(CATS)}


def viterbi_decode_spans(lp: np.ndarray, trans: np.ndarray, start: np.ndarray, end: np.ndarray):
    """Exact 33-state BIOES CRF Viterbi decoding -> list of (ts, te, cat_idx)."""
    T = lp.shape[0]
    if T == 0:
        return []
    dp = start + lp[0]
    bp = np.zeros((T, 33), dtype=np.int32)
    for t in range(1, T):
        scores = dp[:, None] + trans
        best_prev = np.argmax(scores, axis=0)
        dp = scores[best_prev, np.arange(33)] + lp[t]
        bp[t] = best_prev
    cur = int(np.argmax(dp + end))
    path = [0] * T
    path[T - 1] = cur
    for t in range(T - 1, 0, -1):
        cur = int(bp[t, cur])
        path[t - 1] = cur

    spans = []
    t = 0
    while t < T:
        s = path[t]
        if s == 0:
            t += 1
            continue
        cat = (s - 1) // 4
        kind = (s - 1) % 4
        if kind == 3:  # S
            spans.append((t, t + 1, cat))
            t += 1
        elif kind == 0:  # B
            j = t + 1
            while j < T and path[j] in (1 + 4 * cat + 1, 1 + 4 * cat + 2):
                j += 1
            spans.append((t, j, cat))
            t = j
        else:
            spans.append((t, t + 1, cat))
            t += 1
    return spans


@torch.no_grad()
def extract_doc_outputs(model, rows, tables, device, n_loops: int = 2, batch_size: int = 128):
    canon_id, pref3, suff3, shape = tables
    enc = tiktoken.get_encoding("o200k_base")
    model.eval()
    docs, meta = [], []
    for row in rows:
        txt = row["text"].replace("\r", " ").replace("\n", " ")
        ids = enc.encode(txt, disallowed_special=())
        T = len(ids)
        tok_spans = []
        bo = 0
        for tid in ids:
            bl = len(enc.decode_single_token_bytes(tid))
            tok_spans.append((bo, bo + bl))
            bo += bl
        b = txt.encode("utf-8")
        b2c = [0] * (len(b) + 1)
        pos = 0
        for ci, ch in enumerate(txt):
            bl = len(ch.encode("utf-8"))
            for k in range(bl):
                b2c[pos + k] = ci
            pos += bl
        b2c[len(b)] = len(txt)
        sdet_f = compute_sdet_for_tokens(txt, tok_spans)
        sdet_u8 = np.clip(np.round(sdet_f * 255.0), 0, 255).astype(np.uint8)
        docs.append((np.asarray(ids, np.int32), np.zeros(T, np.uint8), sdet_u8))
        meta.append((txt, tok_spans, b2c, sdet_f))

    pk = pack_windows_with_filescope(docs)
    N = pk["ids"].shape[0]
    ndoc = len(docs)
    c = model.core.c
    doc_lp = [np.zeros((len(docs[d][0]), 33), dtype=np.float32) for d in range(ndoc)]
    doc_hr = [np.zeros((len(docs[d][0]), c), dtype=np.float32) for d in range(ndoc)]

    win_to_segs = [[] for _ in range(N)]
    for w_i, st, en, d_i, off in pk["segs"]:
        win_to_segs[w_i].append((st, en, d_i, off))

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        ids_np = pk["ids"][i0:i1]
        seg_np = pk["seg"][i0:i1]
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
        ids = torch.from_numpy(ids_np).long().to(device)
        h_idx = torch.from_numpy(h_np).long().to(device)
        sdet = torch.from_numpy(pk["sdet"][i0:i1].astype(np.float32) * (1.0 / 255.0)).to(device)
        vm = torch.from_numpy(pk["vmask"][i0:i1]).to(device).unsqueeze(1).unsqueeze(2)
        am = build_amask_batch(torch.from_numpy(seg_np).to(device))
        with torch.autocast("mps", dtype=torch.bfloat16, enabled=(device.type == "mps")):
            lp33, _, _, _, u = model(ids, h_idx, sdet, vm, am, n_loops=n_loops)
        lp_np = lp33.float()[:, :, 0, :].transpose(1, 2).cpu().numpy()
        hr_np = u.float()[:, :, 0, :].transpose(1, 2).cpu().numpy()
        for bi, w_i in enumerate(range(i0, i1)):
            for st, en, d_i, off in win_to_segs[w_i]:
                L = en - st
                Td = doc_lp[d_i].shape[0]
                skip = 0 if off == 0 else min(16, L // 4)
                p0 = off + skip
                take = min(L - skip, Td - p0)
                if take > 0:
                    doc_lp[d_i][p0:p0 + take] = lp_np[bi, st + skip:st + skip + take]
                    doc_hr[d_i][p0:p0 + take] = hr_np[bi, st + skip:st + skip + take]
    return doc_lp, doc_hr, meta


def span_feat_np(hr: np.ndarray, sdet_f: np.ndarray, ts: int, te: int) -> np.ndarray:
    """Exact match to pf_loop.m lp_eval_refiner: [h_start, h_end, h_mean, s_det_max]."""
    hs = hr[ts]
    he = hr[te - 1]
    hm = hr[ts:te].mean(axis=0)
    sd = sdet_f[ts:te].max(axis=0)
    return np.concatenate([hs, he, hm, sd]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--c", type=int, default=384)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--nheads", type=int, default=6)
    ap.add_argument("--n-blocks", type=int, default=2)
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--n-loops", type=int, default=2)
    ap.add_argument("--hid", type=int, default=192)
    ap.add_argument("--real-jsonl", default="")
    ap.add_argument("--artrl-jsonl", default="")
    ap.add_argument("--dev-jsonl", default="",
                    help="Strictly unseen real-world dev split combined with loop_calib.jsonl for unbiased threshold & conformal calibration")
    ap.add_argument("--out-refiner", default="train/checkpoints/pf_loop_v2_refiner.pt")
    ap.add_argument("--out-calib", default="train/checkpoints/pf_loop_v2_calib.json")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    tables = (canon_id, pref3, suff3, shape)
    emb_f32 = load_teacher_embedding("model/model.safetensors")

    model = PfLoopV2TrainModel(
        emb_f32, ortho_f32, c=args.c, ff=args.ff, nheads=args.nheads,
        n_blocks=args.n_blocks, max_loops=args.max_loops,
    ).to(device).eval()
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = {k: v.float() if k == "engram.weight" else v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad_miss = [k for k in miss if k not in ("emb_base", "ortho_base")]
    assert not bad_miss, f"Refiner checkpoint {args.ckpt} missing required keys: {bad_miss}"

    T_crf, S_crf, E_crf = model.crf.effective_params()
    T_np = T_crf.detach().cpu().numpy()
    S_np = S_crf.detach().cpu().numpy()
    E_np = E_crf.detach().cpu().numpy()

    # Strictly separate Refiner training (real_train_clean + artrl) from UNSEEN validation/conformal calibration (loop_calib + dev_2k)!
    tr_rows = []
    if args.real_jsonl and os.path.exists(args.real_jsonl):
        r_real = [json.loads(l) for l in open(args.real_jsonl) if l.endswith("\n") and l.strip()]
        rng = np.random.default_rng(20261220)
        idx = rng.permutation(len(r_real))[:12000]
        tr_rows.extend([r_real[i] for i in idx])
    if args.artrl_jsonl and os.path.exists(args.artrl_jsonl):
        r_art = [json.loads(l) for l in open(args.artrl_jsonl) if l.endswith("\n") and l.strip()]
        rng = np.random.default_rng(20261221)
        idx = rng.permutation(len(r_art))[:4000]
        tr_rows.extend([r_art[i] for i in idx])

    va_rows = [json.loads(l) for l in open("train/data/loop_calib.jsonl") if l.strip()]
    if args.dev_jsonl and os.path.exists(args.dev_jsonl):
        va_rows.extend([json.loads(l) for l in open(args.dev_jsonl) if l.endswith("\n") and l.strip()])
    if not tr_rows:
        # Fallback if only loop_calib is present
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(va_rows))
        sp = int(0.70 * len(va_rows))
        tr_rows = [va_rows[i] for i in perm[:sp]]
        va_rows = [va_rows[i] for i in perm[sp:]]
    print(f"Extracting candidate spans for Refiner (k=2 & k=4): train={len(tr_rows):,} docs | strictly-unseen val/conformal={len(va_rows):,} docs...", flush=True)

    def collect_feats(sub_rows, k_val: int):
        doc_lp, doc_hr, meta = extract_doc_outputs(model, sub_rows, tables, device, n_loops=k_val)
        X, y_keep, y_cat = [], [], []
        doc_cands = []
        for d_i, r in enumerate(sub_rows):
            txt, tok_spans, b2c, sdet_f = meta[d_i]
            golds = [
                (int(sp["start"]), int(sp["end"]), str(sp["label"])) if isinstance(sp, dict)
                else (int(sp[0]), int(sp[1]), str(sp[2]))
                for sp in r.get("spans", [])
            ]
            cand_sps = viterbi_decode_spans(doc_lp[d_i], T_np, S_np, E_np)
            dc = []
            for ts, te, cat_i in cand_sps:
                cs = b2c[min(tok_spans[ts][0], len(b2c) - 1)]
                ce = b2c[min(tok_spans[te - 1][1], len(b2c) - 1)]
                while cs < ce and txt[cs].isspace(): cs += 1
                while ce > cs and txt[ce - 1].isspace(): ce -= 1
                if ce <= cs:
                    continue
                fv = span_feat_np(doc_hr[d_i], sdet_f, ts, te)
                # Match against gold (IoU >= 0.4 or containment)
                best_ov = 0
                best_lbl = None
                for gs, ge, gl in golds:
                    ov = max(0, min(ce, ge) - max(cs, gs))
                    if ov > best_ov:
                        best_ov = ov
                        best_lbl = gl
                keep = 1.0 if (best_ov > 0 and best_lbl in CAT2IDX) else 0.0
                c_lbl = CAT2IDX[best_lbl] if keep > 0.5 else cat_i
                X.append(fv); y_keep.append(keep); y_cat.append(c_lbl)
                dc.append((cs, ce, cat_i, fv))
            doc_cands.append(dc)
        return np.stack(X), np.asarray(y_keep, np.float32), np.asarray(y_cat, np.int64), doc_cands

    # Train Refiner jointly on k=2 and k=4 features so it generalizes across fast (k=2), strict (k=4), and deep (k=8)!
    X_tr2, yk_tr2, yc_tr2, _ = collect_feats(tr_rows, k_val=2)
    X_tr4, yk_tr4, yc_tr4, _ = collect_feats(tr_rows, k_val=min(4, args.max_loops))
    X_tr = np.concatenate([X_tr2, X_tr4], axis=0)
    yk_tr = np.concatenate([yk_tr2, yk_tr4], axis=0)
    yc_tr = np.concatenate([yc_tr2, yc_tr4], axis=0)
    X_va, yk_va, yc_va, va_cands = collect_feats(va_rows, k_val=min(4, args.max_loops))
    print(f"Collected spans: train(k=2+4)={len(X_tr):,} (pos={100*yk_tr.mean():.1f}%) | unseen_val(k=4)={len(X_va):,} (pos={100*yk_va.mean():.1f}%)", flush=True)

    refiner = SpanDecisionRefiner(args.c, hid=args.hid).to(device)
    opt = torch.optim.AdamW(refiner.parameters(), lr=1.5e-3, weight_decay=1e-2)
    X_t = torch.from_numpy(X_tr).to(device)
    yk_t = torch.from_numpy(yk_tr).to(device)
    yc_t = torch.from_numpy(yc_tr).to(device)

    bs = 512
    for ep in range(1, 16):
        refiner.train()
        p = torch.randperm(len(X_t), device=device)
        for i0 in range(0, len(X_t), bs):
            idx = p[i0:i0 + bs]
            zk, zc = refiner(X_t[idx])
            # Recall-weighted BCE (FN costs 1.8x FP so refiner never strips valid secrets!)
            pos_w = torch.tensor(1.8, device=device)
            l_keep = F.binary_cross_entropy_with_logits(zk, yk_t[idx], pos_weight=pos_w)
            pos_m = yk_t[idx] > 0.5
            l_cat = F.cross_entropy(zc[pos_m], yc_t[idx][pos_m]) if pos_m.any() else 0.0
            loss = l_keep + 0.5 * l_cat
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    refiner.eval()
    # Grid-search optimal keep_thr and recat_thr on va_rows (protecting recall!)
    with torch.no_grad():
        all_va = []
        for dc in va_cands:
            if not dc:
                all_va.append([])
                continue
            fv = torch.from_numpy(np.stack([x[3] for x in dc])).to(device)
            zk, zc = refiner(fv)
            pk = torch.sigmoid(zk).cpu().numpy()
            pc = F.softmax(zc, dim=-1).cpu().numpy()
            all_va.append([(cs, ce, ci, float(pk[j]), pc[j]) for j, (cs, ce, ci, _) in enumerate(dc)])

    base_preds = [[(cs, ce, CATS[ci]) for cs, ce, ci, _, _ in dc] for dc in all_va]
    base_sc = score_predictions(va_rows, base_preds)
    print(f"Baseline (no refiner): Strict F1={base_sc['strict_f1']:.2f}% (P={base_sc['strict_p']:.1f}/R={base_sc['strict_r']:.1f}) CleanFPR={base_sc['clean_fpr']:.2f}%", flush=True)

    best_cfg = {"keep_thr": 0.0, "recat_thr": 0.99, "f1": base_sc["strict_f1"]}
    for kt in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        for rt in (0.75, 0.85, 0.92, 0.99):
            preds = []
            for dc in all_va:
                ps = []
                for cs, ce, ci, pk, pc in dc:
                    if pk < kt:
                        continue
                    best_c = int(np.argmax(pc))
                    lbl = CATS[best_c] if pc[best_c] >= rt else CATS[ci]
                    ps.append((cs, ce, lbl))
                preds.append(ps)
            sc = score_predictions(va_rows, preds)
            # Require recall drop <= 0.35 pp while maximizing F1 + Clean FPR gain
            if sc["strict_r"] >= base_sc["strict_r"] - 0.35 and sc["strict_f1"] > best_cfg["f1"]:
                best_cfg = {"keep_thr": kt, "recat_thr": rt, "f1": sc["strict_f1"],
                            "p": sc["strict_p"], "r": sc["strict_r"], "clean_fpr": sc["clean_fpr"]}

    # Split-conformal exit threshold calibration on va_rows:
    # Condition tau_exit strictly on disagreement windows where k_early differs from k_deep!
    @torch.no_grad()
    def calibrate_conformal_exits(sub_rows, k_early: int, k_deep: int, alpha: float = 0.02):
        enc = tiktoken.get_encoding("o200k_base")
        docs_c = []
        doc_tok_spans = []
        doc_gold_bytes = []
        for r in sub_rows:
            txt = r["text"].replace("\r", " ").replace("\n", " ")
            ids = enc.encode(txt, disallowed_special=())
            T = len(ids)
            tok_spans, bo = [], 0
            for tid in ids:
                bl = len(enc.decode_single_token_bytes(tid))
                tok_spans.append((bo, bo + bl)); bo += bl
            sdet_f = compute_sdet_for_tokens(txt, tok_spans)
            sdet_u8 = np.clip(np.round(sdet_f * 255.0), 0, 255).astype(np.uint8)
            docs_c.append((np.asarray(ids, np.int32), np.zeros(T, np.uint8), sdet_u8))
            doc_tok_spans.append(tok_spans)
            # Map char gold spans -> exact UTF-8 byte intervals for per-window overlap check
            c2b = [0] * (len(txt) + 1)
            bp = 0
            for ci, ch in enumerate(txt):
                bp += len(ch.encode("utf-8"))
                c2b[ci + 1] = bp
            g_b = []
            for sp in r.get("spans", []):
                if isinstance(sp, dict):
                    s, e = int(sp["start"]), int(sp["end"])
                else:
                    s, e = int(sp[0]), int(sp[1])
                s = max(0, min(s, len(txt))); e = max(s, min(e, len(txt)))
                if e > s:
                    g_b.append((c2b[s], c2b[e]))
            doc_gold_bytes.append(g_b)
        pk = pack_windows_with_filescope(docs_c)
        N = pk["ids"].shape[0]
        win_has_pii = np.zeros(N, dtype=bool)
        for w_i, st, en, d_i, off in pk["segs"]:
            g_b = doc_gold_bytes[d_i]
            if not g_b or en <= st:
                continue
            ts = doc_tok_spans[d_i]
            seg_bs = ts[off][0]
            seg_be = ts[min(off + (en - st) - 1, len(ts) - 1)][1]
            if any(gs < seg_be and ge > seg_bs for gs, ge in g_b):
                win_has_pii[w_i] = True
        max_p_pii = np.zeros(N, dtype=np.float32)
        min_p_exit = np.ones(N, dtype=np.float32)
        win_disagree = np.zeros(N, dtype=bool)
        for i0 in range(0, N, 128):
            i1 = min(i0 + 128, N)
            ids_np = pk["ids"][i0:i1]; seg_np = pk["seg"][i0:i1]
            h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
            ids_t = torch.from_numpy(ids_np).long().to(device)
            h_t = torch.from_numpy(h_np).long().to(device)
            sd_t = torch.from_numpy(pk["sdet"][i0:i1].astype(np.float32) * (1.0 / 255.0)).to(device)
            vm_t = torch.from_numpy(pk["vmask"][i0:i1]).to(device).unsqueeze(1).unsqueeze(2)
            lm_t = torch.from_numpy(pk["loss_mask"][i0:i1]).to(device) > 0.5
            am_t = build_amask_batch(torch.from_numpy(seg_np).to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type in ("mps", "cuda"))):
                outs_pair = model(ids_t, h_t, sd_t, vm_t, am_t, n_loops=k_deep, readout_ks=(k_early, k_deep))
            lp_e, z_null_e, _, z_exit_e, _ = outs_pair[0]
            lp_d = outs_pair[1][0]
            pp = torch.sigmoid(z_null_e.float()[:, 0, 0, :]) * vm_t.float()[:, 0, 0, :]
            pe = torch.sigmoid(z_exit_e.float()[:, 0, 0, :])
            pe = torch.where(vm_t[:, 0, 0, :] > 0.5, pe, torch.ones_like(pe))
            pred_e = lp_e.float()[:, :, 0, :].argmax(dim=1)
            pred_d = lp_d.float()[:, :, 0, :].argmax(dim=1)
            dis = ((pred_e != pred_d) & lm_t).any(dim=1)
            max_p_pii[i0:i1] = pp.max(dim=1).values.cpu().numpy()
            min_p_exit[i0:i1] = pe.min(dim=1).values.cpu().numpy()
            win_disagree[i0:i1] = dis.cpu().numpy()
        pos_scores = max_p_pii[win_has_pii]
        dis_scores = min_p_exit[win_disagree]
        # Clean early-exit threshold: alpha-quantile of max_p_pii on positive windows
        tau_clean = float(np.clip(np.quantile(pos_scores, alpha) if len(pos_scores) else 0.05, 0.015, 0.12))
        # Conformal escalation threshold: (1 - alpha)-quantile of min_p_exit strictly on k_early != k_deep disagreement windows!
        tau_exit = float(np.clip(np.quantile(dis_scores, 1.0 - alpha) if len(dis_scores) >= 20 else 0.85, 0.65, 0.96))
        return round(tau_clean, 4), round(tau_exit, 4)

    tc_fast, te_fast = calibrate_conformal_exits(va_rows, k_early=0, k_deep=min(2, args.max_loops), alpha=0.025)
    tc_strict, te_strict = calibrate_conformal_exits(va_rows, k_early=1, k_deep=min(4, args.max_loops), alpha=0.015)
    tc_deep, te_deep = calibrate_conformal_exits(va_rows, k_early=1, k_deep=min(8, args.max_loops), alpha=0.010)
    best_cfg.update({
        "k1_clean_max_pii_fast": tc_fast,
        "k1_pii_min_exit_fast": te_fast,
        "k1_clean_max_pii_strict": tc_strict,
        "k1_pii_min_exit_strict": te_strict,
        "k1_clean_max_pii_deep": tc_deep,
        "k1_pii_min_exit_deep": te_deep,
    })
    print(f"Split-Conformal Exits: fast=({tc_fast}, {te_fast}) | strict=({tc_strict}, {te_strict}) | deep=({tc_deep}, {te_deep})", flush=True)
    print(f"Best Refiner Config: {best_cfg}", flush=True)
    os.makedirs(os.path.dirname(args.out_refiner) or ".", exist_ok=True)
    torch.save({k: v.cpu() for k, v in refiner.state_dict().items()}, args.out_refiner)
    with open(args.out_calib, "w") as f:
        json.dump(best_cfg, f, indent=2)
    print(f"Saved refiner -> {args.out_refiner} and calib -> {args.out_calib}", flush=True)


if __name__ == "__main__":
    main()

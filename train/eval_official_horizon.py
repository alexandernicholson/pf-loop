#!/usr/bin/env python3
"""Official evaluation harness for Horizon-Labs/pii-redactor-small (141M mmBERT-small).

Implements Horizon Labs' official inference & postprocessing specification from:
  - https://huggingface.co/Horizon-Labs/pii-redactor-small (README.md)
  - redact.py (PIIRedactor: aggregation_strategy="simple", stride=128, threshold=0.5,
    same-label merge across <=3 non-alpha chars, whitespace trimming)
  - code/pii/train_tok.py (max_len=512, stride=128, bfloat16)
  - code/pii/evaluate_pii.py (bfloat16, stride=128)
  - code/pii/build_pii_v0.py & llm_guard_conf.py (exact 29-entity taxonomy)

Differences vs generic train/eval_competitors.py:
  1. Complete audited 29-entity label map: fixes dropped MEDICAL_ID (-> account_number)
     and removes erroneous AGE -> private_date (Horizon's llm_guard_conf.py maps AGE -> O).
  2. Sliding-window inference (max_length=512, stride=128) instead of hard 512 truncation,
     recovering spans in long docs (CredData-35, Nemotron-PII-EN, Gretel-Finance).
  3. Softmax confidence thresholding (threshold=0.5) & mean-prob span scoring matching
     transformers' aggregation_strategy="simple" + Horizon's redact.py.
  4. redact.py same-label merge (gap <= 3 non-alpha chars) & whitespace trimming prior
     to canonical category mapping and merge_adjacent_spans().
  5. bfloat16 default on MPS (matching Horizon's train_tok.py & evaluate_pii.py).

Scoring matches train/eval_competitors.py identically:
  - UTF-8 byte offsets via char_to_byte_spans() / merge_adjacent_spans()
  - score_dataset() from train/eval_all_benchmarks.py (n_boot=200)
  - o200k_base tokens/s denominator & finalize_macro()
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_all_benchmarks import score_dataset
from eval_competitors import finalize_macro, load_eval_sets, merge_adjacent_spans
from eval_gold_suite import BENCHMARKS

MODEL_ID = "Horizon-Labs/pii-redactor-small"

# Complete audited mapping for all 29 entity types (59 BIO tags) in config.json.
# Verified against build_pii_v0.py, llm_guard_conf.py, AI4P_MAP, and SPY_MAP.
HORIZON_LABEL_MAP = {
    "ACCOUNT_ID": "account_number",
    "AGE": None,                 # llm_guard_conf.py: "O" (generic script mapped to private_date)
    "BANK_ACCOUNT": "account_number",
    "COORDINATE": "private_address",
    "CREDIT_CARD": "account_number",
    "CREDIT_CARD_CVV": "account_number",
    "DATE": "private_date",
    "DATE_OF_BIRTH": "private_date",
    "DEVICE_ID": None,           # llm_guard_conf.py: "O"; outside 8-cat taxonomy
    "DRIVER_LICENSE": "account_number",
    "EMAIL": "private_email",
    "IP_ADDRESS": "private_url",
    "LICENSE_NUMBER": "account_number",
    "LOCATION": "private_address",
    "MAC_ADDRESS": "private_url",
    "MEDICAL_ID": "account_number",  # FIX: dropped by map_label_generic in eval_competitors.py
    "NATIONAL_ID": "account_number",
    "ORGANIZATION": None,        # outside 8-cat taxonomy
    "PASSPORT": "account_number",
    "PASSWORD": "secret",
    "PERSON": "private_person",
    "PHONE": "private_phone",
    "POSTCODE": "private_address",
    "SECRET": "secret",
    "STREET_ADDRESS": "private_address",
    "TAX_ID": "account_number",
    "URL": "private_url",
    "USERNAME": "private_person",  # matches AI4P_MAP, SPY_MAP, llm_guard_conf.py
    "VEHICLE_ID": None,          # llm_guard_conf.py: "O"; outside 8-cat taxonomy
}


def redact_py_postprocess(text: str, raw_ents: list, threshold: float = 0.5) -> list:
    """Exact postprocessing from Horizon-Labs/pii-redactor-small redact.py PIIRedactor.entities()."""
    if not raw_ents:
        return []
    raw = sorted(raw_ents, key=lambda e: (int(e["start"]), int(e["end"])))
    # Merge same-label pieces separated only by <=3 non-alpha chars (e.g. "+49 30 1234567")
    out = []
    for e in raw:
        s, t = int(e["start"]), int(e["end"])
        lbl = e["entity_group"]
        sc = float(e["score"])
        if (
            out
            and out[-1]["entity_group"] == lbl
            and s - out[-1]["end"] <= 3
            and not any(c.isalpha() for c in text[max(0, out[-1]["end"]):max(0, s)])
        ):
            out[-1]["end"] = max(out[-1]["end"], t)
            out[-1]["score"] = max(out[-1]["score"], sc)
        else:
            out.append({"entity_group": lbl, "start": s, "end": t, "score": sc})
    res = []
    n = len(text)
    for e in out:
        s = max(0, min(e["start"], n))
        t = max(0, min(e["end"], n))
        while s < t and text[s].isspace():
            s += 1
        while t > s and text[t - 1].isspace():
            t -= 1
        if e["score"] >= threshold and t > s:
            res.append({"entity_group": e["entity_group"], "start": s, "end": t, "score": e["score"]})
    return res


def entities_to_pf_spans(text: str, raw_ents: list, threshold: float, label_map: dict) -> list:
    """Apply redact.py postprocessing, map to pf's 8 categories, merge adjacent, convert to UTF-8 bytes."""
    ents = redact_py_postprocess(text, raw_ents, threshold=threshold)
    mapped = []
    for e in ents:
        cat = label_map.get(e["entity_group"])
        if cat is not None:
            mapped.append((e["start"], e["end"], cat))
    return merge_adjacent_spans(text, mapped)


def _decode_doc_tokens_simple(token_recs: list, id2label: dict) -> list:
    """Match transformers TokenClassificationPipeline aggregation_strategy='simple' on one doc.

    token_recs: sorted list of (char_start, char_end, pred_id, score).
    """
    ents = []
    cur_grp = None
    cur_s = -1
    cur_e = -1
    cur_scores = []

    def flush():
        nonlocal cur_grp, cur_s, cur_e, cur_scores
        if cur_grp is not None:
            ents.append({
                "entity_group": cur_grp,
                "start": cur_s,
                "end": cur_e,
                "score": float(sum(cur_scores) / len(cur_scores)),
            })
            cur_grp = None
            cur_scores = []

    for s, e, pid, sc in token_recs:
        if e <= s:
            continue
        lbl = id2label.get(int(pid), "O")
        if lbl == "O" or not lbl:
            flush()
            continue
        if lbl.startswith("B-"):
            bi, grp = "B", lbl[2:]
        elif lbl.startswith("I-"):
            bi, grp = "I", lbl[2:]
        else:
            bi, grp = "I", lbl
        # Match HF simple strategy: B- starts a new entity; I- continues matching group.
        if cur_grp is not None and bi == "I" and grp == cur_grp:
            cur_e = max(cur_e, e)
            cur_scores.append(sc)
        else:
            flush()
            cur_grp = grp
            cur_s, cur_e = s, e
            cur_scores = [sc]
    flush()
    return ents


def predict_batched_sliding(
    texts: list,
    tok,
    mdl,
    id2label: dict,
    device: str,
    batch_size: int = 32,
    max_length: int = 512,
    stride: int = 128,
) -> list:
    """True batched sliding-window inference matching HF pipeline(aggregation_strategy='simple', stride=128)."""
    enc = tok(
        texts,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )
    all_ids = enc["input_ids"]
    all_att = enc["attention_mask"]
    all_offs = enc["offset_mapping"]
    sample_map = enc["overflow_to_sample_mapping"]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    # Group windows by document for overlap resolution, while sorting by length for minimal padding.
    n_win = len(all_ids)
    order = sorted(range(n_win), key=lambda i: len(all_ids[i]))

    # doc_idx -> {(char_start, char_end): (best_margin, pred_id, prob)}
    doc_tok_best = [{} for _ in range(len(texts))]

    with torch.no_grad():
        for i0 in range(0, n_win, batch_size):
            idxs = order[i0:i0 + batch_size]
            L = max(len(all_ids[i]) for i in idxs)
            bs = len(idxs)
            input_ids = torch.full((bs, L), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((bs, L), dtype=torch.long)
            for bi, wi in enumerate(idxs):
                ids = all_ids[wi]
                n = len(ids)
                input_ids[bi, :n] = torch.tensor(ids, dtype=torch.long)
                attention_mask[bi, :n] = 1
            logits = mdl(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            ).logits
            probs = torch.softmax(logits.float(), dim=-1)
            scores_t, pred_ids_t = probs.max(dim=-1)
            scores_np = scores_t.cpu().numpy()
            pred_ids_np = pred_ids_t.cpu().numpy()

            for bi, wi in enumerate(idxs):
                di = sample_map[wi]
                offs = all_offs[wi]
                wlen = len(offs)
                best_map = doc_tok_best[di]
                # Track first/last valid content token index so center-most window wins in stride overlaps.
                valid_pos = [ti for ti, (os_, oe_) in enumerate(offs) if oe_ > os_]
                if not valid_pos:
                    continue
                lo_p, hi_p = valid_pos[0], valid_pos[-1]
                for ti in valid_pos:
                    os_, oe_ = int(offs[ti][0]), int(offs[ti][1])
                    key = (os_, oe_)
                    margin = min(ti - lo_p, hi_p - ti)
                    prev = best_map.get(key)
                    if prev is None or margin > prev[0]:
                        best_map[key] = (margin, int(pred_ids_np[bi, ti]), float(scores_np[bi, ti]))

    out_ents = []
    for di in range(len(texts)):
        recs = [(s, e, pid, sc) for (s, e), (_, pid, sc) in doc_tok_best[di].items()]
        recs.sort(key=lambda x: (x[0], x[1]))
        out_ents.append(_decode_doc_tokens_simple(recs, id2label))
    return out_ents


def resolve_dtype(name: str, device: str):
    if device == "cpu":
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def main():
    ap = argparse.ArgumentParser(description="Official Horizon-Labs/pii-redactor-small evaluation harness")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--backend", choices=["batched", "pipeline"], default="batched",
                    help="batched: fast true-batched sliding-window equivalent of redact.py; "
                         "pipeline: literal transformers.pipeline('token-classification', ...)")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16",
                    help="Horizon train_tok.py & evaluate_pii.py use bfloat16")
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512,
                    help="Window size (512 matches Horizon train_tok.py; 2048 matches evaluate_pii.py)")
    ap.add_argument("--stride", type=int, default=128,
                    help="Overlap stride (128 matches Horizon redact.py & train_tok.py)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Confidence threshold (0.5 matches Horizon redact.py default)")
    ap.add_argument("--no-creddata", action="store_true")
    ap.add_argument("--keep-age", action="store_true",
                    help="Ablation only: map AGE -> private_date like legacy eval_competitors.py")
    ap.add_argument("--smoke", type=int, default=0,
                    help="Run only first N docs per benchmark for quick verification")
    ap.add_argument("--out-json", default="train/data/official_horizon_results.json")
    ap.add_argument("--key", default="horizon_official")
    args = ap.parse_args()

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = args.device
    dtype = resolve_dtype(args.dtype, device)

    label_map = dict(HORIZON_LABEL_MAP)
    if args.keep_age:
        label_map["AGE"] = "private_date"

    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    print(f"[Horizon Official] model={args.model} backend={args.backend} device={device} dtype={dtype}", flush=True)
    print(f"  max_length={args.max_length} stride={args.stride} batch_size={args.batch_size} "
          f"threshold={args.threshold} keep_age={args.keep_age}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.model_max_length = args.max_length

    if args.backend == "pipeline":
        nlp = pipeline(
            "token-classification",
            model=args.model,
            tokenizer=tok,
            aggregation_strategy="simple",
            device=device,
            stride=args.stride,
            dtype=dtype,
            batch_size=args.batch_size,
        )
        mdl = nlp.model
    else:
        mdl = AutoModelForTokenClassification.from_pretrained(args.model, dtype=dtype).to(device).eval()
        nlp = None

    id2label = {int(k): v for k, v in mdl.config.id2label.items()}
    # Verify every label in config.json is explicitly accounted for in HORIZON_LABEL_MAP.
    base_labels = sorted({v.split("-", 1)[-1] for v in id2label.values() if v != "O"})
    missing = [l for l in base_labels if l not in label_map]
    assert not missing, f"Unmapped Horizon labels in config.json: {missing}"
    n_active = sum(1 for l in base_labels if label_map[l] is not None)
    print(f"  Audited labels: {n_active}/{len(base_labels)} active ({len(id2label)} BIO tags, 0 unmapped)", flush=True)
    n_params = sum(p.numel() for p in mdl.parameters())

    sets = load_eval_sets(include_creddata=not args.no_creddata)
    if args.smoke > 0:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        trimmed = []
        for bn, texts, golds, _ in sets:
            t_s = texts[:args.smoke]
            g_s = golds[:args.smoke]
            tok_s = sum(len(enc.encode(x, disallowed_special=())) for x in t_s)
            trimmed.append((bn, t_s, g_s, tok_s))
        sets = trimmed
        print(f"  [SMOKE MODE] {args.smoke} docs/benchmark", flush=True)

    # Warmup once on MPS/CUDA
    warm_texts = sets[0][1][:min(4, len(sets[0][1]))]
    if args.backend == "pipeline":
        _ = nlp(warm_texts)
    else:
        _ = predict_batched_sliding(warm_texts, tok, mdl, id2label, device,
                                    batch_size=args.batch_size, max_length=args.max_length, stride=args.stride)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()

    res = {
        "model_id": args.model,
        "params": n_params,
        "config": {
            "backend": args.backend,
            "device": device,
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "stride": args.stride,
            "threshold": args.threshold,
            "aggregation_strategy": "simple",
            "keep_age": args.keep_age,
            "smoke_n": args.smoke,
        },
        "benchmarks": {},
    }

    for bname, texts, golds, tot_tok in sets:
        t0 = time.perf_counter()
        if args.backend == "pipeline":
            raw_list = nlp(texts)
        else:
            raw_list = predict_batched_sliding(
                texts, tok, mdl, id2label, device,
                batch_size=args.batch_size, max_length=args.max_length, stride=args.stride,
            )
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        preds = [entities_to_pf_spans(txt, ents, args.threshold, label_map) for txt, ents in zip(texts, raw_list)]
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        res["benchmarks"][bname] = sc
        print(
            f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
            f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.2f}s)",
            flush=True,
        )

    res = finalize_macro(res)
    print(f"==> macro_5gold: {res.get('macro_5gold')}", flush=True)

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json) as f:
                out = json.load(f)
        except Exception:
            out = {}
    out[args.key] = res
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {args.out_json} (key={args.key})", flush=True)


if __name__ == "__main__":
    main()

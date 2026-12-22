#!/usr/bin/env python3
"""Official evaluation harness for NVIDIA GLiNER-PII (nvidia/gliner-PII).

Key differences vs the generic 10-prompt harness in train/eval_competitors.py:
  1. Uses the exact 54-label snake_case taxonomy from nvidia/Nemotron-PII
     (the training dataset of nvidia/gliner-PII), rather than 10 ad-hoc phrases.
     Unmapped Nemotron-PII labels (company_name, date, date_time, occupation,
     etc.) remain in the prompt as competing negative classes, preventing
     false-positive bleed into our 8 canonical categories.
  2. Maps labels directly via pf's canonical taxonomy from train/build_gold_eval.py
     (31 primary 8-category labels + 4 adjacent address-context labels: city,
     state, county, country attached only within <=4 separator chars of a primary
     street_address/postcode/coordinate span).
  3. Uses nvidia/gliner-PII's model-card evaluation threshold (threshold=0.3)
     and NeMo-Guardrails GLiNERRequest defaults (chunk_length=384 words,
     overlap=128 words, flat_ner=False) instead of txt[:2048] char truncation.
  4. Runs UniEncoderSpanGLiNER (microsoft/deberta-v3-large backbone, 445.5M params)
     in FP16 on Apple MPS using the non-deprecated GLiNER.inference() API with
     length-bucketed batching (exact same outputs, avoids excessive padding).
  5. Reuses exact UTF-8 byte-offset scoring, merge_adjacent_spans, score_dataset,
     finalize_macro, and o200k_base tok/s denominator from train/eval_competitors.py.

Note on torch >= 2.16 compatibility:
  gliner 0.2.30 touches torch.jit.script during import, so we apply the no-op
  shim before importing gliner.

Usage (from repo root):
  # Smoke test (25 docs per suite)
  python3 train/eval_official_gliner_nv.py --smoke 25 --out-json /tmp/gliner_nv_smoke.json

  # Full uncontended eval across 5-Gold + CredData-35
  python3 train/eval_official_gliner_nv.py --out-json train/data/official_gliner_nv.json
"""
import argparse
import json
import os
import re
import sys
import time
import warnings

import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_all_benchmarks import score_dataset
from eval_competitors import finalize_macro, load_eval_sets, merge_adjacent_spans

MODEL_ID = "nvidia/gliner-PII"

# All 54 unique entity labels verified across nvidia/Nemotron-PII train & test splits.
# 31 map directly to pf's 8 canonical categories (matching train/build_gold_eval.py).
NEMOTRON_8CAT_MAP = {
    # private_person
    "first_name": "private_person",
    "last_name": "private_person",
    "user_name": "private_person",
    # private_address
    "street_address": "private_address",
    "postcode": "private_address",
    "coordinate": "private_address",
    # private_date
    "date_of_birth": "private_date",
    # private_email
    "email": "private_email",
    # private_phone
    "phone_number": "private_phone",
    "fax_number": "private_phone",
    # private_url
    "url": "private_url",
    "ipv4": "private_url",
    "ipv6": "private_url",
    # account_number
    "account_number": "account_number",
    "bank_routing_number": "account_number",
    "swift_bic": "account_number",
    "credit_debit_card": "account_number",
    "ssn": "account_number",
    "tax_id": "account_number",
    "customer_id": "account_number",
    "employee_id": "account_number",
    "medical_record_number": "account_number",
    "health_plan_beneficiary_number": "account_number",
    "certificate_license_number": "account_number",
    "unique_id": "account_number",
    "mac_address": "account_number",
    # secret
    "api_key": "secret",
    "password": "secret",
    "pin": "secret",
    "cvv": "secret",
    "http_cookie": "secret",
}

# Attached ONLY when adjacent (<=4 separator chars) to a primary private_address span,
# matching train/build_gold_eval.py ADDR_CONTEXT_LABELS verbatim.
ADDR_CONTEXT_LABELS = {"city", "state", "county", "country"}

# Remaining 19 Nemotron-PII labels retained in the 54-label prompt as negative distractors
# (prevents company_name -> user_name, date -> date_of_birth, etc.).
NEMOTRON_OTHER_LABELS = [
    "age",
    "biometric_identifier",
    "blood_type",
    "company_name",
    "date",
    "date_time",
    "device_identifier",
    "education_level",
    "employment_status",
    "gender",
    "language",
    "license_plate",
    "occupation",
    "political_view",
    "race_ethnicity",
    "religious_belief",
    "sexuality",
    "time",
    "vehicle_identifier",
]

ALL_NEMOTRON_54 = sorted(
    set(NEMOTRON_8CAT_MAP.keys()) | ADDR_CONTEXT_LABELS | set(NEMOTRON_OTHER_LABELS)
)
PRIMARY_NEMOTRON_31 = sorted(NEMOTRON_8CAT_MAP.keys())

assert len(NEMOTRON_8CAT_MAP) == 31
assert len(ALL_NEMOTRON_54) == 54

_WORD_RE = re.compile(r"\S+")


def chunk_text_words(text: str, chunk_length: int, overlap: int):
    """Split text into overlapping word-window chunks with exact char offsets."""
    if chunk_length <= 0:
        return [(0, text)]
    spans = [m.span() for m in _WORD_RE.finditer(text)]
    if len(spans) <= chunk_length:
        return [(0, text)]
    step = max(1, chunk_length - max(0, overlap))
    chunks = []
    i = 0
    while i < len(spans):
        j = min(i + chunk_length, len(spans))
        cs = spans[i][0]
        ce = spans[j - 1][1]
        chunks.append((cs, text[cs:ce]))
        if j >= len(spans):
            break
        i += step
    return chunks


def dedup_chunk_entities(entities):
    """Deduplicate overlapping chunk predictions by (start, end, label), keeping max score."""
    if len(entities) <= 1:
        return entities
    best = {}
    for e in entities:
        key = (int(e["start"]), int(e["end"]), e.get("label", ""))
        prev = best.get(key)
        if prev is None or float(e.get("score", 0.0)) > float(prev.get("score", 0.0)):
            best[key] = e
    return sorted(best.values(), key=lambda x: (int(x["start"]), int(x["end"])))


def decode_nemotron_spans(text: str, ents, attach_addr_ctx: bool = True):
    """Map Nemotron-PII entity predictions into canonical UTF-8 byte spans."""
    primary = []
    addr_ctx = []
    for e in ents:
        lb = str(e.get("label", "")).strip().lower()
        s, en = int(e["start"]), int(e["end"])
        if lb in NEMOTRON_8CAT_MAP:
            primary.append((s, en, NEMOTRON_8CAT_MAP[lb]))
        elif attach_addr_ctx and lb in ADDR_CONTEXT_LABELS:
            addr_ctx.append((s, en, "private_address"))

    if attach_addr_ctx and addr_ctx and any(p[2] == "private_address" for p in primary):
        pool = [p for p in primary if p[2] == "private_address"]
        rem = list(addr_ctx)
        changed = True
        while changed:
            changed = False
            nxt = []
            for a in rem:
                attached = False
                for p in pool:
                    gap = max(a[0] - p[1], p[0] - a[1])
                    if gap <= 4:
                        between = text[min(p[1], a[1]):max(p[0], a[0])] if gap > 0 else ""
                        if all(ch in " ,\n\t-/()　、" for ch in between):
                            pool.append(a)
                            primary.append(a)
                            attached = True
                            changed = True
                            break
                if not attached:
                    nxt.append(a)
            rem = nxt

    return merge_adjacent_spans(text, primary)


def predict_chunked_bucketed(
    mdl,
    texts,
    labels,
    threshold: float,
    flat_ner: bool,
    batch_size: int,
    chunk_length: int,
    overlap: int,
):
    """Run GLiNER.inference() over overlapping word chunks with length-bucketed batching."""
    chunk_texts = []
    chunk_meta = []  # (doc_idx, char_offset)
    for di, txt in enumerate(texts):
        for cs, sub in chunk_text_words(txt, chunk_length, overlap):
            chunk_texts.append(sub)
            chunk_meta.append((di, cs))

    # Sort chunks by length to minimize DeBERTa-v3 quadratic padding waste.
    order = sorted(range(len(chunk_texts)), key=lambda i: len(chunk_texts[i]))
    sorted_texts = [chunk_texts[i] for i in order]

    sorted_outs = mdl.inference(
        sorted_texts,
        labels,
        flat_ner=flat_ner,
        threshold=threshold,
        batch_size=batch_size,
    )

    doc_ents = [[] for _ in range(len(texts))]
    for orig_idx, ents in zip(order, sorted_outs):
        di, cs = chunk_meta[orig_idx]
        if cs == 0:
            doc_ents[di].extend(ents)
        else:
            for e in ents:
                shifted = dict(e)
                shifted["start"] = int(e["start"]) + cs
                shifted["end"] = int(e["end"]) + cs
                doc_ents[di].append(shifted)

    return [dedup_chunk_entities(es) if len(es) > 1 else es for es in doc_ents]


def resolve_dtype(name: str, device: str):
    if device == "cpu" and name in ("fp16", "bf16"):
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def main():
    ap = argparse.ArgumentParser(description="Official nvidia/gliner-PII evaluation harness")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--labels-mode", choices=("nemotron54", "nemotron31"), default="nemotron54")
    ap.add_argument("--threshold", type=float, default=0.3,
                    help="Model-card evaluation threshold is 0.3 (usage snippet shows 0.5)")
    ap.add_argument("--flat-ner", action="store_true",
                    help="Use flat NER (GLiNER lib default). Omitted = False (NeMo-Guardrails default).")
    ap.add_argument("--no-addr-ctx", action="store_true",
                    help="Disable attaching adjacent city/state/county/country to primary address spans.")
    ap.add_argument("--chunk-length", type=int, default=384,
                    help="Word window size (NeMo-Guardrails & gliner_config max_len default: 384).")
    ap.add_argument("--overlap", type=int, default=128,
                    help="Word overlap between consecutive chunks (NeMo-Guardrails default: 128).")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    ap.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    ap.add_argument("--onnx", action="store_true",
                    help="Load via ONNX Runtime if onnxruntime is installed.")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--no-creddata", action="store_true")
    ap.add_argument("--smoke", type=int, default=0,
                    help="Limit each benchmark to first N docs for quick verification (0 = full).")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out-json", default="train/data/official_gliner_nv.json")
    ap.add_argument("--key", default="gliner_nv_official")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    from gliner import GLiNER

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    dtype = resolve_dtype(args.dtype, device)
    labels = ALL_NEMOTRON_54 if args.labels_mode == "nemotron54" else PRIMARY_NEMOTRON_31
    flat_ner = bool(args.flat_ner)
    attach_addr_ctx = not args.no_addr_ctx

    print(
        f"[Official GLiNER-PII] Loading {args.model_id} "
        f"(device={device}, dtype={dtype}, labels={args.labels_mode}/{len(labels)}, "
        f"thr={args.threshold}, flat_ner={flat_ner}, addr_ctx={attach_addr_ctx}, "
        f"chunk={args.chunk_length}/{args.overlap}, bs={args.batch_size}, onnx={args.onnx})...",
        flush=True,
    )

    if args.onnx:
        mdl = GLiNER.from_pretrained(
            args.model_id,
            load_onnx_model=True,
            local_files_only=args.local_files_only,
        )
        n_params = 445_463_040
    else:
        mdl = GLiNER.from_pretrained(args.model_id, local_files_only=args.local_files_only)
        mdl = mdl.to(device=device, dtype=dtype).eval()
        n_params = sum(p.numel() for p in mdl.parameters())

    print(
        f"  Loaded {type(mdl).__name__} | params={n_params:,} | "
        f"config(max_len={mdl.config.max_len}, max_types={mdl.config.max_types}, max_width={mdl.config.max_width})",
        flush=True,
    )

    sets = load_eval_sets(include_creddata=not args.no_creddata)
    if args.smoke > 0:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        trimmed = []
        for bname, texts, golds, _ in sets:
            ts = texts[:args.smoke]
            gs = golds[:args.smoke]
            tok_n = sum(len(enc.encode(t, disallowed_special=())) for t in ts)
            trimmed.append((bname, ts, gs, tok_n))
        sets = trimmed
        print(f"  Smoke mode: first {args.smoke} docs per benchmark.", flush=True)

    # Warmup outside timed loop
    if sets:
        warm_txts = sets[0][1][:min(4, len(sets[0][1]))]
        _ = mdl.inference(
            warm_txts,
            labels,
            flat_ner=flat_ner,
            threshold=args.threshold,
            batch_size=min(args.batch_size, len(warm_txts)),
        )
        if device == "mps" and not args.onnx:
            torch.mps.synchronize()

    entry = {
        "model_id": args.model_id,
        "harness": (
            f"official_{args.labels_mode}_t{args.threshold:.2f}_"
            f"{'flat' if flat_ner else 'nest'}_chunk{args.chunk_length}_ov{args.overlap}_{args.dtype}"
        ),
        "params": n_params,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "onnx": bool(args.onnx),
        "labels_mode": args.labels_mode,
        "n_labels": len(labels),
        "labels": labels,
        "threshold": args.threshold,
        "flat_ner": flat_ner,
        "attach_addr_ctx": attach_addr_ctx,
        "chunk_length": args.chunk_length,
        "overlap": args.overlap,
        "batch_size": args.batch_size,
        "smoke_n": args.smoke,
        "benchmarks": {},
    }

    for bname, texts, golds, tot_tok in sets:
        t0 = time.perf_counter()
        doc_ents = predict_chunked_bucketed(
            mdl,
            texts,
            labels,
            threshold=args.threshold,
            flat_ner=flat_ner,
            batch_size=args.batch_size,
            chunk_length=args.chunk_length,
            overlap=args.overlap,
        )
        preds = [
            decode_nemotron_spans(t, es, attach_addr_ctx=attach_addr_ctx)
            for t, es in zip(texts, doc_ents)
        ]
        if device == "mps" and not args.onnx:
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=args.n_boot)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        entry["benchmarks"][bname] = sc
        print(
            f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
            f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | "
            f"{tps/1e3:6.1f}k tok/s ({wall:.1f}s)",
            flush=True,
        )

    entry = finalize_macro(entry)
    print(f"==> macro_5gold: {entry.get('macro_5gold')}", flush=True)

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
    out[args.key] = entry
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"==> Saved to {args.out_json} under key '{args.key}'", flush=True)


if __name__ == "__main__":
    main()

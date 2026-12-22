#!/usr/bin/env python3
"""Official evaluation harness for Fastino GLiNER2-PII (fastino/gliner2-privacy-filter-PII-multi).

Follows the official model card (README.md) and technical report (arXiv:2605.09973v1, Table 1):
  - API       : GLiNER2.from_pretrained("fastino/gliner2-privacy-filter-PII-multi")
                + batch_extract_entities_long(..., include_spans=True, include_confidence=True,
                  threshold=0.5, chunk_size=384, chunk_overlap=64)
  - Taxonomy  : Exact 42 fine-grained snake_case PII labels from Table 1 (not generic prompts).
  - Long docs : Native gliner2 overlapping word-window chunking instead of txt[:2048] truncation.
  - Precision : FP16 on Apple Silicon MPS (parity-faithful to FP32; avoids BF16 score drift on
                mDeBERTa-v3-base relative-position attention).

Scoring matches train/eval_competitors.py and train/eval_all_benchmarks.py identically
(same load_eval_sets sanitization, merge_adjacent_spans UTF-8 byte conversion, score_dataset
metrics, finalize_macro aggregation, and o200k_base tok/s denominator).
"""
import argparse
import json
import os
import sys
import time

import tiktoken
import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gold_suite import BENCHMARKS
from eval_all_benchmarks import score_dataset
from eval_competitors import finalize_macro, load_eval_sets, merge_adjacent_spans

MODEL_ID = "fastino/gliner2-privacy-filter-PII-multi"

# Exact 42 PII labels from the official model card and arXiv:2605.09973v1 (Table 1),
# deterministically mapped into our 8 canonical categories.
# Note: The 42-label taxonomy has no dedicated `url` label (only `ip_address`).
OFFICIAL_42_MAP = {
    # Person / identity (6)
    "person": "private_person",
    "full_name": "private_person",
    "first_name": "private_person",
    "middle_name": "private_person",
    "last_name": "private_person",
    "date_of_birth": "private_date",
    # Contact / location (8)
    "email": "private_email",
    "phone_number": "private_phone",
    "address": "private_address",
    "street_address": "private_address",
    "city": "private_address",
    "state_or_region": "private_address",
    "postal_code": "private_address",
    "country": "private_address",
    # Government / tax identifiers (7)
    "government_id": "account_number",
    "national_id_number": "account_number",
    "passport_number": "account_number",
    "drivers_license_number": "account_number",
    "license_number": "account_number",
    "tax_id": "account_number",
    "tax_number": "account_number",
    # Banking / payment (8)
    "bank_account": "account_number",
    "account_number": "account_number",
    "routing_number": "account_number",
    "iban": "account_number",
    "payment_card": "account_number",
    "card_number": "account_number",
    "card_expiry": "private_date",
    "card_cvv": "secret",
    # Digital identity (4)
    "username": "private_person",
    "ip_address": "private_url",
    "account_id": "account_number",
    "sensitive_account_id": "account_number",
    # Secrets / credentials (5)
    "password": "secret",
    "secret": "secret",
    "api_key": "secret",
    "access_token": "secret",
    "recovery_code": "secret",
    # Sensitive dates (4)
    "sensitive_date": "private_date",
    "document_date": "private_date",
    "expiration_date": "private_date",
    "transaction_date": "private_date",
}

assert len(OFFICIAL_42_MAP) == 42, f"Expected 42 official labels, got {len(OFFICIAL_42_MAP)}"

SCHEMAS = {
    "official42": OFFICIAL_42_MAP,
    "official42_url": {**OFFICIAL_42_MAP, "url": "private_url"},
    "coarse32": {
        k: v
        for k, v in OFFICIAL_42_MAP.items()
        if k
        not in (
            "first_name",
            "middle_name",
            "last_name",
            "city",
            "state_or_region",
            "postal_code",
            "country",
            "document_date",
            "transaction_date",
            "expiration_date",
        )
    },
}


def slice_eval_sets_for_smoke(sets, smoke_n: int):
    """Slice each benchmark to the first smoke_n docs and recompute exact o200k_base token count."""
    enc = tiktoken.get_encoding("o200k_base")
    out = []
    for bname, texts, golds, _ in sets:
        st = texts[:smoke_n]
        sg = golds[:smoke_n]
        tot_tok = sum(len(enc.encode(t, disallowed_special=())) for t in st)
        out.append((bname, st, sg, tot_tok))
    return out


def extract_spans_from_result(text: str, result: dict, label_map: dict):
    """Convert a gliner2 formatted entity dict into validated char spans (start, end, cat)."""
    raw = []
    ents = result.get("entities", result) if isinstance(result, dict) else {}
    if not isinstance(ents, dict):
        return raw
    n = len(text)
    for lb, items in ents.items():
        cat = label_map.get(lb)
        if not cat or not isinstance(items, list):
            continue
        for it in items:
            if isinstance(it, dict) and "start" in it and "end" in it:
                s = max(0, min(int(it["start"]), n))
                e = max(0, min(int(it["end"]), n))
                if e > s:
                    raw.append((s, e, cat))
            elif isinstance(it, str) and it:
                idx = text.find(it)
                if idx >= 0:
                    raw.append((idx, idx + len(it), cat))
    return raw


def evaluate_gliner2_official(
    sets,
    schema_name: str = "official42",
    threshold: float = 0.5,
    batch_size: int = 16,
    chunk_size: int = 384,
    chunk_overlap: int = 64,
    dtype_name: str = "fp16",
    device: str = "auto",
    word_splitter: str = "whitespace",
    n_boot: int = 200,
    local_files_only: bool = False,
):
    from gliner2 import GLiNER2

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    label_map = SCHEMAS[schema_name]
    labels = list(label_map.keys())

    load_kwargs = {"local_files_only": True} if local_files_only else {}
    if word_splitter != "whitespace":
        load_kwargs["word_splitter"] = word_splitter

    print(
        f"\n[GLiNER2-PII Official] Loading {MODEL_ID} on {device} ({dtype_name}) | "
        f"schema={schema_name} ({len(labels)} labels) | thr={threshold} | "
        f"bs={batch_size} | chunk={chunk_size}/{chunk_overlap} | splitter={word_splitter}",
        flush=True,
    )
    t_load = time.perf_counter()
    mdl = GLiNER2.from_pretrained(MODEL_ID, **load_kwargs)
    mdl = mdl.to(device)
    if device == "mps":
        if dtype_name == "fp16":
            mdl = mdl.half()
        elif dtype_name == "bf16":
            mdl = mdl.bfloat16()
        elif dtype_name == "fp32":
            mdl = mdl.float()
        else:
            raise ValueError(f"Unsupported dtype: {dtype_name}")
    elif dtype_name != "fp32":
        print(f"  [INFO] Using fp32 on {device} (requested {dtype_name})", flush=True)
        dtype_name = "fp32"
    mdl.eval()
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  Loaded in {time.perf_counter() - t_load:.2f}s | params={n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    # Warmup outside timed region
    warmup_texts = sets[0][1][: min(batch_size, max(1, len(sets[0][1])))]
    with torch.inference_mode():
        _ = mdl.batch_extract_entities_long(
            warmup_texts,
            labels,
            batch_size=min(batch_size, len(warmup_texts)),
            threshold=threshold,
            include_confidence=True,
            include_spans=True,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if device == "mps":
        torch.mps.synchronize()

    res = {
        "model_id": MODEL_ID,
        "params": n_params,
        "device": device,
        "dtype": dtype_name,
        "schema": schema_name,
        "n_labels": len(labels),
        "threshold": threshold,
        "batch_size": batch_size,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "word_splitter": word_splitter,
        "benchmarks": {},
    }

    for bname, texts, golds, tot_tok in sets:
        if device == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            outs = mdl.batch_extract_entities_long(
                texts,
                labels,
                batch_size=batch_size,
                threshold=threshold,
                include_confidence=True,
                include_spans=True,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        if device == "mps":
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)

        preds = [
            merge_adjacent_spans(txt, extract_spans_from_result(txt, out, label_map))
            for txt, out in zip(texts, outs)
        ]

        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=n_boot)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        res["benchmarks"][bname] = sc
        print(
            f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
            f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.2f}s)",
            flush=True,
        )

    del mdl
    if device == "mps":
        torch.mps.empty_cache()

    return finalize_macro(res)


def main():
    ap = argparse.ArgumentParser(description="Official evaluation harness for Fastino GLiNER2-PII")
    ap.add_argument("--schema", choices=sorted(SCHEMAS.keys()), default="official42")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=384)
    ap.add_argument("--chunk-overlap", type=int, default=64)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--word-splitter", choices=["whitespace", "char"], default="whitespace")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--no-creddata", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="Evaluate only the first N docs per benchmark")
    ap.add_argument("--out-json", default="train/data/official_gliner2_results.json")
    args = ap.parse_args()

    sets = load_eval_sets(include_creddata=not args.no_creddata)
    if args.smoke > 0:
        sets = slice_eval_sets_for_smoke(sets, args.smoke)
        print(f"[SMOKE MODE] Sliced each benchmark to first {args.smoke} docs", flush=True)

    entry = evaluate_gliner2_official(
        sets,
        schema_name=args.schema,
        threshold=args.threshold,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        dtype_name=args.dtype,
        device=args.device,
        word_splitter=args.word_splitter,
        n_boot=args.n_boot,
        local_files_only=args.local_files_only,
    )

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = {"gliner2_official": entry}
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n==> Saved official GLiNER2-PII results to {args.out_json}", flush=True)
    print(f"==> macro_5gold: {entry.get('macro_5gold')}", flush=True)


if __name__ == "__main__":
    main()

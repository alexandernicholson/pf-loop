#!/usr/bin/env python3
"""Official Microsoft Presidio batch/parallel evaluation harness on the Frozen Gold Suites.

Implements Presidio's official `AnalyzerEngine` + `BatchAnalyzerEngine.analyze_iterator`
pipeline with spaCy `en_core_web_lg` and exact UTF-8 byte-offset scoring matching
`train/eval_competitors.py` and `train/eval_all_benchmarks.py`.

Key differences vs the naive single-threaded loop in `train/eval_competitors.py`:
  1. Uses `BatchAnalyzerEngine.analyze_iterator(..., batch_size=..., n_process=...)`
     (and optionally persistent spawned worker processes running `BatchAnalyzerEngine`
     so BOTH spaCy NER and all regex/context recognizers scale across CPU cores).
  2. Maps ALL 17 PII-bearing default English entities (adds `MEDICAL_LICENSE -> account_number`,
     omitted in `eval_competitors.py`; excludes `NRP` which is not in the 8-category taxonomy).
  3. Applies Presidio's official `RecognizerResult.has_conflict()` cross-entity conflict
     resolution by default (`--conflict-mode contained`), matching `presidio-anonymizer`
     so e.g. `EMAIL_ADDRESS` (1.0) suppresses its nested `URL` (0.5) domain substring.
  4. Exposes `--score-threshold` (default 0.4, matching `LemmaContextAwareEnhancer`
     `min_score_with_context_similarity=0.4`; pass `0.0` for `AnalyzerEngine` raw default)
     and optional `--include-optional-en-recognizers` for Presidio's disabled-by-default
     UK/AU/SG/IN predefined recognizers.
  5. Warms up engine/workers before timing `t0` so steady-state `o200k_base` tok/s excludes
     one-time model initialization (reported separately as `init_s`).

No custom regexes or non-Presidio heuristics are added.
"""
import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import sys
import time

# Required compatibility shim for torch builds missing torch.jit.script (inherited by spawned workers).
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn

import tiktoken
from presidio_analyzer import AnalyzerEngine, BatchAnalyzerEngine, RecognizerResult

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gold_suite import BENCHMARKS, GOLD_DIR
from eval_all_benchmarks import score_dataset
from eval_competitors import char_to_byte_spans, merge_adjacent_spans, finalize_macro

# All 17 PII-bearing entities from default `AnalyzerEngine().get_supported_entities("en")` (18 total).
# `NRP` (nationality, religious, or political group) is intentionally excluded from our 8-category taxonomy.
PRESIDIO_ENTITY_MAP = {
    "PERSON": "private_person",
    "EMAIL_ADDRESS": "private_email",
    "PHONE_NUMBER": "private_phone",
    "LOCATION": "private_address",
    "DATE_TIME": "private_date",
    "URL": "private_url",
    "IP_ADDRESS": "private_url",
    "CREDIT_CARD": "account_number",
    "IBAN_CODE": "account_number",
    "US_SSN": "account_number",
    "US_BANK_NUMBER": "account_number",
    "US_PASSPORT": "account_number",
    "US_DRIVER_LICENSE": "account_number",
    "US_ITIN": "account_number",
    "UK_NHS": "account_number",
    "CRYPTO": "account_number",
    "MEDICAL_LICENSE": "account_number",
    # Optional predefined `en` recognizers (disabled by default in default_recognizers.yaml):
    "UK_NINO": "account_number",
    "SG_NRIC_FIN": "account_number",
    "AU_ABN": "account_number",
    "AU_ACN": "account_number",
    "AU_TFN": "account_number",
    "AU_MEDICARE": "account_number",
    "IN_PAN": "account_number",
    "IN_AADHAAR": "account_number",
    "IN_VEHICLE_REGISTRATION": "account_number",
    "IN_PASSPORT": "account_number",
    "IN_VOTER": "account_number",
}

# Predefined EN recognizers marked `enabled: false` in presidio_analyzer/conf/default_recognizers.yaml
OPTIONAL_EN_RECOGNIZERS = (
    "UkNinoRecognizer",
    "SgFinRecognizer",
    "AuAbnRecognizer",
    "AuAcnRecognizer",
    "AuTfnRecognizer",
    "AuMedicareRecognizer",
    "InPanRecognizer",
    "InAadhaarRecognizer",
    "InVehicleRegistrationRecognizer",
    "InPassportRecognizer",
    "InVoterRecognizer",
)

# Per-process globals for spawned worker pool.
_WORKER_ENGINE = None
_WORKER_BATCH = None


def build_presidio_engine(
    language: str = "en",
    default_score_threshold: float = 0.0,
    include_optional_en: bool = False,
):
    """Instantiate an official Presidio AnalyzerEngine + BatchAnalyzerEngine."""
    engine = AnalyzerEngine(
        supported_languages=[language],
        default_score_threshold=default_score_threshold,
    )
    if include_optional_en and language == "en":
        from presidio_analyzer import predefined_recognizers
        existing = {r.name for r in engine.registry.get_recognizers(language="en", all_fields=True)}
        for cls_name in OPTIONAL_EN_RECOGNIZERS:
            cls = getattr(predefined_recognizers, cls_name, None)
            if cls is None:
                continue
            inst = cls()
            if inst.name not in existing:
                engine.registry.add_recognizer(inst)
                existing.add(inst.name)
    batch = BatchAnalyzerEngine(analyzer_engine=engine)
    return engine, batch


def _worker_init(language: str, default_score_threshold: float, include_optional_en: bool):
    global _WORKER_ENGINE, _WORKER_BATCH
    _WORKER_ENGINE, _WORKER_BATCH = build_presidio_engine(
        language=language,
        default_score_threshold=default_score_threshold,
        include_optional_en=include_optional_en,
    )
    # Warm up spaCy + regex recognizers once per worker.
    _WORKER_BATCH.analyze_iterator(
        texts=["Warmup contact alice@example.com or 212-555-1234."],
        language=language,
        batch_size=1,
        n_process=1,
        score_threshold=default_score_threshold,
    )


def _worker_warmup(_):
    return os.getpid()


def _worker_analyze_chunk(args):
    """Analyze a chunk of texts inside a worker and return compact tuples."""
    texts, language, batch_size, score_threshold = args
    results = _WORKER_BATCH.analyze_iterator(
        texts=texts,
        language=language,
        batch_size=batch_size,
        n_process=1,
        score_threshold=score_threshold,
    )
    return [
        [(int(h.start), int(h.end), h.entity_type, float(h.score)) for h in hits]
        for hits in results
    ]


def resolve_conflicts(hits, conflict_mode: str):
    """Apply Presidio conflict resolution to a list of (start, end, entity_type, score) tuples."""
    if conflict_mode == "raw" or len(hits) <= 1:
        return hits

    # Reconstruct lightweight RecognizerResult objects so `contained` uses Presidio's exact method.
    objs = [
        RecognizerResult(entity_type=et, start=s, end=e, score=sc)
        for s, e, et, sc in hits
    ]
    if conflict_mode == "contained":
        ordered = sorted(objs, key=lambda r: (-(r.end - r.start), -r.score, r.start, r.entity_type))
        kept = []
        for r in ordered:
            if any(r.has_conflict(k) for k in kept):
                continue
            kept.append(r)
        return [(r.start, r.end, r.entity_type, r.score) for r in kept]

    if conflict_mode == "remove_intersections":
        ordered = sorted(objs, key=lambda r: (-r.score, -(r.end - r.start), r.start, r.entity_type))
        kept = []
        for r in ordered:
            if any(max(r.start, k.start) < min(r.end, k.end) for k in kept):
                continue
            kept.append(r)
        return [(r.start, r.end, r.entity_type, r.score) for r in kept]

    raise ValueError(f"Unknown conflict_mode: {conflict_mode}")


def load_eval_sets(include_creddata: bool = True, smoke: int = 0):
    """Load frozen gold suites matching `eval_competitors.load_eval_sets`, with optional --smoke cap."""
    enc = tiktoken.get_encoding("o200k_base")
    specs = list(BENCHMARKS)
    if include_creddata and os.path.exists(os.path.join(GOLD_DIR, "gold_creddata.jsonl")):
        specs.append(("CredData-35", "gold_creddata.jsonl"))
    sets = []
    for bname, fn in specs:
        p = os.path.join(GOLD_DIR, fn)
        texts, golds = [], []
        tot_tok = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if smoke > 0 and len(texts) >= smoke:
                    break
                r = json.loads(line)
                txt = r["text"].replace("\r", " ").replace("\n", " ")
                texts.append(txt)
                tot_tok += len(enc.encode(txt, disallowed_special=()))
                gs = []
                for sp in r.get("spans", []):
                    if isinstance(sp, dict):
                        gs.append((int(sp["start"]), int(sp["end"]), sp["label"]))
                    else:
                        gs.append((int(sp[0]), int(sp[1]), sp[2]))
                golds.append(char_to_byte_spans(txt, gs))
        sets.append((bname, texts, golds, tot_tok))
    return sets


def split_chunks(texts, n_chunks: int):
    n = len(texts)
    n_chunks = max(1, min(n_chunks, n))
    q, r = divmod(n, n_chunks)
    chunks = []
    idx = 0
    for i in range(n_chunks):
        sz = q + (1 if i < r else 0)
        chunks.append(texts[idx:idx + sz])
        idx += sz
    return chunks


def eval_presidio_official(
    sets,
    mode: str = "batch_mp",
    language: str = "en",
    batch_size: int = 64,
    workers: int = 8,
    score_threshold: float = 0.4,
    conflict_mode: str = "contained",
    include_optional_en: bool = False,
    n_boot: int = 200,
):
    """Run official Microsoft Presidio evaluation across all datasets in `sets`."""
    t_init0 = time.perf_counter()
    engine = None
    batch_analyzer = None
    pool = None

    if mode == "batch_mp" and workers > 1:
        max_docs = max((len(t) for _, t, _, _ in sets), default=0)
        eff_workers = max(1, min(workers, (max_docs + 15) // 16))
        if eff_workers == 1:
            mode = "batch_spacy"
            workers = 1
        else:
            workers = eff_workers
            ctx = mp.get_context("spawn")
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(language, score_threshold, include_optional_en),
            )
            # Barrier so all workers finish loading spaCy & warming up before benchmark timing.
            list(pool.map(_worker_warmup, range(workers)))
    if pool is None:
        engine, batch_analyzer = build_presidio_engine(
            language=language,
            default_score_threshold=score_threshold,
            include_optional_en=include_optional_en,
        )
        batch_analyzer.analyze_iterator(
            texts=["Warmup contact alice@example.com or 212-555-1234."],
            language=language,
            batch_size=1,
            n_process=1,
            score_threshold=score_threshold,
        )
    init_s = time.perf_counter() - t_init0

    n_ents = 18 + (len(OPTIONAL_EN_RECOGNIZERS) if include_optional_en else 0)
    print(
        f"\n[Presidio Official] mode={mode} lang={language} batch_size={batch_size} "
        f"workers={workers} score_threshold={score_threshold} conflict_mode={conflict_mode} "
        f"optional_en={include_optional_en} (~{n_ents} EN entities) | init={init_s:.2f}s",
        flush=True,
    )

    model_label = f"Microsoft Presidio (en_core_web_lg, {mode}, w={workers}, thr={score_threshold}, {conflict_mode})"
    res = {
        "model_id": model_label,
        "params": 0,
        "config": {
            "mode": mode,
            "language": language,
            "spacy_model": "en_core_web_lg",
            "batch_size": batch_size,
            "workers": workers,
            "score_threshold": score_threshold,
            "conflict_mode": conflict_mode,
            "include_optional_en": include_optional_en,
            "init_s": round(init_s, 2),
        },
        "benchmarks": {},
    }

    try:
        for bname, texts, golds, tot_tok in sets:
            t0 = time.perf_counter()
            if pool is not None:
                # Split into ~2-4 chunks per worker for balanced load without heavy IPC overhead.
                n_chunks = min(len(texts), workers * 2)
                chunks = split_chunks(texts, n_chunks)
                args_list = [(c, language, batch_size, score_threshold) for c in chunks]
                all_hits = []
                for chunk_hits in pool.map(_worker_analyze_chunk, args_list):
                    all_hits.extend(chunk_hits)
            elif mode == "batch_spacy":
                raw_res = batch_analyzer.analyze_iterator(
                    texts=texts,
                    language=language,
                    batch_size=batch_size,
                    n_process=workers,
                    score_threshold=score_threshold,
                )
                all_hits = [
                    [(int(h.start), int(h.end), h.entity_type, float(h.score)) for h in hits]
                    for hits in raw_res
                ]
            else:  # single
                all_hits = [
                    [
                        (int(h.start), int(h.end), h.entity_type, float(h.score))
                        for h in engine.analyze(text=txt, language=language, score_threshold=score_threshold)
                    ]
                    for txt in texts
                ]

            preds = []
            for txt, hits in zip(texts, all_hits):
                resolved = resolve_conflicts(hits, conflict_mode)
                raw = []
                for s, e, et, _ in resolved:
                    cat = PRESIDIO_ENTITY_MAP.get(et)
                    if cat:
                        raw.append((s, e, cat))
                preds.append(merge_adjacent_spans(txt, raw))

            wall = time.perf_counter() - t0
            tps = tot_tok / max(wall, 1e-6)
            keep_c = {"secret"} if bname == "CredData-35" else None
            sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=n_boot)
            sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
            res["benchmarks"][bname] = sc
            print(
                f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
                f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | "
                f"{tps/1e3:6.1f}k tok/s ({wall:.2f}s)",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return finalize_macro(res)


def main():
    default_workers = min(8, max(1, (os.cpu_count() or 2) // 2))
    ap = argparse.ArgumentParser(description="Official Microsoft Presidio batch/parallel eval harness")
    ap.add_argument("--mode", choices=("batch_mp", "batch_spacy", "single"), default="batch_mp")
    ap.add_argument("--language", default="en")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=default_workers)
    ap.add_argument("--score-threshold", type=float, default=0.4)
    ap.add_argument(
        "--conflict-mode",
        choices=("contained", "remove_intersections", "raw"),
        default="contained",
    )
    ap.add_argument("--include-optional-en-recognizers", action="store_true")
    ap.add_argument("--no-creddata", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="Evaluate only the first N docs per benchmark")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out-json", default="train/data/competitor_official_presidio.json")
    ap.add_argument("--key", default="presidio_official")
    args = ap.parse_args()

    sets = load_eval_sets(include_creddata=not args.no_creddata, smoke=args.smoke)
    entry = eval_presidio_official(
        sets,
        mode=args.mode,
        language=args.language,
        batch_size=args.batch_size,
        workers=args.workers,
        score_threshold=args.score_threshold,
        conflict_mode=args.conflict_mode,
        include_optional_en=args.include_optional_en_recognizers,
        n_boot=args.n_boot,
    )

    out = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, encoding="utf-8") as f:
                out = json.load(f)
        except Exception:
            out = {}
    out[args.key] = entry
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"==> Saved {args.key} to {args.out_json} | macro_5gold: {entry.get('macro_5gold')}", flush=True)


if __name__ == "__main__":
    main()

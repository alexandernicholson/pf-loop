#!/usr/bin/env python3
"""Official evaluation harness for iiiorg/piiranha-v1-detect-personal-information.

Model facts (from Hugging Face config.json, README.md, and official quickstart notebook):
  - Architecture   : microsoft/mdeberta-v3-base (DebertaV2ForTokenClassification, 278M-303M params)
  - Vocab / Tok    : SentencePiece DebertaV2TokenizerFast (vocab_size=251000, model_max_length unset)
  - Context window : 256 DeBERTa tokens per README ("If your text is longer than that, just split it up");
                     config.json has max_position_embeddings=512, position_buckets=256,
                     position_biased_input=false (disentangled relative attention).
  - Tagging scheme : 18 labels — 17 I-only PII tags (no B- prefixes) + O (id=17).
  - Languages      : en, es, fr, de, it, nl (trained on ai4privacy/pii-masking-400k).
  - Precision      : FP16 on MPS verified NaN-free (matches FP32 within 0.13 pp Strict F1).

Evaluates on the exact same frozen gold suites, UTF-8 byte-offset scoring, score_dataset(),
and o200k_base tok/s denominator as train/eval_competitors.py.

Usage (from repo root):
  <python> train/eval_official_piiranha.py --out-json train/data/official_piiranha.json
  <python> train/eval_official_piiranha.py --smoke 25 --out-json /tmp/piiranha_smoke.json
"""
import argparse
import json
import os
import sys
import time
import torch

# torch 2.16+ removed torch.jit.script, which transformers DeBERTa-v2 modeling imports as a decorator.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn

from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_competitors import (
    char_to_byte_spans,
    finalize_macro,
    load_eval_sets,
    merge_adjacent_spans,
)
from eval_all_benchmarks import score_dataset

MODEL_ID = "iiiorg/piiranha-v1-detect-personal-information"

# Exact id2label / label2id mapping verified from official config.json (17 I-only PII labels + O).
PIIRANHA_OFFICIAL_LABEL_MAP = {
    "I-ACCOUNTNUM": "account_number",
    "I-BUILDINGNUM": "private_address",
    "I-CITY": "private_address",
    "I-CREDITCARDNUMBER": "account_number",
    "I-DATEOFBIRTH": "private_date",
    "I-DRIVERLICENSENUM": "account_number",
    "I-EMAIL": "private_email",
    "I-GIVENNAME": "private_person",
    "I-IDCARDNUM": "account_number",
    "I-PASSWORD": "secret",
    "I-SOCIALNUM": "account_number",
    "I-STREET": "private_address",
    "I-SURNAME": "private_person",
    "I-TAXNUM": "account_number",
    "I-TELEPHONENUM": "private_phone",
    "I-USERNAME": "private_person",
    "I-ZIPCODE": "private_address",
    "O": None,
}

# Trailing punctuation that SentencePiece frequently glues onto adjacent PII tokens (e.g. '567.').
_TRAIL_PUNCT = ".,;:!?)"


def build_chunks(tok, texts, max_len: int = 256, stride: int = 32):
    """Split texts into overlapping DeBERTa token chunks where every token is owned by exactly 1 chunk.

    Returns:
      chunks: list of (doc_idx, input_ids_with_special, offsets_with_special, keep_lo, keep_hi)
    """
    content_cap = max_len - 2
    assert content_cap > 0 and 0 <= stride < content_cap
    step = content_cap - stride
    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id

    chunks = []
    for di, txt in enumerate(texts):
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        n = len(ids)
        if n == 0:
            continue
        if n <= content_cap:
            c_ids = [cls_id] + ids + [sep_id]
            c_offs = [(0, 0)] + offs + [(0, 0)]
            chunks.append((di, c_ids, c_offs, 1, 1 + n))
            continue

        pos = 0
        prev_end = 0
        while True:
            end = min(pos + content_cap, n)
            if end == n:
                pos = n - content_cap
            # Exact partition of overlaps: left chunk drops (ov - ov//2), right chunk drops (ov//2).
            ov_prev = max(0, prev_end - pos) if pos > 0 else 0
            kl = ov_prev // 2

            if end == n:
                kr = end - pos
            else:
                next_pos = pos + step
                if next_pos + content_cap >= n:
                    next_pos = n - content_cap
                ov_next = max(0, end - next_pos)
                kr = (end - pos) - (ov_next - ov_next // 2)

            c_ids = [cls_id] + ids[pos:end] + [sep_id]
            c_offs = [(0, 0)] + offs[pos:end] + [(0, 0)]
            chunks.append((di, c_ids, c_offs, 1 + kl, 1 + kr))
            prev_end = end
            if end == n:
                break
            pos = next_pos
    return chunks


def decode_doc_spans(txt: str, tok_preds, id_to_cat, agg_mode: str = "canonical", strip_trail_punct: bool = False):
    """Aggregate token-level I-only predictions into UTF-8 byte spans.

    agg_mode:
      - 'canonical' : Merge contiguous tokens with the same canonical 8-category label
                      and bridge short punctuation gaps (' ,.-/:', matching eval_competitors.py
                      and the benchmark taxonomy where name/address sub-tags form single spans).
      - 'raw_simple': Match HF pipeline(aggregation_strategy='simple') by merging only identical
                      raw I-XXX labels before mapping to 8 categories (fragments names/addresses).
    """
    raw = []
    if agg_mode == "raw_simple":
        cs, ce, cl = -1, -1, None
        for os_, oe_, pid in tok_preds:
            cat = id_to_cat.get(pid)
            if cat is None:
                if cl is not None:
                    raw.append((cs, ce, id_to_cat[cl]))
                    cl = None
            elif cl == pid:
                ce = max(ce, oe_)
            else:
                if cl is not None:
                    raw.append((cs, ce, id_to_cat[cl]))
                cs, ce, cl = os_, oe_, pid
        if cl is not None:
            raw.append((cs, ce, id_to_cat[cl]))
        out = []
        for s, e, c in raw:
            while s < e and txt[s].isspace():
                s += 1
            while e > s and txt[e - 1].isspace():
                e -= 1
            if strip_trail_punct:
                while e > s and txt[e - 1] in _TRAIL_PUNCT:
                    e -= 1
            if e > s:
                out.append((s, e, c))
        return [{"start": s, "end": e, "label": c} for s, e, c in char_to_byte_spans(txt, out)]

    # Canonical contiguous + punctuation-gap merging (faithful to eval_competitors.py taxonomy)
    cs, ce, cc = -1, -1, None
    for os_, oe_, pid in tok_preds:
        cat = id_to_cat.get(pid)
        if cat is None:
            if cc is not None:
                raw.append((cs, ce, cc))
                cc = None
        elif cc == cat and os_ <= ce + 1:
            ce = max(ce, oe_)
        else:
            if cc is not None:
                raw.append((cs, ce, cc))
            cs, ce, cc = os_, oe_, cat
    if cc is not None:
        raw.append((cs, ce, cc))
    if strip_trail_punct:
        trimmed = []
        for s, e, c in raw:
            while e > s and txt[e - 1] in _TRAIL_PUNCT:
                e -= 1
            if e > s:
                trimmed.append((s, e, c))
        raw = trimmed
    return merge_adjacent_spans(txt, raw)


def eval_piiranha_official(
    sets,
    batch_size: int = 32,
    max_len: int = 256,
    stride: int = 32,
    dtype_name: str = "fp16",
    agg_mode: str = "canonical",
    strip_trail_punct: bool = False,
    sort_by_len: bool = True,
    n_boot: int = 200,
):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[dtype_name] if device == "mps" else torch.float32

    print(
        f"\n[Piiranha-v1 Official] Loading {MODEL_ID} on {device} "
        f"(dtype={dtype}, max_len={max_len}, stride={stride}, bs={batch_size}, "
        f"agg={agg_mode}, strip_punct={strip_trail_punct}, sort={sort_by_len})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    try:
        mdl = AutoModelForTokenClassification.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    except TypeError:
        mdl = AutoModelForTokenClassification.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()

    id2label = mdl.config.id2label
    id_to_cat = {}
    for k, v in id2label.items():
        if v not in PIIRANHA_OFFICIAL_LABEL_MAP:
            raise ValueError(f"Unexpected Piiranha label {v!r} for id={k}")
        id_to_cat[int(k)] = PIIRANHA_OFFICIAL_LABEL_MAP[v]

    n_params = sum(p.numel() for p in mdl.parameters())
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    print(f"  Params: {n_params:,} | Labels: {len(id2label)} ({sum(v is not None for v in id_to_cat.values())} active PII)", flush=True)

    # Warmup outside timed loop
    if sets and sets[0][1]:
        with torch.no_grad():
            w_in = tok(sets[0][1][:2], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            w_in.pop("token_type_ids", None)
            _ = mdl(**{k: v.to(device) for k, v in w_in.items()})
            if device == "mps":
                torch.mps.synchronize()

    res = {
        "model_id": MODEL_ID,
        "harness": "official_piiranha",
        "params": n_params,
        "device": device,
        "dtype": str(dtype),
        "config": {
            "max_len": max_len,
            "stride": stride,
            "batch_size": batch_size,
            "agg_mode": agg_mode,
            "strip_trail_punct": strip_trail_punct,
            "sort_by_len": sort_by_len,
        },
        "benchmarks": {},
    }

    for bname, texts, golds, tot_tok in sets:
        t0 = time.perf_counter()
        chunks = build_chunks(tok, texts, max_len=max_len, stride=stride)
        order = list(range(len(chunks)))
        if sort_by_len:
            order.sort(key=lambda idx: len(chunks[idx][1]))

        doc_tok_preds = [[] for _ in range(len(texts))]
        with torch.no_grad():
            for i0 in range(0, len(order), batch_size):
                b_idxs = order[i0:i0 + batch_size]
                ml = max(len(chunks[j][1]) for j in b_idxs)
                bs = len(b_idxs)
                in_ids = torch.full((bs, ml), pad_id, dtype=torch.long)
                attn = torch.zeros((bs, ml), dtype=torch.long)
                for bi, cj in enumerate(b_idxs):
                    cids = chunks[cj][1]
                    L = len(cids)
                    in_ids[bi, :L] = torch.tensor(cids, dtype=torch.long)
                    attn[bi, :L] = 1
                logits = mdl(input_ids=in_ids.to(device), attention_mask=attn.to(device)).logits
                pids = logits.argmax(dim=-1).cpu().numpy()
                for bi, cj in enumerate(b_idxs):
                    di, _, coffs, kl, kr = chunks[cj]
                    out = doc_tok_preds[di]
                    for ti in range(kl, kr):
                        os_, oe_ = coffs[ti]
                        if oe_ > os_:
                            out.append((os_, oe_, int(pids[bi, ti])))

        preds = []
        for di, txt in enumerate(texts):
            tp = doc_tok_preds[di]
            if len(tp) > 1:
                tp.sort(key=lambda x: (x[0], x[1]))
            preds.append(
                decode_doc_spans(
                    txt,
                    tp,
                    id_to_cat,
                    agg_mode=agg_mode,
                    strip_trail_punct=strip_trail_punct,
                )
            )

        if device == "mps":
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=n_boot)
        sc["speed"] = {
            "fwd_tok_s": round(tps, 1),
            "wall_s": round(wall, 2),
            "tot_tok": tot_tok,
            "n_chunks": len(chunks),
        }
        res["benchmarks"][bname] = sc
        print(
            f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
            f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | "
            f"{tps/1e3:6.1f}k tok/s ({wall:.2f}s, {len(chunks)} chunks)",
            flush=True,
        )

    del mdl
    if device == "mps":
        torch.mps.empty_cache()
    return finalize_macro(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default="train/data/official_piiranha.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--agg", choices=["canonical", "raw_simple"], default="canonical")
    ap.add_argument("--strip-trail-punct", action="store_true")
    ap.add_argument("--no-sort", action="store_true")
    ap.add_argument("--no-creddata", action="store_true")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--smoke", type=int, default=0, help="Limit each benchmark to first N docs")
    args = ap.parse_args()

    sets = load_eval_sets(include_creddata=not args.no_creddata)
    if args.smoke > 0:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        trimmed = []
        for bname, texts, golds, _ in sets:
            t_sub = texts[:args.smoke]
            g_sub = golds[:args.smoke]
            tok_sub = sum(len(enc.encode(t, disallowed_special=())) for t in t_sub)
            trimmed.append((bname, t_sub, g_sub, tok_sub))
        sets = trimmed

    res = eval_piiranha_official(
        sets,
        batch_size=args.batch_size,
        max_len=args.max_len,
        stride=args.stride,
        dtype_name=args.dtype,
        agg_mode=args.agg,
        strip_trail_punct=args.strip_trail_punct,
        sort_by_len=not args.no_sort,
        n_boot=args.n_boot,
    )

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"==> Saved {args.out_json} | macro_5gold: {res.get('macro_5gold')}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fair head-to-head evaluation of top open-source PII/secret redaction models on the frozen gold suites.

Models evaluated (same hardware, same span whitespace normalization, same score_dataset() harness):
  1. iiiorg/piiranha-v1-detect-personal-information  (303M mDeBERTa-v3-base, MPS FP16)
  2. Horizon-Labs/pii-redactor-small                 (141M mmBERT-small, MPS FP16)
  3. fastino/gliner2-privacy-filter-PII-multi        (307M GLiNER2, MPS/CPU)
  4. nvidia/gliner-PII                               (350M GLiNER-bi-large, MPS/CPU)
  5. Microsoft Presidio (presidio-analyzer + en_core_web_lg, CPU)

Saves JSON to train/data/competitor_results.json for build_paper.py's Pareto frontier & tables.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import tiktoken
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gold_suite import BENCHMARKS, GOLD_DIR, CATS
from eval_all_benchmarks import score_dataset


def map_label_generic(raw_lbl: str):
    """Map arbitrary model label string to one of our 8 canonical categories (or None)."""
    u = raw_lbl.upper().replace("-", "_").replace(" ", "_")
    for pfx in ("B_", "I_", "E_", "S_", "L_", "U_"):
        if u.startswith(pfx):
            u = u[2:]
            break
    if u in ("O", "NONE", "OTHER", ""):
        return None
    if any(k in u for k in ("SECRET", "PASSWORD", "PASSWD", "API_KEY", "APIKEY", "PRIVATE_KEY",
                            "ACCESS_KEY", "AUTH_TOKEN", "BEARER", "CREDENTIAL", "JWT", "TOKEN", "PEM")):
        return "secret"
    if any(k in u for k in ("EMAIL", "E_MAIL")):
        return "private_email"
    if any(k in u for k in ("PHONE", "TEL", "MOBILE", "FAX", "CALL")):
        return "private_phone"
    if any(k in u for k in ("URL", "URI", "WEBSITE", "IP_ADDR", "IPV4", "IPV6", "IPADDRESS", "MAC_ADDR", "DOMAIN")):
        return "private_url"
    if u in ("IP", "IPV4", "IPV6"):
        return "private_url"
    if any(k in u for k in ("DATE", "DOB", "BIRTH", "AGE")):
        return "private_date"
    if any(k in u for k in ("ADDRESS", "STREET", "CITY", "ZIP", "POSTAL", "BUILDING", "STATE", "COUNTRY", "LOC", "GPS", "COORD")):
        return "private_address"
    if any(k in u for k in ("ACCOUNT", "ACCT", "IBAN", "BIC", "SWIFT", "CREDIT", "CARD", "CVV", "CVC", "PIN",
                            "SSN", "SOCIAL", "TAX", "TIN", "ITIN", "EIN", "PASSPORT", "LICENSE", "LICENCE",
                            "IDCARD", "ID_CARD", "ID_NUM", "NATIONAL_ID", "ROUTING", "BANK", "CRYPTO",
                            "WALLET", "NHS", "MEDICAL_REC", "MRN", "VIN", "PLATE", "EMPLOYEE_ID", "CUSTOMER_ID",
                            "INSURANCE", "HEALTH_PLAN", "MEMBER_ID", "FINANC")):
        return "account_number"
    if any(k in u for k in ("PERSON", "NAME", "GIVEN", "SURNAME", "FIRST", "LAST", "MIDDLE", "USER", "HANDLE", "AUTHOR")):
        return "private_person"
    return None


def char_to_byte_spans(text: str, spans):
    """Convert (char_start, char_end, label) -> exact UTF-8 (byte_start, byte_end, label)."""
    if not spans:
        return []
    if text.isascii():
        n = len(text)
        return [(max(0, min(s, n)), max(0, min(e, n)), c) for s, e, c in spans if e > s]
    c2b = [0] * (len(text) + 1)
    pos = 0
    for i, ch in enumerate(text):
        c2b[i] = pos
        pos += len(ch.encode("utf-8"))
    c2b[len(text)] = pos
    n = len(text)
    out = []
    for s, e, c in spans:
        s = max(0, min(s, n)); e = max(0, min(e, n))
        if e > s and c2b[e] > c2b[s]:
            out.append((c2b[s], c2b[e], c))
    return out


def merge_adjacent_spans(text: str, spans):
    """Merge adjacent/touching char spans of the same category, then convert to UTF-8 byte spans."""
    if not spans:
        return []
    spans = sorted(spans, key=lambda x: (x[0], x[1]))
    out = []
    for s, e, c in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e <= s:
            continue
        if out and out[-1][2] == c and s <= out[-1][1] + 2:
            gap = text[out[-1][1]:s]
            if all(ch in " ,.-/:" for ch in gap):
                out[-1] = (out[-1][0], max(out[-1][1], e), c)
                continue
        out.append((s, e, c))
    return [{"start": s, "end": e, "label": c} for s, e, c in char_to_byte_spans(text, out)]


def load_eval_sets(include_creddata=True):
    enc = tiktoken.get_encoding("o200k_base")
    sets = []
    specs = list(BENCHMARKS)
    if include_creddata and os.path.exists(os.path.join(GOLD_DIR, "gold_creddata.jsonl")):
        specs.append(("CredData-35", "gold_creddata.jsonl"))
    for bname, fn in specs:
        p = os.path.join(GOLD_DIR, fn)
        texts, golds = [], []
        tot_tok = 0
        with open(p) as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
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


def eval_hf_token_cls(model_id: str, sets, batch_size: int = 32):
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n[HF TokenCls] Loading {model_id} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device == "mps" else torch.float32
    mdl = AutoModelForTokenClassification.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    id2label = mdl.config.id2label
    mapped = {int(k): map_label_generic(v) for k, v in id2label.items()}
    print(f"  Label map ({sum(v is not None for v in mapped.values())}/{len(mapped)} active): "
          f"{ {id2label[k]: v for k, v in mapped.items() if v is not None} }", flush=True)
    max_len = min(int(getattr(mdl.config, "max_position_embeddings", 512)), 512)
    n_params = sum(p.numel() for p in mdl.parameters())

    res = {"model_id": model_id, "params": n_params, "benchmarks": {}}
    for bname, texts, golds, tot_tok in sets:
        # Warmup once
        if bname == sets[0][0]:
            with torch.no_grad():
                w_in = tok(texts[:2], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                _ = mdl(**{k: v.to(device) for k, v in w_in.items()})
                if device == "mps":
                    torch.mps.synchronize()

        preds = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for i0 in range(0, len(texts), batch_size):
                batch_txt = texts[i0:i0 + batch_size]
                enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True,
                          max_length=max_len, return_offsets_mapping=True)
                offsets = enc.pop("offset_mapping").numpy()
                logits = mdl(**{k: v.to(device) for k, v in enc.items()}).logits
                pred_ids = logits.argmax(dim=-1).cpu().numpy()
                for bi, txt in enumerate(batch_txt):
                    raw_sps = []
                    cur_c, cur_s, cur_e = None, -1, -1
                    for ti, (os_, oe_) in enumerate(offsets[bi]):
                        if oe_ <= os_:
                            continue
                        cat = mapped.get(int(pred_ids[bi, ti]))
                        if cat is None:
                            if cur_c is not None:
                                raw_sps.append((cur_s, cur_e, cur_c))
                                cur_c = None
                        else:
                            if cur_c == cat and int(os_) <= cur_e + 1:
                                cur_e = max(cur_e, int(oe_))
                            else:
                                if cur_c is not None:
                                    raw_sps.append((cur_s, cur_e, cur_c))
                                cur_c, cur_s, cur_e = cat, int(os_), int(oe_)
                    if cur_c is not None:
                        raw_sps.append((cur_s, cur_e, cur_c))
                    preds.append(merge_adjacent_spans(txt, raw_sps))
        if device == "mps":
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        res["benchmarks"][bname] = sc
        print(f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
              f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.1f}s)", flush=True)
    del mdl
    if device == "mps":
        torch.mps.empty_cache()
    return res


def eval_gliner(model_id: str, sets, is_v2: bool = False, batch_size: int = 16):
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n[GLiNER{'2' if is_v2 else ''}] Loading {model_id} on {device}...", flush=True)

    # Rich label prompts mapped directly to our 8 categories
    label_to_cat = {
        "person name": "private_person",
        "email address": "private_email",
        "phone number": "private_phone",
        "street address": "private_address",
        "date of birth": "private_date",
        "account number": "account_number",
        "credit card number": "account_number",
        "social security number": "account_number",
        "url or ip address": "private_url",
        "password or api key": "secret",
    }
    labels = list(label_to_cat.keys())

    if is_v2:
        from gliner2 import GLiNER2
        mdl = GLiNER2.from_pretrained(model_id)
        try:
            mdl = mdl.to(device)
        except Exception:
            device = "cpu"
        n_params = sum(p.numel() for p in mdl.parameters()) if hasattr(mdl, "parameters") else 307_000_000
    else:
        from gliner import GLiNER
        mdl = GLiNER.from_pretrained(model_id)
        try:
            mdl = mdl.to(device)
        except Exception:
            device = "cpu"
        n_params = sum(p.numel() for p in mdl.parameters()) if hasattr(mdl, "parameters") else 350_000_000

    res = {"model_id": model_id, "params": n_params, "device": device, "benchmarks": {}}
    for bname, texts, golds, tot_tok in sets:
        preds = []
        t0 = time.perf_counter()
        if is_v2:
            for txt in texts:
                out = mdl.extract_entities(txt[:2048], labels, include_spans=True)
                raw = []
                ents = out.get("entities", out) if isinstance(out, dict) else out
                if isinstance(ents, dict):
                    for lb, items in ents.items():
                        cat = label_to_cat.get(lb) or map_label_generic(lb)
                        if not cat:
                            continue
                        for it in items:
                            if isinstance(it, dict) and "start" in it and "end" in it:
                                raw.append((int(it["start"]), int(it["end"]), cat))
                            elif isinstance(it, str) and it:
                                idx = txt.find(it)
                                if idx >= 0:
                                    raw.append((idx, idx + len(it), cat))
                preds.append(merge_adjacent_spans(txt, raw))
        else:
            for i0 in range(0, len(texts), batch_size):
                bt = [t[:2048] for t in texts[i0:i0 + batch_size]]
                if hasattr(mdl, "batch_predict_entities"):
                    outs = mdl.batch_predict_entities(bt, labels, threshold=0.45)
                else:
                    outs = [mdl.predict_entities(t, labels, threshold=0.45) for t in bt]
                for txt, ents in zip(bt, outs):
                    raw = []
                    for e in ents:
                        cat = label_to_cat.get(e.get("label", "")) or map_label_generic(e.get("label", ""))
                        if cat:
                            raw.append((int(e["start"]), int(e["end"]), cat))
                    preds.append(merge_adjacent_spans(txt, raw))
        if device == "mps":
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        res["benchmarks"][bname] = sc
        print(f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
              f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.1f}s)", flush=True)
    del mdl
    if device == "mps":
        torch.mps.empty_cache()
    return res


def eval_presidio(sets):
    from presidio_analyzer import AnalyzerEngine
    print("\n[Presidio] Loading Microsoft Presidio + spaCy en_core_web_lg...", flush=True)
    engine = AnalyzerEngine()
    pres_map = {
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
    }
    res = {"model_id": "Microsoft Presidio (en_core_web_lg)", "params": 0, "benchmarks": {}}
    for bname, texts, golds, tot_tok in sets:
        preds = []
        t0 = time.perf_counter()
        for txt in texts:
            hits = engine.analyze(text=txt, language="en", score_threshold=0.4)
            raw = []
            for h in hits:
                cat = pres_map.get(h.entity_type)
                if cat:
                    raw.append((int(h.start), int(h.end), cat))
            preds.append(merge_adjacent_spans(txt, raw))
        wall = time.perf_counter() - t0
        tps = tot_tok / max(wall, 1e-6)
        keep_c = {"secret"} if bname == "CredData-35" else None
        sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, n_boot=200)
        sc["speed"] = {"fwd_tok_s": round(tps, 1), "wall_s": round(wall, 2), "tot_tok": tot_tok}
        res["benchmarks"][bname] = sc
        print(f"  {bname:18s} | S:{sc['strict']['f1']:5.2f}% (P{sc['strict']['p']:5.1f}/R{sc['strict']['r']:5.1f}) | "
              f"R:{sc['relax']['f1']:5.2f}% | CLeak:{sc['char_leak']:5.2f}% | {tps/1e3:6.1f}k tok/s ({wall:.1f}s)", flush=True)
    return res


def finalize_macro(entry):
    f5 = [entry["benchmarks"][bn] for bn, _ in BENCHMARKS if bn in entry["benchmarks"]]
    if f5:
        entry["macro_5gold"] = {
            "strict_f1": round(sum(x["strict"]["f1"] for x in f5) / len(f5), 2),
            "strict_p":  round(sum(x["strict"]["p"] for x in f5) / len(f5), 2),
            "strict_r":  round(sum(x["strict"]["r"] for x in f5) / len(f5), 2),
            "relax_f1":  round(sum(x["relax"]["f1"] for x in f5) / len(f5), 2),
            "char_leak": round(sum(x["char_leak"] for x in f5) / len(f5), 2),
            "fwd_tok_s": round(sum(x["speed"]["fwd_tok_s"] for x in f5) / len(f5), 1),
        }
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="piiranha,horizon,presidio,gliner2,gliner_nv")
    ap.add_argument("--out-json", default="train/data/competitor_results.json")
    ap.add_argument("--no-creddata", action="store_true")
    args = ap.parse_args()

    sets = load_eval_sets(include_creddata=not args.no_creddata)
    out = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json) as f:
                out = json.load(f)
        except Exception:
            out = {}

    wanted = [x.strip() for x in args.models.split(",") if x.strip()]
    for m in wanted:
        try:
            if m == "piiranha":
                out[m] = finalize_macro(eval_hf_token_cls("iiiorg/piiranha-v1-detect-personal-information", sets))
            elif m == "horizon":
                out[m] = finalize_macro(eval_hf_token_cls("Horizon-Labs/pii-redactor-small", sets))
            elif m == "presidio":
                out[m] = finalize_macro(eval_presidio(sets))
            elif m == "gliner2":
                out[m] = finalize_macro(eval_gliner("fastino/gliner2-privacy-filter-PII-multi", sets, is_v2=True))
            elif m == "gliner_nv":
                out[m] = finalize_macro(eval_gliner("nvidia/gliner-PII", sets, is_v2=False))
            with open(args.out_json, "w") as f:
                json.dump(out, f, indent=2)
            print(f"==> Saved {m} macro_5gold: {out[m].get('macro_5gold')}", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[WARN] Competitor {m} failed: {e}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproducible 8-Benchmark Evaluation Harness for pf-Loop and openai/privacy-filter.

Match Rules (applied identically after leading/trailing ASCII whitespace trim):
  - Strict  : exact [start, end) byte span AND exact 8-category label match.
  - Relax   : greedy 1-to-1 match with byte IoU >= 0.50 AND exact 8-category label.
  - PII-Any : character/byte-level union overlap ignoring category label.
  - Char Leak % : share of gold PII bytes left unmasked (100 - PII-Any Recall).
  - Doc Leak %  : share of positive docs containing >= 1 unmasked gold span (Relax miss).
  - Over-Mask % : share of non-PII bytes masked across all docs.
  - Clean FPR % : share of 0-PII docs with >= 1 predicted span.
  - 95% CI      : 1,000-draw document-level bootstrap percentile interval.

Evaluates:
  1-5. Frozen 5-Benchmark Gold Suite (train/data/gold_eval/gold_*.jsonl)
  6.   Samsung/CredData 35-repo holdout (train/data/gold_eval/gold_creddata.jsonl)
  7.   OpenAI PII-Masking-300k 6-lang validation holdout (47,728 docs, --ai4p-val-dir)
  8.   OpenAI SPY zero-shot Legal+Medical (8,688 docs, --spy-dir)
"""
import argparse
import bisect
import glob
import json
import os
import random
import re
import subprocess
import tempfile
import time
import numpy as np
import tiktoken

from eval_gold_suite import BENCHMARKS, CATS, GOLD_DIR

ENC = tiktoken.get_encoding("o200k_base")
CAT_TO_IDX = {c: i for i, c in enumerate(CATS)}

# Known verifier-covered secret prefixes vs verifier-blind / unseen providers
VERIFIER_SECRET_RE = re.compile(
    r"(?:sk-(?:proj-|live-|test-|ant-api\d+-)?[A-Za-z0-9_-]{18,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|AIza[0-9A-Za-z_-]{35}|glpat-[A-Za-z0-9_-]{20,}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|https?://[^/\s:@]+:[^/\s@]+@)"
)
UNSEEN_PROVIDER_RE = re.compile(r"(?:SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|npm_[A-Za-z0-9]{20,})")

AI4P_MAP = {}
for _k in ("account", "banknum", "bic", "creditcard", "cryptoaddress", "docnum",
           "driverlicense", "iban", "idcard", "passport", "socialnumber", "taxnum"):
    AI4P_MAP[_k] = "account_number"
for _k in ("bankmunicip", "bankpostcode", "bankstreet", "building", "city",
           "geocoord", "postcode", "secaddress", "street"):
    AI4P_MAP[_k] = "private_address"
for _k in ("cardexpiry", "date", "dob", "bod"):
    AI4P_MAP[_k] = "private_date"
AI4P_MAP["email"] = "private_email"
for _k in ("givenname1", "givenname2", "lastname1", "lastname2", "lastname3", "title", "username"):
    AI4P_MAP[_k] = "private_person"
AI4P_MAP["tel"] = "private_phone"
AI4P_MAP["ip"] = "private_url"
for _k in ("otp", "pass", "pin"):
    AI4P_MAP[_k] = "secret"

SPY_MAP = {
    "ID_NUM": "account_number",
    "ADDRESS": "private_address",
    "EMAIL": "private_email",
    "NAME": "private_person",
    "USERNAME": "private_person",
    "PHONE_NUM": "private_phone",
    "URL": "private_url",
}
SPY_EXCLUDED_PRED = {"secret", "private_date"}


def sanitize_line(txt: str) -> str:
    return txt.replace("\r", " ").replace("\n", " ")


def char_to_byte_spans(text: str, char_spans):
    if not char_spans:
        return []
    c2b = [0] * (len(text) + 1)
    pos = 0
    for i, ch in enumerate(text):
        pos += len(ch.encode("utf-8"))
        c2b[i + 1] = pos
    out = []
    n = len(text)
    for cs, ce, lab in char_spans:
        cs = max(0, min(int(cs), n))
        ce = max(cs, min(int(ce), n))
        if ce > cs:
            out.append((c2b[cs], c2b[ce], str(lab).lower()))
    return out


def trim_byte_span(tb: bytes, a: int, b: int, lab: str):
    n = len(tb)
    a = max(0, min(a, n))
    b = max(a, min(b, n))
    while a < b and tb[a] in (32, 9):
        a += 1
    while b > a and tb[b - 1] in (32, 9):
        b -= 1
    return (a, b, lab)


def run_pf_lines(texts, pf_args, pf_bin="./pf"):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        in_path = tf.name
        for t in texts:
            tf.write(t + "\n")
    try:
        t0 = time.perf_counter()
        p = subprocess.run(
            [pf_bin, "-j", "--stats", "--lines", "-f", in_path] + pf_args,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
        )
        wall_s = time.perf_counter() - t0
    finally:
        if os.path.exists(in_path):
            os.remove(in_path)
    fwd_tok_s = 0.0
    tot_tok = 0
    for ln in p.stderr.splitlines():
        m = re.search(r"(\d+)\s+tok.*forward\s+([\d.]+)ms\s+\(([\d.]+)\s+tok/s\)", ln)
        if m:
            tot_tok = int(m.group(1))
            fwd_tok_s = float(m.group(3))
    preds = [json.loads(line)["spans"] for line in p.stdout.splitlines() if line.strip()]
    assert len(preds) == len(texts), f"Row mismatch: got {len(preds)} vs {len(texts)}"
    return preds, wall_s, fwd_tok_s, tot_tok


def merge_intervals(spans):
    if not spans:
        return []
    ivs = sorted((a, b) for a, b in spans if b > a)
    merged = [ivs[0]]
    for a, b in ivs[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def interval_union_len(ivs):
    return sum(b - a for a, b in ivs)


def interval_inter_len(a_ivs, b_ivs):
    i = j = tot = 0
    na, nb = len(a_ivs), len(b_ivs)
    while i < na and j < nb:
        lo = max(a_ivs[i][0], b_ivs[j][0])
        hi = min(a_ivs[i][1], b_ivs[j][1])
        if hi > lo:
            tot += hi - lo
        if a_ivs[i][1] < b_ivs[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _prf(tp, fp, fn):
    p = 100.0 * tp / (tp + fp) if (tp + fp) else 100.0
    r = 100.0 * tp / (tp + fn) if (tp + fn) else 100.0
    f1 = 2.0 * p * r / (p + r) if (p + r) > 1e-9 else 0.0
    return p, r, f1


def bootstrap_ci(arr_tp, arr_fp, arr_fn, rng, n_boot=1000):
    """Vectorized 95% document-level bootstrap CI for P, R, F1."""
    n = len(arr_tp)
    if n == 0:
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    tp = arr_tp[idx].sum(axis=1).astype(np.float64)
    fp = arr_fp[idx].sum(axis=1).astype(np.float64)
    fn = arr_fn[idx].sum(axis=1).astype(np.float64)
    p = np.where(tp + fp > 0, 100.0 * tp / np.maximum(tp + fp, 1.0), 100.0)
    r = np.where(tp + fn > 0, 100.0 * tp / np.maximum(tp + fn, 1.0), 100.0)
    f = np.where(p + r > 1e-9, 2.0 * p * r / np.maximum(p + r, 1e-9), 0.0)
    return (
        (float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))),
        (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))),
        (float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))),
    )


def bootstrap_ratio_ci(arr_num, arr_den, rng, n_boot=1000, scale=100.0):
    n = len(arr_num)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    num = arr_num[idx].sum(axis=1).astype(np.float64)
    den = arr_den[idx].sum(axis=1).astype(np.float64)
    v = np.where(den > 0, scale * num / np.maximum(den, 1.0), 0.0)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def pretokenize(texts):
    cache = []
    for txt in texts:
        tb = txt.encode("utf-8")
        ids = ENC.encode(txt, disallowed_special=())
        starts, ends = [], []
        bo = 0
        for tid in ids:
            bl = len(ENC.decode_single_token_bytes(tid))
            starts.append(bo)
            bo += bl
            ends.append(bo)
        cache.append((tb, starts, ends))
    return cache


def score_dataset(
    texts, gold_byte_spans, pred_dicts,
    keep_only_cats=None, exclude_pred_cats=None,
    tok_cache=None, n_boot=1000, seed=42,
    compute_secret_splits=False,
):
    ndoc = len(texts)
    st_tp_d = np.zeros(ndoc, dtype=np.int32)
    st_fp_d = np.zeros(ndoc, dtype=np.int32)
    st_fn_d = np.zeros(ndoc, dtype=np.int32)
    rl_tp_d = np.zeros(ndoc, dtype=np.int32)
    rl_fp_d = np.zeros(ndoc, dtype=np.int32)
    rl_fn_d = np.zeros(ndoc, dtype=np.int32)
    any_inter_d = np.zeros(ndoc, dtype=np.int32)
    any_pred_d = np.zeros(ndoc, dtype=np.int32)
    any_gold_d = np.zeros(ndoc, dtype=np.int32)
    over_num_d = np.zeros(ndoc, dtype=np.int32)
    over_den_d = np.zeros(ndoc, dtype=np.int32)
    pos_doc_d = np.zeros(ndoc, dtype=np.int32)
    leak_doc_d = np.zeros(ndoc, dtype=np.int32)
    clean_doc_d = np.zeros(ndoc, dtype=np.int32)
    clean_fp_d = np.zeros(ndoc, dtype=np.int32)

    # Token-level (for OpenAI benchmarks when tok_cache is provided)
    tk_tp = tk_fp = tk_fn = 0
    bk_tp = bk_fp = bk_fn = 0

    # Per-category accumulators (Relax span + Char leak + Doc leak)
    cat_tp = {c: 0 for c in CATS}
    cat_fp = {c: 0 for c in CATS}
    cat_fn = {c: 0 for c in CATS}
    cat_gold_spans = {c: 0 for c in CATS}
    cat_gold_bytes = {c: 0 for c in CATS}
    cat_cov_bytes = {c: 0 for c in CATS}
    cat_pos_docs = {c: 0 for c in CATS}
    cat_leak_docs = {c: 0 for c in CATS}

    # 9x9 confusion matrix: rows = gold [0..7 cats, 8 = O], cols = pred [0..7 cats, 8 = O]
    conf = np.zeros((9, 9), dtype=np.int64)

    # Secret verifier-covered vs verifier-blind vs unseen-provider split
    sec_splits = {
        "verifier_covered": [0, 0],  # [hit, total]
        "verifier_blind":   [0, 0],
        "unseen_provider":  [0, 0],
    }

    for i in range(ndoc):
        tb = tok_cache[i][0] if tok_cache is not None else texts[i].encode("utf-8")
        blen = len(tb)

        gs = []
        for a, b, lab in gold_byte_spans[i]:
            if keep_only_cats and lab not in keep_only_cats:
                continue
            sp = trim_byte_span(tb, a, b, lab)
            if sp[1] > sp[0]:
                gs.append(sp)
        ps = []
        for s in pred_dicts[i]:
            lab = str(s["label"]).lower()
            if exclude_pred_cats and lab in exclude_pred_cats:
                continue
            if keep_only_cats and lab not in keep_only_cats:
                continue
            sp = trim_byte_span(tb, int(s["start"]), int(s["end"]), lab)
            if sp[1] > sp[0]:
                ps.append(sp)

        if not gs:
            clean_doc_d[i] = 1
            if ps:
                clean_fp_d[i] = 1
        else:
            pos_doc_d[i] = 1

        # 1. Strict exact span match
        gset, pset = set(gs), set(ps)
        stp = len(gset & pset)
        st_tp_d[i] = stp
        st_fp_d[i] = len(pset) - stp
        st_fn_d[i] = len(gset) - stp

        # 2. Relax IoU >= 0.50 + exact category (greedy 1-to-1)
        used_p = [False] * len(ps)
        used_g_any = [False] * len(gs)
        used_p_any = [False] * len(ps)
        doc_has_leak = False
        doc_cats_present = set()
        doc_cats_leaked = set()

        for gi, (ga, gb, gl) in enumerate(gs):
            if gl in cat_gold_spans:
                cat_gold_spans[gl] += 1
                doc_cats_present.add(gl)
            best_j, best_iou = -1, 0.0
            for j, (pa, pb, pl) in enumerate(ps):
                if used_p[j] or pl != gl:
                    continue
                inter = min(pb, gb) - max(pa, ga)
                if inter <= 0:
                    continue
                iou = inter / float((pb - pa) + (gb - ga) - inter)
                if iou >= 0.50 and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                used_p[best_j] = True
                used_g_any[gi] = True
                used_p_any[best_j] = True
                rl_tp_d[i] += 1
                if gl in cat_tp:
                    cat_tp[gl] += 1
                    conf[CAT_TO_IDX[gl], CAT_TO_IDX[gl]] += 1
            else:
                rl_fn_d[i] += 1
                doc_has_leak = True
                if gl in cat_fn:
                    cat_fn[gl] += 1
                    doc_cats_leaked.add(gl)

            # Secret verifier-covered / verifier-blind / unseen-provider split (any overlap IoU >= 0.5 or byte coverage >= 0.5)
            if compute_secret_splits and gl == "secret":
                sub_s = tb[ga:gb].decode("utf-8", errors="ignore")
                covered_by_any = any(
                    (min(pb, gb) - max(pa, ga)) >= 0.5 * (gb - ga)
                    for pa, pb, _ in ps
                )
                if UNSEEN_PROVIDER_RE.search(sub_s):
                    sec_splits["unseen_provider"][1] += 1
                    if covered_by_any:
                        sec_splits["unseen_provider"][0] += 1
                elif VERIFIER_SECRET_RE.search(sub_s):
                    sec_splits["verifier_covered"][1] += 1
                    if covered_by_any:
                        sec_splits["verifier_covered"][0] += 1
                else:
                    sec_splits["verifier_blind"][1] += 1
                    if covered_by_any:
                        sec_splits["verifier_blind"][0] += 1

        # Confusion matrix for unmatched gold spans (wrong label vs missed -> O)
        for gi, (ga, gb, gl) in enumerate(gs):
            if used_g_any[gi] or gl not in CAT_TO_IDX:
                continue
            best_j, best_iou = -1, 0.0
            for j, (pa, pb, pl) in enumerate(ps):
                if used_p_any[j] or pl not in CAT_TO_IDX:
                    continue
                inter = min(pb, gb) - max(pa, ga)
                if inter <= 0:
                    continue
                iou = inter / float((pb - pa) + (gb - ga) - inter)
                if iou >= 0.30 and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                used_p_any[best_j] = True
                conf[CAT_TO_IDX[gl], CAT_TO_IDX[ps[best_j][2]]] += 1
            else:
                conf[CAT_TO_IDX[gl], 8] += 1  # Missed -> O

        for j, (_, _, pl) in enumerate(ps):
            if not used_p[j]:
                rl_fp_d[i] += 1
                if pl in cat_fp:
                    cat_fp[pl] += 1
            if not used_p_any[j] and pl in CAT_TO_IDX:
                conf[8, CAT_TO_IDX[pl]] += 1  # O -> FP

        if gs and doc_has_leak:
            leak_doc_d[i] = 1
        for c in doc_cats_present:
            cat_pos_docs[c] += 1
            if c in doc_cats_leaked:
                cat_leak_docs[c] += 1

        # 3. Char/byte PII-Any + Char Leak + Over-Masking + Per-category Char Leak
        g_ivs = merge_intervals([(a, b) for a, b, _ in gs])
        p_ivs = merge_intervals([(a, b) for a, b, _ in ps])
        g_len = interval_union_len(g_ivs)
        p_len = interval_union_len(p_ivs)
        inter_len = interval_inter_len(g_ivs, p_ivs)
        any_gold_d[i] = g_len
        any_pred_d[i] = p_len
        any_inter_d[i] = inter_len
        over_num_d[i] = max(0, p_len - inter_len)
        over_den_d[i] = max(0, blen - g_len)

        for c in doc_cats_present:
            c_ivs = merge_intervals([(a, b) for a, b, l in gs if l == c])
            cat_gold_bytes[c] += interval_union_len(c_ivs)
            cat_cov_bytes[c] += interval_inter_len(c_ivs, p_ivs)

        # 4. Optional token-level metrics (for exact OpenAI comparison)
        if tok_cache is not None:
            _, t_s, t_e = tok_cache[i]
            T = len(t_s)
            g_tok = {}
            for ga, gb, gl in gs:
                j = bisect.bisect_right(t_e, ga)
                while j < T and t_s[j] < gb:
                    g_tok[j] = gl
                    j += 1
            p_tok = {}
            for pa, pb, pl in ps:
                j = bisect.bisect_right(t_e, pa)
                while j < T and t_s[j] < pb:
                    p_tok[j] = pl
                    j += 1
            for k in set(g_tok.keys()) | set(p_tok.keys()):
                gt = g_tok.get(k)
                pt = p_tok.get(k)
                if gt is not None and pt is not None:
                    bk_tp += 1
                    if gt == pt:
                        tk_tp += 1
                    else:
                        tk_fp += 1
                        tk_fn += 1
                elif pt is not None:
                    bk_fp += 1
                    tk_fp += 1
                else:
                    bk_fn += 1
                    tk_fn += 1

    st_p, st_r, st_f1 = _prf(int(st_tp_d.sum()), int(st_fp_d.sum()), int(st_fn_d.sum()))
    rl_p, rl_r, rl_f1 = _prf(int(rl_tp_d.sum()), int(rl_fp_d.sum()), int(rl_fn_d.sum()))
    any_p, any_r, any_f1 = _prf(
        int(any_inter_d.sum()),
        int((any_pred_d - any_inter_d).sum()),
        int((any_gold_d - any_inter_d).sum()),
    )
    char_leak = 100.0 - any_r if any_gold_d.sum() > 0 else 0.0
    pos_docs = int(pos_doc_d.sum())
    doc_leak = 100.0 * int(leak_doc_d.sum()) / max(pos_docs, 1) if pos_docs > 0 else 0.0
    over_mask = 100.0 * int(over_num_d.sum()) / max(int(over_den_d.sum()), 1)
    clean_tot = int(clean_doc_d.sum())
    clean_fp = int(clean_fp_d.sum())
    clean_fpr = 100.0 * clean_fp / clean_tot if clean_tot > 0 else None

    rng = np.random.default_rng(seed)
    st_ci_p, st_ci_r, st_ci_f = bootstrap_ci(st_tp_d, st_fp_d, st_fn_d, rng, n_boot)
    rl_ci_p, rl_ci_r, rl_ci_f = bootstrap_ci(rl_tp_d, rl_fp_d, rl_fn_d, rng, n_boot)
    char_leak_ci = bootstrap_ratio_ci(any_gold_d - any_inter_d, any_gold_d, rng, n_boot)
    doc_leak_ci = bootstrap_ratio_ci(leak_doc_d, pos_doc_d, rng, n_boot) if pos_docs > 0 else (0.0, 0.0)

    per_cat = {}
    for c in CATS:
        cp, cr, cf = _prf(cat_tp[c], cat_fp[c], cat_fn[c])
        cl = 100.0 * (1.0 - cat_cov_bytes[c] / max(cat_gold_bytes[c], 1)) if cat_gold_bytes[c] > 0 else None
        dl = 100.0 * cat_leak_docs[c] / max(cat_pos_docs[c], 1) if cat_pos_docs[c] > 0 else None
        per_cat[c] = {
            "gold_spans": cat_gold_spans[c],
            "p": round(cp, 2), "r": round(cr, 2), "f1": round(cf, 2),
            "char_leak": round(cl, 2) if cl is not None else None,
            "doc_leak": round(dl, 2) if dl is not None else None,
        }

    out = {
        "n_docs": ndoc,
        "pos_docs": pos_docs,
        "clean_docs": clean_tot,
        "clean_fp_docs": clean_fp,
        "gold_spans": int(rl_tp_d.sum() + rl_fn_d.sum()),
        "strict": {"p": round(st_p, 2), "r": round(st_r, 2), "f1": round(st_f1, 2),
                   "f1_ci": [round(st_ci_f[0], 2), round(st_ci_f[1], 2)],
                   "r_ci": [round(st_ci_r[0], 2), round(st_ci_r[1], 2)]},
        "relax":  {"p": round(rl_p, 2), "r": round(rl_r, 2), "f1": round(rl_f1, 2),
                   "f1_ci": [round(rl_ci_f[0], 2), round(rl_ci_f[1], 2)],
                   "r_ci": [round(rl_ci_r[0], 2), round(rl_ci_r[1], 2)]},
        "pii_any": {"p": round(any_p, 2), "r": round(any_r, 2), "f1": round(any_f1, 2)},
        "char_leak": round(char_leak, 2),
        "char_leak_ci": [round(char_leak_ci[0], 2), round(char_leak_ci[1], 2)],
        "doc_leak": round(doc_leak, 2),
        "doc_leak_ci": [round(doc_leak_ci[0], 2), round(doc_leak_ci[1], 2)],
        "over_mask": round(over_mask, 3),
        "clean_fpr": round(clean_fpr, 2) if clean_fpr is not None else None,
        "per_cat": per_cat,
        "confusion_9x9": conf.tolist(),
    }
    if tok_cache is not None:
        tp, tr, tf = _prf(tk_tp, tk_fp, tk_fn)
        bp, br, bf = _prf(bk_tp, bk_fp, bk_fn)
        out["tok_typed"] = {"p": round(tp, 2), "r": round(tr, 2), "f1": round(tf, 2)}
        out["tok_bin"] = {"p": round(bp, 2), "r": round(br, 2), "f1": round(bf, 2)}
    if compute_secret_splits:
        out["secret_splits"] = {
            k: {"hit": v[0], "tot": v[1], "recall": round(100.0 * v[0] / max(v[1], 1), 2) if v[1] else None}
            for k, v in sec_splits.items()
        }
    return out


def compute_mode_agreement(preds_a, preds_b):
    """Exact span-level Jaccard agreement between two modes across docs."""
    inter = union = diff_docs = 0
    for pa, pb in zip(preds_a, preds_b):
        sa = {(int(s["start"]), int(s["end"]), s["label"]) for s in pa}
        sb = {(int(s["start"]), int(s["end"]), s["label"]) for s in pb}
        if sa != sb:
            diff_docs += 1
        inter += len(sa & sb)
        union += len(sa | sb)
    return {
        "span_agreement_pct": round(100.0 * inter / max(union, 1), 2),
        "doc_disagreement_pct": round(100.0 * diff_docs / max(len(preds_a), 1), 2),
        "diff_docs": diff_docs,
        "tot_docs": len(preds_a),
    }


def load_gold_jsonl(path):
    texts, golds = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            txt = sanitize_line(r["text"])
            texts.append(txt)
            golds.append(char_to_byte_spans(txt, r["spans"]))
    return texts, golds


def load_ai4p_val(val_dir):
    files = sorted(glob.glob(os.path.join(val_dir, "*.jsonl")))
    lang_map = {
        "1english_openpii_8k.jsonl": "English",
        "dutch_openpii_7k.jsonl": "Dutch",
        "french_openpii_8k.jsonl": "French",
        "german_openpii_8k.jsonl": "German",
        "italian_openpiii_8k.jsonl": "Italian",
        "spanish_openpii_8k.jsonl": "Spanish",
    }
    texts, golds, langs = [], [], []
    for fp in files:
        lname = lang_map.get(os.path.basename(fp), os.path.basename(fp))
        with open(fp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                txt = sanitize_line(r["source_text"])
                cs = []
                for m in r["privacy_mask"]:
                    lab = AI4P_MAP.get(m["label"].lower())
                    if lab:
                        cs.append((int(m["start"]), int(m["end"]), lab))
                texts.append(txt)
                golds.append(char_to_byte_spans(txt, cs))
                langs.append(lname)
    return texts, golds, langs


def load_spy(spy_dir):
    from faker import Faker

    def _load_one(jp):
        Faker.seed(0)
        random.seed(0)
        faker = Faker()
        ent_funcs = {
            "EMAIL": [faker.ascii_email, faker.ascii_free_email],
            "NAME": [faker.name],
            "URL": [lambda: faker.uri(deep=1), lambda: faker.uri(deep=2)],
            "PHONE_NUM": [faker.phone_number],
            "ID_NUM": [faker.ripe_id, faker.msisdn, faker.ssn, faker.sbn9, faker.isbn10,
                       faker.isbn13, faker.credit_card_number, faker.aba, faker.bban, faker.iban],
            "ADDRESS": [faker.street_address],
            "USERNAME": [faker.user_name],
        }
        rows = [json.loads(l) for l in open(jp, encoding="utf-8")]
        n = len(rows)
        profiles = {}
        for et, funcs in ent_funcs.items():
            vals = []
            for i, fn in enumerate(funcs):
                cnt = n // len(funcs) + (1 if i < n % len(funcs) else 0)
                vals.extend(fn() for _ in range(cnt))
            random.shuffle(vals)
            profiles[et] = vals
        texts, golds = [], []
        for idx, r in enumerate(rows):
            parts, spans, pos = [], [], 0
            for tok, tag, spc in zip(r["tokens"], r["ent_tags"], r["trailing_whitespaces"]):
                if tag.startswith("B-"):
                    et = tag[2:]
                    val = sanitize_line(profiles[et][idx] if et in profiles else tok)
                    st = pos
                    parts.append(val)
                    pos += len(val)
                    mapped = SPY_MAP.get(et)
                    if mapped:
                        spans.append((st, pos, mapped))
                    if spc:
                        parts.append(" ")
                        pos += 1
                else:
                    t = sanitize_line(tok)
                    parts.append(t)
                    pos += len(t)
                    if spc and not t.endswith(" "):
                        parts.append(" ")
                        pos += 1
            full = "".join(parts)
            texts.append(full)
            golds.append(char_to_byte_spans(full, spans))
        return texts, golds

    lt, lg = _load_one(os.path.join(spy_dir, "legal_questions_placeholders.jsonl"))
    mt, mg = _load_one(os.path.join(spy_dir, "medical_consultations_placeholders.jsonl"))
    return lt + mt, lg + mg


def print_summary_row(name, sc, speed_s):
    fpr = f"{sc['clean_fpr']:5.1f}%" if sc["clean_fpr"] is not None else "  n/a "
    st = sc["strict"]
    rl = sc["relax"]
    print(
        f"{name:18s} | {sc['n_docs']:6,d} | {sc['gold_spans']:7,d} | "
        f"S:{st['f1']:5.2f}% [{st['f1_ci'][0]:5.2f},{st['f1_ci'][1]:5.2f}] "
        f"(P{st['p']:5.1f}/R{st['r']:5.1f}) | "
        f"R:{rl['f1']:5.2f}% (R{rl['r']:5.1f}) | "
        f"CLeak:{sc['char_leak']:5.2f}% | DLeak:{sc['doc_leak']:5.1f}% | "
        f"OM:{sc['over_mask']:5.2f}% | FPR:{fpr} | {speed_s}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pf-bin", default="./pf")
    ap.add_argument("--ai4p-val-dir", default="")
    ap.add_argument("--spy-dir", default="")
    ap.add_argument("--out-json", default="train/data/eval_all_results.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--modes", default="fast,turbo,strict,baseline",
                    help="Comma-separated subset of ultra,fast,turbo,strict,deep,k2,k4,k8,baseline")
    ap.add_argument("--model-dir", default="", help="Optional --model dir passed to ./pf (e.g. model/pf_loop_nano)")
    args = ap.parse_args()

    extra_m = ["--model", args.model_dir] if args.model_dir else []
    tag_m = os.path.basename(args.model_dir.rstrip("/")) if args.model_dir else "pf-Loop"
    mode_defs = {
        "ultra":    (f"{tag_m} ultra",       extra_m + ["--screen-mode", "ultra"]),
        "fast":     (f"{tag_m} fast",        extra_m + ["--screen-mode", "fast"]),
        "turbo":    (f"{tag_m} turbo",       extra_m + ["--screen-mode", "turbo"]),
        "strict":   (f"{tag_m} strict",      extra_m + ["--screen-mode", "strict"]),
        "deep":     (f"{tag_m} deep",        extra_m + ["--screen-mode", "deep"]),
        "k2":       (f"{tag_m} k2",          extra_m + ["--screen-mode", "k2"]),
        "k4":       (f"{tag_m} k4",          extra_m + ["--screen-mode", "k4"]),
        "k8":       (f"{tag_m} k8",          extra_m + ["--screen-mode", "k8"]),
        "baseline": ("openai/privacy-filter", ["--no-loop", "--no-screen"]),
    }
    req_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad_modes = [m for m in req_modes if m not in mode_defs]
    if bad_modes:
        raise ValueError(f"Unknown --modes entries: {bad_modes}. Valid: {sorted(mode_defs.keys())}")
    active_modes = req_modes

    results = {"match_rules": {
        "strict": "exact [start, end) byte span + exact 8-category label after whitespace trim",
        "relax": "greedy 1-to-1 match with byte IoU >= 0.50 + exact 8-category label",
        "pii_any": "byte-level union overlap ignoring label",
        "char_leak": "100 - PII-Any Recall (share of gold PII bytes left unmasked)",
        "doc_leak": "share of positive docs with >= 1 Relax-missed gold span",
        "over_mask": "share of non-PII bytes masked across all docs",
        "ci": f"95% document-level bootstrap ({args.n_boot} resamples)",
    }, "modes": {}}

    # 1. Frozen 5 Gold Benchmarks + CredData 35-repo Holdout
    gold_sets = list(BENCHMARKS)
    cred_path = os.path.join(GOLD_DIR, "gold_creddata.jsonl")
    if os.path.exists(cred_path):
        gold_sets.append(("CredData-35", "gold_creddata.jsonl"))

    loaded_gold = {}
    for bname, fn in gold_sets:
        t, g = load_gold_jsonl(os.path.join(GOLD_DIR, fn))
        tc = pretokenize(t) if bname == "CredData-35" else None
        loaded_gold[bname] = (t, g, tc)

    # Optional OpenAI PII-Masking-300k & SPY
    ai4p_data = None
    if args.ai4p_val_dir and os.path.isdir(args.ai4p_val_dir):
        t, g, langs = load_ai4p_val(args.ai4p_val_dir)
        ai4p_data = (t, g, langs, pretokenize(t))
        print(f"Loaded PII-Masking-300k val: {len(t):,} docs across 6 languages", flush=True)
    spy_data = None
    if args.spy_dir and os.path.isdir(args.spy_dir):
        t, g = load_spy(args.spy_dir)
        spy_data = (t, g, pretokenize(t))
        print(f"Loaded SPY zero-shot: {len(t):,} docs", flush=True)

    saved_preds_gold = {bname: {} for bname, _ in gold_sets}

    for mkey in active_modes:
        mname, margs = mode_defs[mkey]
        print("\n" + "=" * 145)
        print(f"MODEL: {mname}  ({' '.join(margs)})")
        print("=" * 145)
        mres = {"benchmarks": {}, "confusion_5gold_9x9": np.zeros((9, 9), dtype=np.int64)}

        # Frozen 5 + CredData-35
        for bname, _ in gold_sets:
            texts, golds, tc = loaded_gold[bname]
            preds, wall_s, fwd_tok_s, tot_tok = run_pf_lines(texts, margs, args.pf_bin)
            saved_preds_gold[bname][mkey] = preds
            keep_c = {"secret"} if bname == "CredData-35" else None
            sec_sp = bname in ("Secrets+Clean", "CredData-35")
            sc = score_dataset(texts, golds, preds, keep_only_cats=keep_c, tok_cache=tc,
                               n_boot=args.n_boot, compute_secret_splits=sec_sp)
            sc["speed"] = {"fwd_tok_s": round(fwd_tok_s, 1), "wall_s": round(wall_s, 2), "tot_tok": tot_tok}
            mres["benchmarks"][bname] = sc
            if bname != "CredData-35":
                mres["confusion_5gold_9x9"] += np.asarray(sc["confusion_9x9"], dtype=np.int64)
            sp_str = f"{fwd_tok_s/1e3:6.1f}k tok/s ({wall_s:4.1f}s)"
            print_summary_row(bname, sc, sp_str)
            if sec_sp and "secret_splits" in sc:
                ss = sc["secret_splits"]
                print(
                    f"    secret splits: verifier-covered={ss['verifier_covered']['recall']}% ({ss['verifier_covered']['hit']}/{ss['verifier_covered']['tot']}) | "
                    f"verifier-blind={ss['verifier_blind']['recall']}% ({ss['verifier_blind']['hit']}/{ss['verifier_blind']['tot']}) | "
                    f"unseen-provider={ss['unseen_provider']['recall']}% ({ss['unseen_provider']['hit']}/{ss['unseen_provider']['tot']})",
                    flush=True,
                )
            if bname == "CredData-35" and "tok_typed" in sc:
                tt = sc["tok_typed"]
                print(f"    CredData secret Token P={tt['p']:.2f}% R={tt['r']:.2f}% F1={tt['f1']:.2f}%", flush=True)

        # Macro average over the 5 frozen gold benchmarks
        f5 = [mres["benchmarks"][bn] for bn, _ in BENCHMARKS]
        mres["macro_5gold"] = {
            "strict_f1": round(sum(x["strict"]["f1"] for x in f5) / len(f5), 2),
            "strict_p":  round(sum(x["strict"]["p"] for x in f5) / len(f5), 2),
            "strict_r":  round(sum(x["strict"]["r"] for x in f5) / len(f5), 2),
            "relax_f1":  round(sum(x["relax"]["f1"] for x in f5) / len(f5), 2),
            "relax_r":   round(sum(x["relax"]["r"] for x in f5) / len(f5), 2),
            "pii_any_f1": round(sum(x["pii_any"]["f1"] for x in f5) / len(f5), 2),
            "char_leak": round(sum(x["char_leak"] for x in f5) / len(f5), 2),
            "doc_leak":  round(sum(x["doc_leak"] for x in f5) / len(f5), 2),
            "over_mask": round(sum(x["over_mask"] for x in f5) / len(f5), 3),
        }
        m5 = mres["macro_5gold"]
        print("-" * 145)
        print(
            f"{'5-GOLD MACRO':18s} | {sum(x['n_docs'] for x in f5):6,d} | {sum(x['gold_spans'] for x in f5):7,d} | "
            f"S:{m5['strict_f1']:5.2f}% (P{m5['strict_p']:5.1f}/R{m5['strict_r']:5.1f}) | "
            f"R:{m5['relax_f1']:5.2f}% (R{m5['relax_r']:5.1f}) | "
            f"CLeak:{m5['char_leak']:5.2f}% | DLeak:{m5['doc_leak']:5.1f}% | OM:{m5['over_mask']:5.2f}%",
            flush=True,
        )

        # OpenAI Benchmark 1: PII-Masking-300k (47,728 docs, 6 languages)
        if ai4p_data is not None:
            texts, golds, langs, tc = ai4p_data
            preds, wall_s, fwd_tok_s, tot_tok = run_pf_lines(texts, margs, args.pf_bin)
            sc = score_dataset(texts, golds, preds, tok_cache=tc, n_boot=args.n_boot)
            sc["speed"] = {"fwd_tok_s": round(fwd_tok_s, 1), "wall_s": round(wall_s, 2), "tot_tok": tot_tok}
            sc["by_lang"] = {}
            for ln in ("Dutch", "English", "French", "German", "Italian", "Spanish"):
                idx = [i for i, l in enumerate(langs) if l == ln]
                if not idx:
                    continue
                lsc = score_dataset(
                    [texts[i] for i in idx], [golds[i] for i in idx], [preds[i] for i in idx],
                    tok_cache=[tc[i] for i in idx], n_boot=200,
                )
                sc["by_lang"][ln] = {
                    "n_docs": len(idx),
                    "tok_typed": lsc["tok_typed"],
                    "tok_bin": lsc["tok_bin"],
                    "strict_f1": lsc["strict"]["f1"],
                    "char_leak": lsc["char_leak"],
                }
            mres["benchmarks"]["PII-Masking-300k"] = sc
            print_summary_row("PII-Masking-300k", sc, f"{fwd_tok_s/1e3:6.1f}k tok/s ({wall_s:4.1f}s)")
            tt, tb = sc["tok_typed"], sc["tok_bin"]
            print(f"    6-Lang Token: Typed P={tt['p']:.2f}% R={tt['r']:.2f}% F1={tt['f1']:.2f}% | Bin P={tb['p']:.2f}% R={tb['r']:.2f}% F1={tb['f1']:.2f}%", flush=True)
            for ln, linfo in sc["by_lang"].items():
                ltt = linfo["tok_typed"]
                print(f"      {ln:8s} ({linfo['n_docs']:5d}) | Typed Tok P={ltt['p']:5.1f}% R={ltt['r']:5.1f}% F1={ltt['f1']:5.2f}% | Exact Span={linfo['strict_f1']:5.2f}% | CLeak={linfo['char_leak']:4.2f}%", flush=True)

        # OpenAI Benchmark 2: SPY Zero-Shot (8,688 docs)
        if spy_data is not None:
            texts, golds, tc = spy_data
            preds, wall_s, fwd_tok_s, tot_tok = run_pf_lines(texts, margs, args.pf_bin)
            sc = score_dataset(texts, golds, preds, exclude_pred_cats=SPY_EXCLUDED_PRED,
                               tok_cache=tc, n_boot=args.n_boot)
            sc["speed"] = {"fwd_tok_s": round(fwd_tok_s, 1), "wall_s": round(wall_s, 2), "tot_tok": tot_tok}
            mres["benchmarks"]["SPY-ZeroShot"] = sc
            print_summary_row("SPY-ZeroShot", sc, f"{fwd_tok_s/1e3:6.1f}k tok/s ({wall_s:4.1f}s)")
            tt, tb = sc["tok_typed"], sc["tok_bin"]
            print(f"    SPY Token: Typed P={tt['p']:.2f}% R={tt['r']:.2f}% F1={tt['f1']:.2f}% | Bin P={tb['p']:.2f}% R={tb['r']:.2f}% F1={tb['f1']:.2f}%", flush=True)

        mres["confusion_5gold_9x9"] = mres["confusion_5gold_9x9"].tolist()
        results["modes"][mkey] = mres

    # Mode agreement across fast / turbo / strict on the 5 frozen gold sets + CredData
    agree = {}
    for pair in (("fast", "turbo"), ("fast", "strict"), ("turbo", "strict")):
        if pair[0] in active_modes and pair[1] in active_modes:
            all_a, all_b = [], []
            for bname, _ in gold_sets:
                all_a.extend(saved_preds_gold[bname][pair[0]])
                all_b.extend(saved_preds_gold[bname][pair[1]])
            agree[f"{pair[0]}_vs_{pair[1]}"] = compute_mode_agreement(all_a, all_b)
    results["mode_agreement"] = agree
    if agree:
        print("\n=== Mode Span-Level Agreement (5 Gold + CredData) ===")
        for k, v in agree.items():
            print(f"  {k:18s}: span Jaccard={v['span_agreement_pct']:.2f}% | docs differing={v['diff_docs']}/{v['tot_docs']} ({v['doc_disagreement_pct']:.2f}%)")

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote full evaluation report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

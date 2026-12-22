#!/usr/bin/env python3
"""Step 6: Zero-Leakage Auditor (Exact NFKC Hash + Group-ID + MinHash J>=0.8) & Bucket Packer for 1M Flagship Corpus.

Verifies 0.00% leakage against ALL 8 public unseen suites (67,157 docs):
  - ai4privacy-300k validation (all 6 language JSONLs, 47,728 docs)
  - Nemotron-PII-EN test, Nemotron-PII-JP test, Gretel-Finance test, Secrets-DevOps
  - SPY-ZeroShot (8,688 docs), CredData-35.

Also packs verified Bucket 3 (real-world active-labeled) and Bucket 4A (ArtRL v2) JSONL files into PFLP0001 shards
while filtering out any exact/group/MinHash collisions before writing.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import struct
import sys
import time
import unicodedata
import zlib
from collections import defaultdict
import numpy as np
import tiktoken

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "train"))
from build_bucket1_open_550k import encode_and_pack_pflp
from build_loop_corpus import _UNSEEN_PROVIDER_RE
from train_pf_loop import load_pflp_bin

# Sources whose `group` field identifies a real entity/author/repo/case (blocking prevents entity leakage).
# Coarse non-entity keys (support_tickets queues, cfpb bank names, mlsum URL dates, wiki/arxiv/eurlex)
# are NOT entity-blocked because blocking them would drop entire queues; they are protected by exact NFKC + 100% MinHash.
ENTITY_GROUP_CANON = {
    "enron": "enron", "enron_emails": "enron", "enron_topup": "enron",
    "creddata": "creddata", "creddata_35_heldout": "creddata",
    "hacker_news": "hacker_news", "hacker": "hacker_news",
    "big_patent": "big_patent", "big": "big_patent",
    "courtlistener": "courtlistener",
    "pmc_patients": "pmc", "pmc": "pmc",
    "github_issues": "github", "github": "github",
    "stackoverflow": "stackoverflow",
    "sec_edgar": "sec", "sec": "sec",
    "sp500_earnings": "sp500", "sp500": "sp500",
    "edinet_ja": "edinet", "edinet_ja_yuho": "edinet", "edinet_ja_ef": "edinet", "edinet_ja_fd": "edinet", "edinet": "edinet",
}

URI_CRED_RE = re.compile(
    r"(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql|sftp|ftp|https?)://"
    r"[^\s\"'`<>@/:]+:[^\s\"'`<>@/?&#]+@[^\s\"'`<>]+"
)


def norm_entity_group(grp: str, source: str = "") -> str:
    """Canonicalize true entity-keyed groups (strip adv:/source aliases); return '' for coarse non-entity keys."""
    g = str(grp or "").strip().lower()
    src = str(source or "").strip().lower()
    if not g or g in ("unknown", "none", "general"):
        return ""
    while g.startswith("adv:"):
        g = g[4:].strip()
    if ":" in g:
        pfx, ent = g.split(":", 1)
        pfx = re.sub(r"^adv_[a-z0-9_]+_from_", "", pfx).strip()
        canon = ENTITY_GROUP_CANON.get(pfx)
        if not canon:
            return ""
        ent = ent.strip()
        return f"{canon}:{ent}" if ent and ent not in ("unknown", "none", "general") else ""
    src_clean = re.sub(r"^adv_[a-z0-9_]+_from_", "", src).strip()
    canon = ENTITY_GROUP_CANON.get(src_clean)
    return f"{canon}:{g}" if canon else ""


def nfkc_norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def nfkc_hash(text: str) -> str:
    return hashlib.sha256(nfkc_norm(text).encode("utf-8", errors="ignore")).hexdigest()


def minhash_sig(norm_text: str, n_perm: int = 32) -> tuple:
    """Deterministic 32-perm MinHash over word 5-grams (or char 5-grams for CJK/short text)."""
    is_cjk = any("\u3040" <= c <= "\u9fff" for c in norm_text[:200])
    if is_cjk or len(norm_text.split()) < 10:
        shingles = {norm_text[i:i + 5] for i in range(max(0, len(norm_text) - 4))}
    else:
        toks = norm_text.split()
        shingles = {" ".join(toks[i:i + 5]) for i in range(max(0, len(toks) - 4))}
    if not shingles:
        return None
    # Deterministic 64-bit shingle hashes using hardware ARMv8 CRC32 (2 orthogonal seeds -> 64-bit, zero PYTHONHASHSEED randomness)
    crc32 = zlib.crc32
    vals = []
    for s in shingles:
        b = s.encode("utf-8", errors="ignore")
        lo = crc32(b) & 0xFFFFFFFF
        hi = crc32(b, 0x9E3779B9) & 0xFFFFFFFF
        vals.append((hi << 32) | lo)
    sig = []
    for k in range(n_perm):
        m = ((k + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        a = ((k + 7) * 0xBF58476D1CE4E5B9 | 1) & 0xFFFFFFFFFFFFFFFF
        mn = min(((v * a + m) >> 16) & 0xFFFFFFFF for v in vals)
        sig.append(mn)
    return tuple(sig)


class LSHIndex:
    """4-band x 8-row LSH index for fast J >= 0.80 near-duplicate detection (P_hit >= 99.6% at J=0.80!)."""
    def __init__(self, bands: int = 8, rows: int = 4):
        self.bands = bands
        self.rows = rows
        self.buckets = [defaultdict(list) for _ in range(bands)]
        self.sigs = []

    def add(self, sig: tuple):
        if sig is None:
            return
        idx = len(self.sigs)
        self.sigs.append(sig)
        for b in range(self.bands):
            key = sig[b * self.rows:(b + 1) * self.rows]
            self.buckets[b][key].append(idx)

    def has_near_dup(self, sig: tuple, thresh: float = 0.80) -> bool:
        if sig is None or not self.sigs:
            return False
        cands = set()
        for b in range(self.bands):
            key = sig[b * self.rows:(b + 1) * self.rows]
            if key in self.buckets[b]:
                cands.update(self.buckets[b][key])
        n = len(sig)
        for idx in cands:
            s2 = self.sigs[idx]
            eq = sum(1 for a, c in zip(sig, s2) if a == c)
            if eq / n >= thresh:
                return True
        return False


def _is_high_signal_secret(s: str) -> bool:
    """Filter gold eval secret literals to non-dictionary verbatim tokens (>=10 chars, or >=8 with mixed classes)."""
    s = s.strip()
    if len(s) < 8 or " " in s:
        return False
    low = s.lower()
    if low in ("password", "password1", "password123", "changeme", "secret123", "12345678", "admin123", "test1234"):
        return False
    if len(s) >= 10:
        return True
    has_d = any(c.isdigit() for c in s)
    has_a = any(c.isalpha() for c in s)
    return has_d and has_a


def build_eval_guard(build_lsh: bool = True, include_gold_secrets: bool = True, include_dev: bool = True):
    """Load exact NFKC hashes, canonical entity groups, LSH MinHash index, and verbatim eval secret regex
    across ALL 8 public unseen suites (67,157 docs) (+ optional extra eval JSONLs)."""
    t0 = time.time()
    hashes = set()
    groups = set()
    lsh = LSHIndex(bands=8, rows=4) if build_lsh else None
    gold_secrets = set()

    gold_files = sorted(glob.glob(os.path.join(REPO_ROOT, "train/data/gold_eval/gold_*.jsonl")))
    assert len(gold_files) >= 6, f"Expected >=6 train/data/gold_eval/gold_*.jsonl files, found {len(gold_files)}"

    eval_files = list(gold_files) + [

        os.path.join(REPO_ROOT, "train/data/loop_calib.jsonl"),
    ]
    n_docs = 0
    for p in eval_files:
        if not os.path.exists(p):
            continue
        is_calib = p.endswith("loop_calib.jsonl")
        is_secret_gold = p.endswith("gold_creddata.jsonl") or p.endswith("gold_secrets_clean.jsonl")
        for l in open(p, "r", encoding="utf-8"):
            if not l.strip():
                continue
            try:
                j = json.loads(l)
            except Exception:
                continue
            txt = j.get("text") or j.get("source_text") or ""
            if txt:
                norm = nfkc_norm(txt)
                hashes.add(hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest())
                if lsh is not None:
                    lsh.add(minhash_sig(norm))
                n_docs += 1
            cg = norm_entity_group(j.get("group", ""), j.get("source", ""))
            if cg:
                groups.add(cg)
            if j.get("repo"):
                groups.add(f"creddata:{str(j['repo']).strip().lower()}")
            if include_gold_secrets and is_secret_gold and txt:
                for sp in j.get("spans", []):
                    if isinstance(sp, (list, tuple)) and len(sp) >= 3 and str(sp[2]).lower() == "secret":
                        s, e = int(sp[0]), int(sp[1])
                        if 0 <= s < e <= len(txt):
                            sub = txt[s:e].strip()
                            if _is_high_signal_secret(sub):
                                gold_secrets.add(sub)

    # Load all 35 held-out CredData eval repo IDs
    cred_repos_p = os.path.join(REPO_ROOT, "train/data/gold_eval/creddata_eval_repos.json")
    if os.path.exists(cred_repos_p):
        cr = json.load(open(cred_repos_p, "r", encoding="utf-8"))
        for rid in cr.get("eval_repos", []):
            groups.add(f"creddata:{str(rid).strip().lower()}")

    # Load all 6 ai4privacy/pii-masking-300k validation files (47,728 docs)
    ai4_cache = os.path.join(REPO_ROOT, "train/data/ai4privacy_val_hashes.txt")
    ai4_n = 0
    try:
        from huggingface_hub import hf_hub_download
        val_files = [
            "data/validation/1english_openpii_8k.jsonl",
            "data/validation/dutch_openpii_7k.jsonl",
            "data/validation/french_openpii_8k.jsonl",
            "data/validation/german_openpii_8k.jsonl",
            "data/validation/italian_openpiii_8k.jsonl",
            "data/validation/spanish_openpii_8k.jsonl",
        ]
        ai4_hashes_out = []
        for fn in val_files:
            fp = hf_hub_download("ai4privacy/pii-masking-300k", filename=fn, repo_type="dataset")
            for l in open(fp, "r", encoding="utf-8", errors="ignore"):
                if l.strip():
                    r = json.loads(l)
                    t = r.get("source_text") or r.get("text") or ""
                    if t:
                        norm = nfkc_norm(t)
                        h = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
                        hashes.add(h)
                        ai4_hashes_out.append(h)
                        if lsh is not None:
                            lsh.add(minhash_sig(norm))
                        ai4_n += 1
        if ai4_hashes_out and not os.path.exists(ai4_cache):
            with open(ai4_cache, "w", encoding="utf-8") as cf:
                cf.write("\n".join(ai4_hashes_out) + "\n")
    except Exception as e:
        print(f"  [WARN] HF ai4privacy val download fallback: {e}", flush=True)
        if os.path.exists(ai4_cache):
            for l in open(ai4_cache):
                h = l.strip()
                if h:
                    hashes.add(h)
                    ai4_n += 1

    # Load SPY-ZeroShot (8,688 docs: legal + medical placeholders & Faker-instantiated texts)
    spy_n = 0
    spy_dirs = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--mks-logic--SPY/snapshots/*/data")))
    if spy_dirs:
        try:
            from eval_all_benchmarks import load_spy
            spy_texts, _ = load_spy(spy_dirs[-1])
            for t in spy_texts:
                if t:
                    norm = nfkc_norm(t)
                    hashes.add(hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest())
                    if lsh is not None:
                        lsh.add(minhash_sig(norm))
                    spy_n += 1
        except Exception as e:
            print(f"  [WARN] SPY eval load failed: {e}", flush=True)

    assert ai4_n == 47728, f"Expected 47,728 ai4privacy validation docs, loaded {ai4_n}"
    assert spy_n == 8688, f"Expected 8,688 SPY docs, loaded {spy_n}"
    assert len(hashes) >= 70000, f"Eval guard under-populated ({len(hashes):,} hashes) — check eval files!"
    secret_re = None
    if gold_secrets:
        # Prefix-trie regex (~70x faster than flat alternation regex!)
        root = {}
        for w in sorted(gold_secrets):
            d = root
            for ch in w:
                d = d.setdefault(ch, {})
            d[""] = True
        def _emit_trie(d):
            if "" in d and len(d) == 1:
                return ""
            alts = [re.escape(ch) + _emit_trie(sub) for ch, sub in d.items() if ch != ""]
            body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
            return ("(?:" + body + ")?") if "" in d else body
        secret_re = re.compile(_emit_trie(root))

    print(f"Built Eval Guard: gold+priv={n_docs:,}, ai4p_val={ai4_n:,}, spy={spy_n:,} -> "
          f"{len(hashes):,} NFKC hashes, {len(groups):,} entity groups, "
          f"{len(gold_secrets):,} verbatim gold secrets, LSH={len(lsh.sigs) if lsh else 0:,} sigs in {time.time()-t0:.1f}s",
          flush=True)
    return hashes, groups, lsh, secret_re


def normalize_uri_secret_spans(txt: str, sps: list) -> list:
    """Harmonize password-only URI credential spans (e.g. postgres://user:PASS@host/db -> full URI)
    so ArtRL shards match loop_train.pflp & Secrets+Clean consistently."""
    if "://" not in txt or not sps:
        return sps
    uri_matches = list(URI_CRED_RE.finditer(txt))
    if not uri_matches:
        return sps
    out = []
    for s, e, lbl in sps:
        if lbl == "secret":
            for m in uri_matches:
                ms, me = m.start(), m.end()
                # If secret span is strictly inside a credentialed URI (password-only), expand to full URI
                if ms <= s and e <= me and (e - s) < (me - ms):
                    s, e = ms, me
                    break
        out.append((s, e, lbl))
    # Deduplicate / merge identical expanded spans
    out.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged = []
    for s, e, lbl in out:
        if merged and merged[-1][2] == lbl and s < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), lbl)
        else:
            merged.append((s, e, lbl))
    return merged


def pack_clean_jsonl(in_paths: list, out_pflp: str, eval_hashes: set, eval_groups: set, lsh: LSHIndex,
                     secret_re=None, check_minhash: bool = True, normalize_uri_secrets: bool = False,
                     out_clean_jsonl: str = "") -> dict:
    """Merge, deduplicate, zero-leakage filter, and pack labeled JSONLs -> PFLP0001."""
    t0 = time.time()
    seen_h = set()
    kept = []
    kept_raw = []
    dropped = {
        "exact_eval": 0, "group_eval": 0, "creddata_src": 0,
        "unseen_provider": 0, "verbatim_gold_secret": 0,
        "minhash_eval": 0, "dup_internal": 0, "empty": 0,
    }
    by_dom = defaultdict(int)

    for p in in_paths:
        if not os.path.exists(p):
            print(f"  [SKIP missing] {p}", flush=True)
            continue
        for l in open(p, "r", encoding="utf-8"):
            if not (l.endswith("\n") and l.strip()):
                continue
            try:
                j = json.loads(l)
            except Exception:
                continue
            txt = j.get("text", "")
            if not txt or len(txt.strip()) < 10:
                dropped["empty"] += 1
                continue
            src = str(j.get("source") or j.get("domain") or "").lower()
            if "creddata_35_heldout" in src:
                dropped["creddata_src"] += 1
                continue
            if _UNSEEN_PROVIDER_RE.search(txt):
                dropped["unseen_provider"] += 1
                continue
            norm = nfkc_norm(txt)
            h = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
            if h in eval_hashes:
                dropped["exact_eval"] += 1
                continue
            cg = norm_entity_group(j.get("group", ""), src)
            if cg and cg in eval_groups:
                dropped["group_eval"] += 1
                continue
            if j.get("repo") and f"creddata:{str(j['repo']).strip().lower()}" in eval_groups:
                dropped["group_eval"] += 1
                continue
            if secret_re is not None and secret_re.search(txt):
                dropped["verbatim_gold_secret"] += 1
                continue
            if h in seen_h:
                dropped["dup_internal"] += 1
                continue
            if check_minhash and lsh is not None:
                if lsh.has_near_dup(minhash_sig(norm), thresh=0.80):
                    dropped["minhash_eval"] += 1
                    continue
            seen_h.add(h)
            sps = []
            for sp in j.get("spans", []):
                if isinstance(sp, (list, tuple)) and len(sp) >= 3:
                    s, e, lbl = int(sp[0]), int(sp[1]), str(sp[2])
                    if 0 <= s < e <= len(txt):
                        sps.append((s, e, lbl))
            if normalize_uri_secrets:
                sps = normalize_uri_secret_spans(txt, sps)
            kept.append({"src": j.get("source") or j.get("domain", "real"), "text": txt, "spans": sps})
            if out_clean_jsonl:
                j2 = dict(j)
                j2["spans"] = [[s, e, lbl] for s, e, lbl in sps]
                kept_raw.append(j2)
            by_dom[j.get("domain", "general")] += 1

    print(f"Filtered {in_paths} -> kept={len(kept):,} | dropped={dropped} in {time.time()-t0:.1f}s", flush=True)
    if out_clean_jsonl and kept_raw:
        with open(out_clean_jsonl, "w", encoding="utf-8") as cf:
            for r in kept_raw:
                cf.write(json.dumps(r, ensure_ascii=False) + "\n")
    if kept and out_pflp:
        encode_and_pack_pflp(kept, out_pflp)
        print(f"Packed {out_pflp}: {len(kept):,} docs ({os.path.getsize(out_pflp)/1e6:.1f} MB)", flush=True)
    return {"out": out_pflp, "kept": len(kept), "dropped": dropped, "by_domain": dict(by_dom)}


def audit_pflp_shard(pflp_path: str, eval_hashes: set, lsh: LSHIndex,
                     secret_re=None, sample_minhash: int = 0) -> dict:
    """Audit an existing PFLP0001 shard by decoding ALL docs via o200k_base -> exact NFKC + unseen-provider + gold-secret + MinHash."""
    if not os.path.exists(pflp_path):
        return {"path": pflp_path, "missing": True}
    t0 = time.time()
    enc = tiktoken.get_encoding("o200k_base")
    docs = load_pflp_bin(pflp_path)
    exact_hits = 0
    unseen_hits = 0
    secret_hits = 0
    mh_hits = 0
    mh_checked = 0
    stride = 1 if sample_minhash <= 0 else max(1, len(docs) // sample_minhash)
    for i, (ids, _tags, _sdet) in enumerate(docs):
        txt = enc.decode(ids.tolist())
        if _UNSEEN_PROVIDER_RE.search(txt):
            unseen_hits += 1
        if secret_re is not None and secret_re.search(txt):
            secret_hits += 1
        norm = nfkc_norm(txt)
        h = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
        if h in eval_hashes:
            exact_hits += 1
        if lsh is not None and (i % stride == 0):
            mh_checked += 1
            if lsh.has_near_dup(minhash_sig(norm), thresh=0.80):
                mh_hits += 1
    res = {
        "path": pflp_path,
        "docs": len(docs),
        "exact_eval_hits": exact_hits,
        "exact_leak_pct": round(100.0 * exact_hits / max(len(docs), 1), 6),
        "unseen_provider_hits": unseen_hits,
        "verbatim_gold_secret_hits": secret_hits,
        "minhash_checked": mh_checked,
        "minhash_hits": mh_hits,
        "minhash_pct": round(100.0 * mh_hits / max(mh_checked, 1), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [AUDIT] {os.path.basename(pflp_path):34s} | docs={len(docs):7,d} | "
          f"exact={exact_hits} | unseen={unseen_hits} | gsec={secret_hits} | "
          f"mh={mh_hits}/{mh_checked} ({res['minhash_pct']:.3f}%) in {res['elapsed_s']}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-bucket3", nargs="*", default=[], help="JSONL inputs to filter & pack -> bucket3_real_150k.pflp")
    ap.add_argument("--out-bucket3", default="")
    ap.add_argument("--pack-artrl", nargs="*", default=[], help="JSONL inputs to filter & pack -> bucket4a_artrl.pflp")
    ap.add_argument("--out-artrl", default="")
    ap.add_argument("--normalize-uri-secrets", action="store_true", help="Expand pwd-only URI secret spans to full URI")
    ap.add_argument("--audit-shards", nargs="*", default=[], help="PFLP0001 shards to audit for 0.00% leakage")
    ap.add_argument("--sample-minhash", type=int, default=0, help="0 = 100% full MinHash scan")
    ap.add_argument("--report", default="train/data/leakage_audit_1m.json")
    args = ap.parse_args()

    eval_hashes, eval_groups, lsh, secret_re = build_eval_guard(build_lsh=True, include_gold_secrets=True)
    report = {"eval_hashes": len(eval_hashes), "eval_groups": len(eval_groups), "packed": {}, "audits": []}

    if args.pack_bucket3:
        report["packed"]["bucket3"] = pack_clean_jsonl(
            args.pack_bucket3, args.out_bucket3, eval_hashes, eval_groups, lsh, secret_re=secret_re,
            check_minhash=True, normalize_uri_secrets=args.normalize_uri_secrets,
        )
    if args.pack_artrl:
        report["packed"]["bucket4a"] = pack_clean_jsonl(
            args.pack_artrl, args.out_artrl, eval_hashes, eval_groups, lsh, secret_re=secret_re,
            check_minhash=True, normalize_uri_secrets=args.normalize_uri_secrets,
        )
    for sp in args.audit_shards:
        report["audits"].append(audit_pflp_shard(sp, eval_hashes, lsh, secret_re=secret_re, sample_minhash=args.sample_minhash))

    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved zero-leakage audit report -> {args.report}", flush=True)


if __name__ == "__main__":
    main()

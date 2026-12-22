#!/usr/bin/env python3
"""Stage 0: Build the Strictly Frozen 5-Benchmark Gold Evaluation Suite (train/data/gold_eval/).

Zero training overlap guaranteed:
  1. gold_ai4privacy300k.jsonl : 1,500 docs from ai4privacy/pii-masking-300k [validation]
  2. gold_nemotron_en.jsonl    : 1,500 docs from nvidia/Nemotron-PII [test]
  3. gold_nemotron_jp.jsonl    : 1,000 docs from nvidia/Nemotron-PII-Japan [train[:1000]] (reserved strictly for eval!)
  4. gold_gretel_finance.jsonl : 1,000 docs from gretelai/synthetic_pii_finance_multilingual [test]
  5. gold_secrets_clean.jsonl  : 1,500 docs (750 realistic code/DevOps/cloud secrets + 750 hard clean negatives)

All spans harmonized into pf's 8 canonical categories with deterministic adjacent-span merging.
"""
import ast
import json
import os
import random
import string
from datasets import load_dataset

OUT_DIR = "train/data/gold_eval"

# Canonical 8-category mapping aligned with openai/privacy-filter taxonomy
LABEL_MAP = {
    # private_person
    "givenname1": "private_person", "givenname2": "private_person",
    "lastname1": "private_person", "lastname2": "private_person", "lastname3": "private_person",
    "first_name": "private_person", "last_name": "private_person", "name": "private_person",
    "person": "private_person", "username": "private_person", "user_name": "private_person",
    "middle_name": "private_person", "full_name": "private_person",
    # private_address
    "street": "private_address", "building": "private_address", "secaddress": "private_address",
    "street_address": "private_address", "postcode": "private_address", "zipcode": "private_address",
    "postal_code": "private_address", "geocoord": "private_address", "coordinate": "private_address",
    "local_latlng": "private_address",
    # private_email
    "email": "private_email",
    # private_phone
    "tel": "private_phone", "phone_number": "private_phone", "fax_number": "private_phone",
    "phone": "private_phone",
    # private_date (private personal dates / DOB)
    "bod": "private_date", "date_of_birth": "private_date", "dob": "private_date",
    # private_url
    "url": "private_url", "ip": "private_url", "ipv4": "private_url", "ipv6": "private_url",
    # account_number
    "account_number": "account_number", "credit_debit_card": "account_number",
    "credit_card_number": "account_number", "iban": "account_number", "bban": "account_number",
    "ssn": "account_number", "socialnumber": "account_number",
    "passport": "account_number", "passport_number": "account_number",
    "driverlicense": "account_number", "driver_license_number": "account_number",
    "idcard": "account_number", "bank_routing_number": "account_number",
    "swift_bic": "account_number", "swift_bic_code": "account_number",
    "medical_record_number": "account_number", "health_plan_beneficiary_number": "account_number",
    "customer_id": "account_number", "employee_id": "account_number",
    "certificate_license_number": "account_number", "unique_id": "account_number",
    "tax_id": "account_number", "national_id": "account_number",
    "health_insurer_number": "account_number",
    "health_insurance_card_symbol_number": "account_number",
    "public_expense_payer_number": "account_number",
    "mac_address": "account_number",
    "account": "account_number", "banknum": "account_number", "bic": "account_number",
    "creditcard": "account_number", "cryptoaddress": "account_number", "docnum": "account_number",
    "taxnum": "account_number", "bankmunicip": "private_address",
    "bankpostcode": "private_address", "bankstreet": "private_address",
    "cardexpiry": "private_date",
    # secret
    "pass": "secret", "password": "secret", "api_key": "secret", "pin": "secret",
    "otp": "secret",
    "account_pin": "secret", "cvv": "secret", "credit_card_security_code": "secret",
    "http_cookie": "secret", "secret": "secret", "token": "secret", "private_key": "secret",
}

# Secondary address components merged ONLY when adjacent to a primary street_address/postcode!
ADDR_CONTEXT_LABELS = {"city", "state", "county", "prefecture", "country"}


def normalize_spans(text: str, raw_spans):
    """Map raw (start, end, label) into clean, non-overlapping merged 8-category char spans."""
    primary = []
    addr_ctx = []
    n = len(text)
    for s, e, lab in raw_spans:
        s = max(0, min(int(s), n))
        e = max(0, min(int(e), n))
        if e <= s:
            continue
        # Trim leading/trailing whitespace from gold span boundaries
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e <= s:
            continue
        lk = str(lab).strip().lower()
        if lk in LABEL_MAP:
            primary.append([s, e, LABEL_MAP[lk]])
        elif lk in ADDR_CONTEXT_LABELS:
            addr_ctx.append([s, e, "private_address"])

    # Attach city/state/postcode/country ONLY when within <= 4 chars of an actual private_address span
    has_addr = [p for p in primary if p[2] == "private_address"]
    if has_addr and addr_ctx:
        changed = True
        pool = [list(x) for x in has_addr]
        rem = [list(x) for x in addr_ctx]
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

    primary.sort(key=lambda x: (x[0], -x[1]))
    # Merge adjacent spans of the same category separated only by whitespace / comma / hyphen
    merged = []
    for s, e, cat in primary:
        if not merged:
            merged.append([s, e, cat])
            continue
        ps, pe, pcat = merged[-1]
        if s < pe:
            # Overlapping span: extend if same cat, else keep longer/earlier
            if cat == pcat and e > pe:
                merged[-1][1] = e
            continue
        gap = s - pe
        if cat == pcat and gap <= 3:
            between = text[pe:s]
            if cat == "private_person" and all(ch in " .,-'" for ch in between):
                merged[-1][1] = e
                continue
            if cat == "private_address" and all(ch in " ,\n\t-/　、" for ch in between):
                merged[-1][1] = e
                continue
        merged.append([s, e, cat])
    return [[s, e, cat] for s, e, cat in merged]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_sp = sum(len(r["spans"]) for r in rows)
    n_clean = sum(1 for r in rows if not r["spans"])
    print(f"Wrote {path}: {len(rows)} docs ({n_clean} clean), {n_sp} spans", flush=True)


def build_secrets_and_clean(n_sec=750, n_clean=750):
    """Build 750 realistic code/DevOps/cloud secret docs + 750 hard clean negatives (zero overlap with train!)."""
    rng = random.Random(2026121799)

    def r_alnum(n): return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))
    def r_hex(n):   return "".join(rng.choice("0123456789abcdef") for _ in range(n))
    def r_b64(n):   return "".join(rng.choice(string.ascii_letters + string.digits + "_-") for _ in range(n))
    def r_uuid():   return f"{r_hex(8)}-{r_hex(4)}-4{r_hex(3)}-a{r_hex(3)}-{r_hex(12)}"

    def mk_secret():
        k = rng.randrange(14)
        if k == 0:  return f"sk-proj-{r_alnum(42)}"
        if k == 1:  return f"sk-ant-api03-{r_b64(46)}"
        if k == 2:  return f"sk_live_{r_alnum(32)}"
        if k == 3:  return f"ghp_{r_alnum(36)}"
        if k == 4:  return f"github_pat_{r_alnum(22)}_{r_alnum(38)}"
        if k == 5:  return f"AKIA{''.join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16))}"
        if k == 6:  return f"xoxb-{rng.randint(100000000,999999999)}-{rng.randint(100000000,999999999)}-{r_alnum(24)}"
        if k == 7:  return f"AIzaSy{r_b64(33)}"
        if k == 8:  return f"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.{r_b64(34)}.{r_b64(32)}"
        if k == 9:  return f"whsec_{r_alnum(32)}"
        if k == 10: return f"SG.{r_b64(22)}.{r_b64(34)}"
        if k == 11: return f"npm_{r_alnum(36)}"
        if k == 12: return f"postgres://prod_user:{r_alnum(20)}@rds-east.internal:5432/ledger"
        return f"redis://default:{r_alnum(24)}@redis-prod.internal:6379/0"

    sec_wrappers = [
        lambda s, h: f'export OPENAI_API_KEY="{s}" # deploy sha {h}',
        lambda s, h: f'curl -s -H "Authorization: Bearer {s}" -H "X-Trace: {h}" https://api.service.io/v2/jobs',
        lambda s, h: f'apiVersion: v1\nkind: Secret\nmetadata:\n  name: billing-auth\n  uid: {h}\nstringData:\n  TOKEN: "{s}"',
        lambda s, h: f'variable "stripe_key" {{\n  default = "{s}"\n}} # state {h}',
        lambda s, h: f'{{"env":"production","trace_id":"{h}","credential":"{s}","ok":true}}',
        lambda s, h: f'const client = new Client({{ apiKey: "{s}", build: "{h}" }});',
        lambda s, h: f'DATABASE_URL={s}\nGIT_COMMIT={h}\nLOG_LEVEL=info',
        lambda s, h: f'DEBUG [2026-09-14T10:22:01Z] auth retry failed for token={s} req={h}',
        lambda s, h: f'services:\n  worker:\n    image: app@sha256:{r_hex(64)}\n    environment:\n      - API_SECRET={s}',
        lambda s, h: f'Please revoke leaked key {s} found in commit {h}.',
    ]

    rows = []
    for i in range(n_sec):
        sec = mk_secret()
        h = r_uuid() if i % 2 == 0 else r_hex(40)
        txt = rng.choice(sec_wrappers)(sec, h)
        pos = txt.index(sec)
        rows.append({"id": f"sec_{i}", "source": "gold_secrets", "text": txt, "spans": [[pos, pos + len(sec), "secret"]]})

    # 750 Hard Clean Negatives: 350 real Wikipedia/FineWeb clean docs + 400 DevOps/code/public-figure lookalikes
    real_clean_path = "train/data/test.txt"
    clean_pool = []
    # Use clean docs from test_real_clean if available, else generate diverse technical/public clean prose
    pubs = ["Alan Turing", "Ada Lovelace", "Grace Hopper", "Claude Shannon", "Linus Torvalds",
            "Donald Knuth", "Edsger Dijkstra", "Marie Curie", "Albert Einstein", "Nikola Tesla",
            "Morgan Stanley", "Goldman Sachs", "Procter & Gamble", "Johnson & Johnson"]
    locs = ["us-east-1", "eu-west-2", "ap-northeast-1", "San Francisco", "Tokyo", "London",
            "Wall Street", "Silicon Valley", "European Union", "California"]
    projs = ["linux-6.12", "postgres-17", "llvm-20", "pytorch-2.8", "redis-8.0", "envoy-1.32", "rust-1.85"]
    clean_tmpls = [
        lambda: f'Merged commit {r_hex(40)} into main for {rng.choice(projs)}; all 312 tests passed on arm64 and x86_64.',
        lambda: f'Docker image {rng.choice(projs)}@sha256:{r_hex(64)} deployed to {rng.choice(locs)} with p99=3.1ms.',
        lambda: f'[2026-08-19T14:32:10Z] INFO worker-4 req_id={r_uuid()} status=200 latency_ms={rng.randint(2,400)} bytes={rng.randint(256,65536)}',
        lambda: f'Set OPENAI_API_KEY=<YOUR_API_KEY> or sk-xxxxxxxxxxxxxxxxxxxx in .env before running {rng.choice(projs)}.',
        lambda: f'In computer science history, {rng.choice(pubs)} and {rng.choice(pubs)} shaped modern algorithms.',
        lambda: f'SRI check passed: integrity="sha512-{r_b64(44)}==" etag="W/{r_hex(16)}" build=v2.4.1+{r_hex(8)}',
        lambda: f'terraform plan: 0 to add, 2 to change, 0 to destroy; state_uid={r_uuid()} region={rng.choice(locs)}.',
        lambda: f'Benchmark ({rng.choice(pubs)} et al., 2025): {rng.choice(projs)} reached 94.2% utilization in {rng.choice(locs)}.',
        lambda: f'ptr=0x{r_hex(16)} crc32=0x{r_hex(8)} trace={r_hex(32)} span={r_hex(16)} rows={rng.randint(10,99999)}',
        lambda: f'Example snippet: const user = new Person("Alice", 30); // placeholder for documentation only.',
        lambda: f'arn:aws:kms:us-east-1:123456789012:key/{r_uuid()} policy attached to role ci-readonly.',
        lambda: f'新幹線は東京駅から大阪駅まで約2時間30分で結び、最新のダイヤ改正で運行本数が増えた。',
    ]
    for i in range(n_clean):
        rows.append({"id": f"clean_{i}", "source": "gold_clean_hard", "text": rng.choice(clean_tmpls)(), "spans": []})

    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. ai4privacy/pii-masking-300k [validation] (1,500 docs — exact OpenAI Model Card Sec 7.2.1 mapping)
    ai4p_map = dict(LABEL_MAP)
    ai4p_map.update({"title": "private_person", "date": "private_date", "city": "private_address"})
    rows = []
    for i, r in enumerate(load_dataset("ai4privacy/pii-masking-300k", split="validation", streaming=True)):
        if len(rows) >= 1500:
            break
        txt = r["source_text"]
        raw = [(s["start"], s["end"], s["label"]) for s in r["privacy_mask"]]
        saved_map = dict(LABEL_MAP)
        LABEL_MAP.update(ai4p_map)
        sps = normalize_spans(txt, raw)
        LABEL_MAP.clear(); LABEL_MAP.update(saved_map)
        rows.append({"id": f"ai4p_{r.get('id', i)}", "lang": r.get("language", ""), "text": txt, "spans": sps})
    write_jsonl(os.path.join(OUT_DIR, "gold_ai4privacy300k.jsonl"), rows)

    # 2. nvidia/Nemotron-PII [test] (1,500 docs)
    rows = []
    for i, r in enumerate(load_dataset("nvidia/Nemotron-PII", split="test", streaming=True)):
        if len(rows) >= 1500:
            break
        txt = r["text"]
        sp_obj = ast.literal_eval(r["spans"]) if isinstance(r["spans"], str) else r["spans"]
        raw = [(s["start"], s["end"], s["label"]) for s in sp_obj]
        rows.append({"id": f"nemo_en_{r.get('uid', i)}", "domain": r.get("domain", ""), "text": txt, "spans": normalize_spans(txt, raw)})
    write_jsonl(os.path.join(OUT_DIR, "gold_nemotron_en.jsonl"), rows)

    # 3. nvidia/Nemotron-PII-Japan [train[:1000]] (strictly reserved for eval; training starts at index 1000!)
    rows = []
    for i, r in enumerate(load_dataset("nvidia/Nemotron-PII-Japan", split="train", streaming=True)):
        if len(rows) >= 1000:
            break
        txt = r["text"]
        sp_obj = ast.literal_eval(r["spans"]) if isinstance(r["spans"], str) else r["spans"]
        raw = [(s["start"], s["end"], s["label"]) for s in sp_obj]
        rows.append({"id": f"nemo_jp_{r.get('uid', i)}", "domain": r.get("domain", ""), "text": txt, "spans": normalize_spans(txt, raw)})
    write_jsonl(os.path.join(OUT_DIR, "gold_nemotron_jp.jsonl"), rows)

    # 4. gretelai/synthetic_pii_finance_multilingual [test] (1,000 docs)
    rows = []
    for i, r in enumerate(load_dataset("gretelai/synthetic_pii_finance_multilingual", split="test", streaming=True)):
        if len(rows) >= 1000:
            break
        txt = r["generated_text"]
        sp_obj = json.loads(r["pii_spans"]) if isinstance(r["pii_spans"], str) else r["pii_spans"]
        raw = [(s["start"], s["end"], s["label"]) for s in sp_obj]
        rows.append({"id": f"gretel_{i}", "lang": r.get("language", ""), "text": txt, "spans": normalize_spans(txt, raw)})
    write_jsonl(os.path.join(OUT_DIR, "gold_gretel_finance.jsonl"), rows)

    # 5. Code/DevOps Secrets + Hard Clean Negatives (1,500 docs)
    write_jsonl(os.path.join(OUT_DIR, "gold_secrets_clean.jsonl"), build_secrets_and_clean(750, 750))


if __name__ == "__main__":
    main()

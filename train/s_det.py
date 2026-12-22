#!/usr/bin/env python3
"""Bit-exact 8-channel Deterministic Structural Verifier Features (s_det[T, 8]).

Designed for O(N) single-pass implementation in both Python (training) and pure C (inference, ~20 us/doc):
  ch 0: is_luhn_card         - 13..19 digit sequence passing Luhn mod-10 (prefix 3/4/5/6)
  ch 1: is_iban_mod97        - ISO-13616 IBAN passing mod-97 == 1
  ch 2: is_jwt_valid         - 3-part base64url JWT whose header decodes to JSON with "alg"/"typ"
  ch 3: is_secret_prefix     - known API/cloud/PEM/DB-URI credential pattern (not placeholder)
  ch 4: high_entropy_run     - continuous [0,1] entropy score for >=10-char mixed-class non-hex/UUID run
  ch 5: is_clean_hash_uuid   - RFC-4122 UUID, 40/64-hex SHA, sha256/512 digest, 0x hex, ISO-8601 UTC ts
  ch 6: is_email_or_phone    - structural RFC-5322 email or structured 10..15-digit phone
  ch 7: is_placeholder       - xxxx / <YOUR_...> / changeme / example / dummy placeholder token
"""
import base64
import bisect
import math
import re
import numpy as np

N_SDET = 8

_RE_CARD = re.compile(r"(?<![0-9A-Za-z])([3-6](?:[0-9][ -]?){12,18}[0-9])(?![0-9A-Za-z])")
_RE_IBAN = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2}[0-9]{2}(?:[ ]?[A-Z0-9]){11,30})(?![A-Za-z0-9])")
_RE_JWT  = re.compile(r"(?<![A-Za-z0-9_-])(eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})(?![A-Za-z0-9_-])")
_RE_SEC_PREF = re.compile(
    r"(?:"
    r"sk-(?:proj|live|test|ant|svcacct)-[A-Za-z0-9_-]{12,}"
    r"|(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|whsec_[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{16,}"
    r"|AIza[0-9A-Za-z_-]{30,}"
    r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"
    r"|npm_[A-Za-z0-9]{20,}"
    r"|pypi-AgE[A-Za-z0-9_-]{16,}"
    r"|glpat-[A-Za-z0-9_-]{20,}"
    r"|SK[0-9a-f]{32}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]{0,2400}?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    r"|(?:postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?|amqp|https?)://[^/\s:@]+:[^/\s@]{4,}@[^\s\"'<>]+"
    r")"
)
_RE_UUID = re.compile(r"(?<![0-9A-Fa-f])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9A-Fa-f])")
_RE_HEX_SHA = re.compile(r"(?<![0-9A-Za-z])(?:(?:sha(?:256|384|512)[:\-])?[0-9a-f]{40}(?:[0-9a-f]{24})?|sha(?:256|384|512)-[A-Za-z0-9+/=]{32,}|0x[0-9a-fA-F]{8,})(?![0-9A-Za-z])")
_RE_ISO_TS = re.compile(r"(?<![0-9])\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})(?![0-9])")
_RE_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,12}(?![A-Za-z0-9.-])")
_RE_PHONE = re.compile(
    r"(?<![0-9A-Za-z])(?:"
    r"\+[1-9][0-9]{0,2}[ .-]?(?:\([0-9]{1,4}\)|[0-9]{1,4})[ .-]?[0-9]{2,4}[ .-]?[0-9]{3,5}"
    r"|\([0-9]{3}\)[ .-]?[0-9]{3}[ .-][0-9]{4}"
    r"|[0-9]{3}[ .-][0-9]{3}[ .-][0-9]{4}"
    r"|0[789]0-[0-9]{4}-[0-9]{4}"
    r")(?![0-9A-Za-z])"
)
_RE_PLACEHOLDER = re.compile(
    r"(?i)(?:"
    r"x{4,}"
    r"|<[A-Z0-9_-]{3,32}>"
    r"|\$\{[A-Z0-9_]{3,32}\}"
    r"|your[-_ ]?(?:api[-_ ]?key|secret|token|password|email|name)"
    r"|changeme|example[-_ ]?key|dummy[-_ ]?(?:key|token|secret)|redacted"
    r")"
)
_RE_RUN = re.compile(r"[A-Za-z0-9_/+=-]{10,128}")
_RE_PURE_HEX = re.compile(r"^[0-9a-fA-F]+$")
_RE_DIGIT = re.compile(r"[0-9]")
_RE_SEC_HINT = re.compile(r"sk-|sk_|rk_|pk_|whsec_|gh[pousr]_|github_pat_|AKIA|ASIA|xox[baprs]-|AIza|SG\.|npm_|pypi-AgE|glpat-|SK[0-9a-f]{4}|BEGIN |://")


def _luhn_ok(s: str) -> bool:
    digits = [ord(c) - 48 for c in s if "0" <= c <= "9"]
    if not (13 <= len(digits) <= 19):
        return False
    # Reject trivial repeated digits like 4444... or 0000...
    if len(set(digits)) <= 2:
        return False
    tot = 0
    alt = False
    for d in reversed(digits):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        tot += d
        alt = not alt
    return (tot % 10) == 0


def _iban_mod97_ok(s: str) -> bool:
    clean = s.replace(" ", "")
    if not (15 <= len(clean) <= 34):
        return False
    rearr = clean[4:] + clean[:4]
    rem = 0
    for ch in rearr:
        if "0" <= ch <= "9":
            rem = (rem * 10 + (ord(ch) - 48)) % 97
        elif "A" <= ch <= "Z":
            v = ord(ch) - 55  # A=10 .. Z=35
            rem = (rem * 100 + v) % 97
        else:
            return False
    return rem == 1


def _jwt_valid(s: str) -> bool:
    hdr = s.split(".", 1)[0]
    pad = "=" * ((4 - (len(hdr) % 4)) % 4)
    try:
        dec = base64.urlsafe_b64decode(hdr + pad).decode("utf-8", errors="strict")
        return dec.startswith("{") and ('"alg"' in dec or '"typ"' in dec)
    except Exception:
        return False


def _shannon_entropy(s: str) -> float:
    n = len(s)
    if n <= 1:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_structural_spans(text: str):
    """Return list of (start_char, end_char, channel_idx, value) structural verifier spans."""
    out = []
    clean_ranges = []

    # ch 7: placeholders (compute first so we don't mark placeholders as secrets)
    ph_ranges = []
    for m in _RE_PLACEHOLDER.finditer(text):
        ph_ranges.append((m.start(), m.end()))
        out.append((m.start(), m.end(), 7, 1.0))

    def _overlaps(a, b, ranges):
        for s, e in ranges:
            if a < e and b > s:
                return True
        return False

    # ch 5: clean technical hashes, UUIDs, ISO-8601 UTC log timestamps
    if "-" in text:
        for m in _RE_UUID.finditer(text):
            clean_ranges.append((m.start(), m.end()))
            out.append((m.start(), m.end(), 5, 1.0))
        if "T" in text:
            for m in _RE_ISO_TS.finditer(text):
                clean_ranges.append((m.start(), m.end()))
                out.append((m.start(), m.end(), 5, 1.0))
    has_digit = _RE_DIGIT.search(text) is not None
    if has_digit or "0x" in text or "sha" in text:
        for m in _RE_HEX_SHA.finditer(text):
            clean_ranges.append((m.start(), m.end()))
            out.append((m.start(), m.end(), 5, 1.0))

    # ch 0: Luhn credit cards
    if has_digit:
        for m in _RE_CARD.finditer(text):
            s, e = m.start(1), m.end(1)
            if (not ph_ranges or not _overlaps(s, e, ph_ranges)) and _luhn_ok(m.group(1)):
                out.append((s, e, 0, 1.0))

        # ch 1: IBAN mod-97
        for m in _RE_IBAN.finditer(text):
            s, e = m.start(1), m.end(1)
            if _iban_mod97_ok(m.group(1)):
                out.append((s, e, 1, 1.0))

    # ch 2: valid 3-part JWT
    if "eyJ" in text:
        for m in _RE_JWT.finditer(text):
            s, e = m.start(1), m.end(1)
            if _jwt_valid(m.group(1)):
                out.append((s, e, 2, 1.0))

    # ch 3: known secret prefixes / PEM / DB-URI
    if _RE_SEC_HINT.search(text):
        for m in _RE_SEC_PREF.finditer(text):
            s, e = m.start(), m.end()
            if not ph_ranges or not _overlaps(s, e, ph_ranges):
                out.append((s, e, 3, 1.0))

    # ch 4: high-entropy mixed-class runs (requires >=1 digit -> skip cleanly when no digits!)
    if has_digit:
        for m in _RE_RUN.finditer(text):
            tok = m.group(0)
            if tok.isalpha():
                continue
            s, e = m.start(), m.end()
            if (clean_ranges and _overlaps(s, e, clean_ranges)) or (ph_ranges and _overlaps(s, e, ph_ranges)):
                continue
            if len(tok) in (32, 40, 64) and _RE_PURE_HEX.match(tok):
                continue
            has_u = any("A" <= c <= "Z" for c in tok)
            has_l = any("a" <= c <= "z" for c in tok)
            has_d = any("0" <= c <= "9" for c in tok)
            if (has_u and has_l and has_d) or (has_d and (has_u or has_l) and any(c in "_/+=-" for c in tok)):
                h = _shannon_entropy(tok)
                if h >= 3.2:
                    val = min(1.0, max(0.0, (h - 2.8) / 2.2))
                    out.append((s, e, 4, val))

    # ch 6: structural email or phone
    if "@" in text:
        for m in _RE_EMAIL.finditer(text):
            s, e = m.start(), m.end()
            if not ph_ranges or not _overlaps(s, e, ph_ranges):
                out.append((s, e, 6, 1.0))
    if has_digit:
        for m in _RE_PHONE.finditer(text):
            s, e = m.start(), m.end()
            if (not clean_ranges or not _overlaps(s, e, clean_ranges)) and (not ph_ranges or not _overlaps(s, e, ph_ranges)):
                n_dig = sum(1 for c in m.group(0) if "0" <= c <= "9")
                if 10 <= n_dig <= 15:
                    out.append((s, e, 6, 1.0))

    return out


def compute_sdet_for_tokens(text: str, tok_byte_spans: list) -> np.ndarray:
    """Project character-level structural spans onto token UTF-8 byte spans -> [T, 8] float32."""
    T = len(tok_byte_spans)
    feat = np.zeros((T, N_SDET), dtype=np.float32)
    if T == 0 or not text:
        return feat
    spans = extract_structural_spans(text)
    if not spans:
        return feat
    if text.isascii():
        byte_spans = spans
    else:
        pts = sorted({s for s, e, _, _ in spans} | {e for s, e, _, _ in spans})
        c2b = {}
        prev_c = 0
        pos = 0
        for p in pts:
            pos += len(text[prev_c:p].encode("utf-8"))
            c2b[p] = pos
            prev_c = p
        byte_spans = [(c2b[s], c2b[e], ch, val) for s, e, ch, val in spans]

    tok_ends = [te for _, te in tok_byte_spans]
    for bs, be, ch, val in byte_spans:
        t = bisect.bisect_right(tok_ends, bs)
        while t < T and tok_byte_spans[t][0] < be:
            if val > feat[t, ch]:
                feat[t, ch] = val
            t += 1
    return feat


if __name__ == "__main__":
    # Self-test all 8 structural verifier channels
    sample = (
        "Card 4532-0151-1283-0366, IBAN DE89 3704 0044 0532 0130 00, "
        "JWT eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U, "
        "Key sk-proj-9aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2u, "
        "commit 4c40273602c5fbba79b6ab1158997c4a419c370b, "
        "uuid 66fb5165-bc0c-49de-a1d4-9f2e5b699ff7, "
        "ts 2026-04-12T08:11:22Z, email maya@example.com, phone +1 (415) 555-0124, "
        "placeholder sk-xxxxxxxxxxxxxxxxxxxx <YOUR_API_KEY>"
    )
    sp = extract_structural_spans(sample)
    chs = sorted(set(c for _, _, c, _ in sp))
    print("Fired channels:", chs)
    for s, e, c, v in sp:
        print(f"  ch={c} val={v:.2f} span={sample[s:e]!r}")
    assert chs == [0, 1, 2, 3, 4, 5, 6, 7], f"Expected all 8 channels, got {chs}"
    print("[PASS] All 8 s_det structural verifier channels verified!")

/* pf_sdet.h — Zero-dependency O(N) 8-channel deterministic structural verifier (s_det[T, 8]).
 *
 * Matches train/s_det.py bit-for-bit in pure portable C (~10-20 us/doc):
 *   ch 0: is_luhn_card       - 13..19 digit sequence passing Luhn mod-10 (prefix 3/4/5/6)
 *   ch 1: is_iban_mod97      - ISO-13616 IBAN passing mod-97 == 1
 *   ch 2: is_jwt_valid       - 3-part base64url JWT with valid JSON header ("alg"/"typ")
 *   ch 3: is_secret_prefix   - known API/cloud/PEM/DB-URI credential pattern (not placeholder)
 *   ch 4: high_entropy_run   - continuous [0,1] Shannon entropy for >=10-char mixed-class run
 *   ch 5: is_clean_hash_uuid - RFC-4122 UUID, 40/64-hex SHA, sha256/512 digest, 0x hex, ISO-8601 UTC ts
 *   ch 6: is_email_or_phone  - structural RFC-5322 email or structured 10..15-digit phone
 *   ch 7: is_placeholder     - xxxx / <YOUR_...> / ${...} / changeme / dummy / redacted
 */
#ifndef PF_SDET_H
#define PF_SDET_H

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define PF_SDET_CH 8

typedef struct {
    size_t start;
    size_t end;
} PfRange;

static inline int pf_is_alnum(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static inline int pf_is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static inline int pf_is_upper(unsigned char c) { return c >= 'A' && c <= 'Z'; }
static inline int pf_is_lower(unsigned char c) { return c >= 'a' && c <= 'z'; }
static inline int pf_is_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
static inline int pf_is_lhex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}
static inline int pf_is_b64u(unsigned char c) {
    return pf_is_alnum(c) || c == '_' || c == '-';
}
static inline int pf_is_run_ch(unsigned char c) {
    return pf_is_alnum(c) || c == '_' || c == '/' || c == '+' || c == '=' || c == '-';
}
static inline unsigned char pf_tolower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c;
}

static inline int pf_ci_match(const char *s, size_t n, size_t pos, const char *lit) {
    size_t m = strlen(lit);
    if (pos + m > n) return 0;
    for (size_t i = 0; i < m; i++) {
        if (pf_tolower((unsigned char)s[pos + i]) != pf_tolower((unsigned char)lit[i])) return 0;
    }
    return 1;
}

static inline int pf_ranges_overlap(const PfRange *rs, size_t nr, size_t a, size_t b) {
    for (size_t i = 0; i < nr; i++) {
        if (a < rs[i].end && b > rs[i].start) return 1;
    }
    return 0;
}

static inline void pf_sdet_paint(float *out, const uint32_t *tok_s, const uint32_t *tok_e,
                                 size_t T, size_t bs, size_t be, int ch, float val) {
    if (T == 0 || bs >= be) return;
    /* Binary search first token with tok_e[lo] > bs */
    size_t lo = 0, hi = T;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if ((size_t)tok_e[mid] <= bs) lo = mid + 1;
        else hi = mid;
    }
    for (size_t t = lo; t < T && (size_t)tok_s[t] < be; t++) {
        if ((size_t)tok_e[t] > bs && val > out[t * PF_SDET_CH + ch]) {
            out[t * PF_SDET_CH + ch] = val;
        }
    }
}

static int pf_luhn_ok(const char *s, size_t len) {
    int digs[24], nd = 0;
    uint16_t seen = 0;
    for (size_t i = 0; i < len; i++) {
        if (pf_is_digit((unsigned char)s[i])) {
            if (nd >= 20) return 0;
            int d = s[i] - '0';
            digs[nd++] = d;
            seen |= (uint16_t)(1u << d);
        }
    }
    if (nd < 13 || nd > 19) return 0;
    int uniq = 0;
    for (int d = 0; d < 10; d++) if (seen & (1u << d)) uniq++;
    if (uniq <= 2) return 0;
    int tot = 0, alt = 0;
    for (int i = nd - 1; i >= 0; i--) {
        int d = digs[i];
        if (alt) { d *= 2; if (d > 9) d -= 9; }
        tot += d;
        alt = !alt;
    }
    return (tot % 10) == 0;
}

static int pf_iban_ok(const char *s, size_t len) {
    char clean[40];
    size_t nc = 0;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == ' ') continue;
        if (nc >= 35) return 0;
        clean[nc++] = s[i];
    }
    if (nc < 15 || nc > 34) return 0;
    int rem = 0;
    for (size_t k = 0; k < nc; k++) {
        unsigned char c = (unsigned char)clean[(k + 4) % nc];
        if (c >= '0' && c <= '9') rem = (rem * 10 + (c - '0')) % 97;
        else if (c >= 'A' && c <= 'Z') rem = (rem * 100 + (c - 55)) % 97;
        else return 0;
    }
    return rem == 1;
}

static int pf_jwt_hdr_ok(const char *hdr, size_t len) {
    if (len < 8 || len > 512) return 0;
    static const int8_t b64[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1
    };
    char dec[400];
    size_t dn = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len && dn < sizeof(dec) - 1; i++) {
        unsigned char c = (unsigned char)hdr[i];
        if (c >= 128 || b64[c] < 0) return 0;
        acc = (acc << 6) | (uint32_t)b64[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dec[dn++] = (char)((acc >> bits) & 0xFFu);
        }
    }
    dec[dn] = '\0';
    return (dn > 4 && dec[0] == '{' && (strstr(dec, "\"alg\"") != NULL || strstr(dec, "\"typ\"") != NULL));
}

static float pf_shannon_entropy(const char *s, size_t n) {
    if (n <= 1) return 0.0f;
    uint16_t cnt[128] = {0};
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 128) cnt[c]++;
    }
    double h = 0.0, inv = 1.0 / (double)n;
    for (int i = 0; i < 128; i++) {
        if (cnt[i]) {
            double p = cnt[i] * inv;
            h -= p * log2(p);
        }
    }
    return (float)h;
}

/* Compute s_det[T, 8] float32 in [0, 1] for UTF-8 text and its T token byte spans [tok_s[t], tok_e[t]). */
static inline void pf_compute_sdet(const char *text, size_t len,
                                   const uint32_t *tok_s, const uint32_t *tok_e, size_t T,
                                   float *out) {
    memset(out, 0, T * PF_SDET_CH * sizeof(float));
    if (T == 0 || len == 0) return;

    PfRange ph_stk[64], cl_stk[128];
    PfRange *ph_buf = ph_stk, *cl_buf = cl_stk;
    size_t n_ph = 0, cap_ph = 64, n_cl = 0, cap_cl = 128;

    /* 1. ch 7: Placeholders (xxxx, <YOUR_...>, ${...}, changeme, dummy_key, redacted, your_api_key) */
    for (size_t i = 0; i < len; ) {
        unsigned char c = (unsigned char)text[i];
        size_t end = i;
        if (pf_tolower(c) == 'x') {
            size_t j = i;
            while (j < len && pf_tolower((unsigned char)text[j]) == 'x') j++;
            if (j - i >= 4) end = j;
        } else if (c == '<') {
            size_t j = i + 1;
            while (j < len && j - i <= 34 && (pf_is_alnum((unsigned char)text[j]) || text[j] == '_' || text[j] == '-')) j++;
            if (j < len && text[j] == '>' && (j - i - 1) >= 3) end = j + 1;
        } else if (c == '$' && i + 1 < len && text[i + 1] == '{') {
            size_t j = i + 2;
            while (j < len && j - i <= 36 && (pf_is_alnum((unsigned char)text[j]) || text[j] == '_')) j++;
            if (j < len && text[j] == '}' && (j - i - 2) >= 3) end = j + 1;
        } else if (pf_ci_match(text, len, i, "changeme")) {
            end = i + 8;
        } else if (pf_ci_match(text, len, i, "redacted")) {
            end = i + 8;
        } else if (pf_ci_match(text, len, i, "example_key") || pf_ci_match(text, len, i, "example-key") || pf_ci_match(text, len, i, "example key")) {
            end = i + 11;
        } else if (pf_ci_match(text, len, i, "dummy")) {
            size_t j = i + 5;
            if (j < len && (text[j] == '_' || text[j] == '-' || text[j] == ' ')) j++;
            if (pf_ci_match(text, len, j, "key")) end = j + 3;
            else if (pf_ci_match(text, len, j, "token")) end = j + 5;
            else if (pf_ci_match(text, len, j, "secret")) end = j + 6;
        } else if (pf_ci_match(text, len, i, "your")) {
            size_t j = i + 4;
            if (j < len && (text[j] == '_' || text[j] == '-' || text[j] == ' ')) j++;
            if (pf_ci_match(text, len, j, "api")) {
                size_t k = j + 3;
                if (k < len && (text[k] == '_' || text[k] == '-' || text[k] == ' ')) k++;
                if (pf_ci_match(text, len, k, "key")) end = k + 3;
            } else if (pf_ci_match(text, len, j, "secret")) end = j + 6;
            else if (pf_ci_match(text, len, j, "token")) end = j + 5;
            else if (pf_ci_match(text, len, j, "password")) end = j + 8;
            else if (pf_ci_match(text, len, j, "email")) end = j + 5;
            else if (pf_ci_match(text, len, j, "name")) end = j + 4;
        }
        if (end > i) {
            if (n_ph == cap_ph) {
                size_t nc = cap_ph * 2;
                PfRange *nb = (ph_buf == ph_stk) ? (PfRange *)malloc(nc * sizeof(PfRange))
                                                 : (PfRange *)realloc(ph_buf, nc * sizeof(PfRange));
                if (nb) {
                    if (ph_buf == ph_stk) memcpy(nb, ph_stk, n_ph * sizeof(PfRange));
                    ph_buf = nb; cap_ph = nc;
                }
            }
            if (n_ph < cap_ph) ph_buf[n_ph++] = (PfRange){i, end};
            pf_sdet_paint(out, tok_s, tok_e, T, i, end, 7, 1.0f);
            i = end;
        } else {
            i++;
        }
    }

    /* 2. ch 5: Clean technical hashes, RFC-4122 UUIDs, 0x hex, ISO-8601 UTC timestamps */
    for (size_t i = 0; i < len; ) {
        size_t end = i;
        /* UUID: 8-4-4-4-12 hex */
        if (i + 36 <= len && text[i+8] == '-' && text[i+13] == '-' && text[i+18] == '-' && text[i+23] == '-'
            && (i == 0 || !pf_is_hex((unsigned char)text[i-1]))
            && (i + 36 == len || !pf_is_hex((unsigned char)text[i+36]))) {
            int ok = 1;
            for (size_t k = 0; k < 36; k++) {
                if (k == 8 || k == 13 || k == 18 || k == 23) continue;
                if (!pf_is_hex((unsigned char)text[i + k])) { ok = 0; break; }
            }
            if (ok) end = i + 36;
        }
        /* ISO-8601 UTC/offset timestamp: YYYY-MM-DDTHH:MM:SS(.frac)?(Z|+-HH:?MM) */
        if (end == i && i + 20 <= len && (i == 0 || !pf_is_digit((unsigned char)text[i-1]))
            && pf_is_digit((unsigned char)text[i]) && text[i+4] == '-' && text[i+7] == '-'
            && text[i+10] == 'T' && text[i+13] == ':' && text[i+16] == ':') {
            int ok = pf_is_digit((unsigned char)text[i+1]) && pf_is_digit((unsigned char)text[i+2]) && pf_is_digit((unsigned char)text[i+3])
                  && pf_is_digit((unsigned char)text[i+5]) && pf_is_digit((unsigned char)text[i+6])
                  && pf_is_digit((unsigned char)text[i+8]) && pf_is_digit((unsigned char)text[i+9])
                  && pf_is_digit((unsigned char)text[i+11]) && pf_is_digit((unsigned char)text[i+12])
                  && pf_is_digit((unsigned char)text[i+14]) && pf_is_digit((unsigned char)text[i+15])
                  && pf_is_digit((unsigned char)text[i+17]) && pf_is_digit((unsigned char)text[i+18]);
            if (ok) {
                size_t j = i + 19;
                if (j < len && text[j] == '.') {
                    j++;
                    while (j < len && pf_is_digit((unsigned char)text[j])) j++;
                }
                if (j < len && text[j] == 'Z') {
                    j++;
                    if (j == len || !pf_is_digit((unsigned char)text[j])) end = j;
                } else if (j + 5 <= len && (text[j] == '+' || text[j] == '-')
                           && pf_is_digit((unsigned char)text[j+1]) && pf_is_digit((unsigned char)text[j+2])) {
                    j += 3;
                    if (j < len && text[j] == ':') j++;
                    if (j + 2 <= len && pf_is_digit((unsigned char)text[j]) && pf_is_digit((unsigned char)text[j+1])) {
                        j += 2;
                        if (j == len || !pf_is_digit((unsigned char)text[j])) end = j;
                    }
                }
            }
        }
        /* sha256:/sha384:/sha512: or sha256-base64 or 40/64-char lower hex or 0x hex */
        if (end == i && (i == 0 || !pf_is_alnum((unsigned char)text[i-1]))) {
            if (i + 10 <= len && text[i] == '0' && text[i+1] == 'x') {
                size_t j = i + 2;
                while (j < len && pf_is_hex((unsigned char)text[j])) j++;
                if (j - i >= 10 && (j == len || !pf_is_alnum((unsigned char)text[j]))) end = j;
            } else if (i + 7 < len && memcmp(text + i, "sha", 3) == 0 &&
                       ((memcmp(text + i + 3, "256", 3) == 0 || memcmp(text + i + 3, "384", 3) == 0 || memcmp(text + i + 3, "512", 3) == 0)) &&
                       (text[i + 6] == ':' || text[i + 6] == '-')) {
                size_t j = i + 7;
                if (text[i + 6] == '-') {
                    while (j < len && (pf_is_alnum((unsigned char)text[j]) || text[j] == '+' || text[j] == '/' || text[j] == '=')) j++;
                    if (j - (i + 7) >= 32 && (j == len || !pf_is_alnum((unsigned char)text[j]))) end = j;
                } else {
                    while (j < len && pf_is_lhex((unsigned char)text[j])) j++;
                    size_t hl = j - (i + 7);
                    if ((hl == 40 || hl == 64) && (j == len || !pf_is_alnum((unsigned char)text[j]))) end = j;
                }
            } else if (pf_is_lhex((unsigned char)text[i])) {
                size_t j = i;
                while (j < len && pf_is_lhex((unsigned char)text[j])) j++;
                size_t hl = j - i;
                if ((hl == 40 || hl == 64) && (j == len || !pf_is_alnum((unsigned char)text[j]))) end = j;
            }
        }
        if (end > i) {
            if (n_cl == cap_cl) {
                size_t nc = cap_cl * 2;
                PfRange *nb = (cl_buf == cl_stk) ? (PfRange *)malloc(nc * sizeof(PfRange))
                                                 : (PfRange *)realloc(cl_buf, nc * sizeof(PfRange));
                if (nb) {
                    if (cl_buf == cl_stk) memcpy(nb, cl_stk, n_cl * sizeof(PfRange));
                    cl_buf = nb; cap_cl = nc;
                }
            }
            if (n_cl < cap_cl) cl_buf[n_cl++] = (PfRange){i, end};
            pf_sdet_paint(out, tok_s, tok_e, T, i, end, 5, 1.0f);
            i = end;
        } else {
            i++;
        }
    }

    /* 3. ch 0: Luhn credit cards ([3-6] + 12..18 digit/sep + digit) */
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c >= '3' && c <= '6' && (i == 0 || !pf_is_alnum((unsigned char)text[i-1]))) {
            size_t j = i + 1;
            int nd = 1;
            while (j < len && nd < 20) {
                unsigned char cj = (unsigned char)text[j];
                if (pf_is_digit(cj)) { nd++; j++; }
                else if ((cj == ' ' || cj == '-') && j + 1 < len && pf_is_digit((unsigned char)text[j+1])) { j++; }
                else break;
            }
            if (nd >= 13 && nd <= 19 && (j == len || !pf_is_alnum((unsigned char)text[j]))) {
                if (!pf_ranges_overlap(ph_buf, n_ph, i, j) && pf_luhn_ok(text + i, j - i)) {
                    pf_sdet_paint(out, tok_s, tok_e, T, i, j, 0, 1.0f);
                    i = j - 1;
                }
            }
        }
    }

    /* 4. ch 1: IBAN mod-97 ([A-Z]{2}[0-9]{2}([ ]?[A-Z0-9]){11..30}) */
    for (size_t i = 0; i + 15 <= len; i++) {
        if (pf_is_upper((unsigned char)text[i]) && pf_is_upper((unsigned char)text[i+1])
            && pf_is_digit((unsigned char)text[i+2]) && pf_is_digit((unsigned char)text[i+3])
            && (i == 0 || !pf_is_alnum((unsigned char)text[i-1]))) {
            size_t j = i + 4, nc = 4;
            while (j < len && nc < 35) {
                unsigned char cj = (unsigned char)text[j];
                if (pf_is_upper(cj) || pf_is_digit(cj)) { nc++; j++; }
                else if (cj == ' ' && j + 1 < len && (pf_is_upper((unsigned char)text[j+1]) || pf_is_digit((unsigned char)text[j+1]))) { j++; }
                else break;
            }
            if (nc >= 15 && nc <= 34 && (j == len || !pf_is_alnum((unsigned char)text[j]))) {
                if (pf_iban_ok(text + i, j - i)) {
                    pf_sdet_paint(out, tok_s, tok_e, T, i, j, 1, 1.0f);
                    i = j - 1;
                }
            }
        }
    }

    /* 5. ch 2: Valid 3-part JWT (eyJ...) */
    for (size_t i = 0; i + 28 <= len; i++) {
        if (text[i] == 'e' && text[i+1] == 'y' && text[i+2] == 'J'
            && (i == 0 || !pf_is_b64u((unsigned char)text[i-1]))) {
            size_t p1 = i + 3;
            while (p1 < len && pf_is_b64u((unsigned char)text[p1])) p1++;
            if (p1 < len && text[p1] == '.' && p1 - i >= 11) {
                size_t p2 = p1 + 1;
                while (p2 < len && pf_is_b64u((unsigned char)text[p2])) p2++;
                if (p2 < len && text[p2] == '.' && p2 - p1 - 1 >= 8) {
                    size_t p3 = p2 + 1;
                    while (p3 < len && pf_is_b64u((unsigned char)text[p3])) p3++;
                    if (p3 - p2 - 1 >= 8 && (p3 == len || !pf_is_b64u((unsigned char)text[p3]))) {
                        if (pf_jwt_hdr_ok(text + i, p1 - i)) {
                            pf_sdet_paint(out, tok_s, tok_e, T, i, p3, 2, 1.0f);
                            i = p3 - 1;
                        }
                    }
                }
            }
        }
    }

    /* 6. ch 3: Known secret prefixes / PEM / DB-URI */
    for (size_t i = 0; i < len; i++) {
        size_t end = i;
        if (i + 20 <= len && memcmp(text + i, "sk-", 3) == 0) {
            static const char *const skp[] = {"proj-", "live-", "test-", "ant-", "svcacct-"};
            for (int k = 0; k < 5; k++) {
                size_t pl = strlen(skp[k]);
                if (i + 3 + pl + 12 <= len && memcmp(text + i + 3, skp[k], pl) == 0) {
                    size_t j = i + 3 + pl;
                    while (j < len && pf_is_b64u((unsigned char)text[j])) j++;
                    if (j - (i + 3 + pl) >= 12) { end = j; break; }
                }
            }
        } else if (i + 24 <= len && (memcmp(text + i, "sk_live_", 8) == 0 || memcmp(text + i, "sk_test_", 8) == 0 ||
                                     memcmp(text + i, "rk_live_", 8) == 0 || memcmp(text + i, "rk_test_", 8) == 0 ||
                                     memcmp(text + i, "pk_live_", 8) == 0 || memcmp(text + i, "pk_test_", 8) == 0)) {
            size_t j = i + 8;
            while (j < len && pf_is_alnum((unsigned char)text[j])) j++;
            if (j - (i + 8) >= 16) end = j;
        } else if (i + 22 <= len && memcmp(text + i, "whsec_", 6) == 0) {
            size_t j = i + 6;
            while (j < len && pf_is_alnum((unsigned char)text[j])) j++;
            if (j - (i + 6) >= 16) end = j;
        } else if (i + 24 <= len && text[i] == 'g' && text[i+1] == 'h' && text[i+3] == '_' &&
                   (text[i+2] == 'p' || text[i+2] == 'o' || text[i+2] == 'u' || text[i+2] == 's' || text[i+2] == 'r')) {
            size_t j = i + 4;
            while (j < len && pf_is_alnum((unsigned char)text[j])) j++;
            if (j - (i + 4) >= 20) end = j;
        } else if (i + 31 <= len && memcmp(text + i, "github_pat_", 11) == 0) {
            size_t j = i + 11;
            while (j < len && (pf_is_alnum((unsigned char)text[j]) || text[j] == '_')) j++;
            if (j - (i + 11) >= 20) end = j;
        } else if (i + 20 <= len && (memcmp(text + i, "AKIA", 4) == 0 || memcmp(text + i, "ASIA", 4) == 0)) {
            int ok = 1;
            for (size_t k = 4; k < 20; k++) {
                if (!pf_is_upper((unsigned char)text[i+k]) && !pf_is_digit((unsigned char)text[i+k])) { ok = 0; break; }
            }
            if (ok) end = i + 20;
        } else if (i + 21 <= len && memcmp(text + i, "xox", 3) == 0 && text[i+4] == '-' &&
                   (text[i+3] == 'b' || text[i+3] == 'a' || text[i+3] == 'p' || text[i+3] == 'r' || text[i+3] == 's')) {
            size_t j = i + 5;
            while (j < len && (pf_is_alnum((unsigned char)text[j]) || text[j] == '-')) j++;
            if (j - (i + 5) >= 16) end = j;
        } else if (i + 34 <= len && memcmp(text + i, "AIza", 4) == 0) {
            size_t j = i + 4;
            while (j < len && pf_is_b64u((unsigned char)text[j])) j++;
            if (j - (i + 4) >= 30) end = j;
        } else if (i + 36 <= len && memcmp(text + i, "SG.", 3) == 0) {
            size_t j = i + 3;
            while (j < len && pf_is_b64u((unsigned char)text[j])) j++;
            if (j - (i + 3) >= 16 && j < len && text[j] == '.') {
                size_t k = j + 1;
                while (k < len && pf_is_b64u((unsigned char)text[k])) k++;
                if (k - (j + 1) >= 16) end = k;
            }
        } else if (i + 24 <= len && memcmp(text + i, "npm_", 4) == 0) {
            size_t j = i + 4;
            while (j < len && pf_is_alnum((unsigned char)text[j])) j++;
            if (j - (i + 4) >= 20) end = j;
        } else if (i + 24 <= len && memcmp(text + i, "pypi-AgE", 8) == 0) {
            size_t j = i + 8;
            while (j < len && pf_is_b64u((unsigned char)text[j])) j++;
            if (j - (i + 8) >= 16) end = j;
        } else if (i + 26 <= len && memcmp(text + i, "glpat-", 6) == 0) {
            size_t j = i + 6;
            while (j < len && pf_is_b64u((unsigned char)text[j])) j++;
            if (j - (i + 6) >= 20) end = j;
        } else if (i + 34 <= len && text[i] == 'S' && text[i+1] == 'K' &&
                   (i == 0 || !pf_is_alnum((unsigned char)text[i-1])) &&
                   (i + 34 == len || !pf_is_alnum((unsigned char)text[i+34]))) {
            int ok = 1;
            for (size_t k = 2; k < 34; k++) {
                if (!pf_is_lhex((unsigned char)text[i+k])) { ok = 0; break; }
            }
            if (ok) end = i + 34;
        } else if (i + 27 <= len && memcmp(text + i, "-----BEGIN ", 11) == 0) {
            const char *pk = strstr(text + i, "PRIVATE KEY-----");
            if (pk && (size_t)(pk - (text + i)) < 48) {
                const char *ep = strstr(pk + 16, "-----END ");
                if (ep && (size_t)(ep - (text + i)) < 2480) {
                    const char *e2 = strstr(ep, "PRIVATE KEY-----");
                    if (e2 && (size_t)(e2 - ep) < 48) end = (size_t)(e2 + 16 - text);
                }
            }
        } else if (i + 15 <= len && (memcmp(text + i, "postgres://", 11) == 0 || memcmp(text + i, "postgresql://", 13) == 0 ||
                                     memcmp(text + i, "mysql://", 8) == 0 || memcmp(text + i, "redis://", 8) == 0 ||
                                     memcmp(text + i, "mongodb://", 10) == 0 || memcmp(text + i, "mongodb+srv://", 14) == 0 ||
                                     memcmp(text + i, "amqp://", 7) == 0 || memcmp(text + i, "http://", 7) == 0 ||
                                     memcmp(text + i, "https://", 8) == 0)) {
            const char *sl = strstr(text + i, "://");
            size_t j = (size_t)(sl + 3 - text);
            size_t colon = 0, at = 0;
            while (j < len && text[j] > ' ' && text[j] != '"' && text[j] != '\'' && text[j] != '<' && text[j] != '>') {
                if (text[j] == ':' && !colon && !at) colon = j;
                else if (text[j] == '@' && !at) at = j;
                j++;
            }
            if (colon > 0 && at > colon + 4 && j > at + 1) end = j;
        }
        if (end > i) {
            if (!pf_ranges_overlap(ph_buf, n_ph, i, end)) {
                pf_sdet_paint(out, tok_s, tok_e, T, i, end, 3, 1.0f);
            }
            i = end - 1;
        }
    }

    /* 7. ch 4: High-entropy mixed-class runs (>=10 chars, excluding clean hashes/UUIDs/placeholders) */
    for (size_t i = 0; i < len; ) {
        if (!pf_is_run_ch((unsigned char)text[i])) { i++; continue; }
        size_t j = i;
        while (j < len && pf_is_run_ch((unsigned char)text[j]) && j - i < 128) j++;
        size_t rl = j - i;
        if (rl >= 10 && !pf_ranges_overlap(cl_buf, n_cl, i, j) && !pf_ranges_overlap(ph_buf, n_ph, i, j)) {
            int all_hex = 1, has_u = 0, has_l = 0, has_d = 0, has_sym = 0;
            for (size_t k = i; k < j; k++) {
                unsigned char ck = (unsigned char)text[k];
                if (!pf_is_hex(ck)) all_hex = 0;
                if (pf_is_upper(ck)) has_u = 1;
                else if (pf_is_lower(ck)) has_l = 1;
                else if (pf_is_digit(ck)) has_d = 1;
                else has_sym = 1;
            }
            if (!(all_hex && (rl == 32 || rl == 40 || rl == 64))) {
                if ((has_u && has_l && has_d) || (has_d && (has_u || has_l) && has_sym)) {
                    float h = pf_shannon_entropy(text + i, rl);
                    if (h >= 3.2f) {
                        float val = (h - 2.8f) / 2.2f;
                        if (val > 1.0f) val = 1.0f;
                        if (val < 0.0f) val = 0.0f;
                        pf_sdet_paint(out, tok_s, tok_e, T, i, j, 4, val);
                    }
                }
            }
        }
        i = j;
    }

    /* 8. ch 6: Structural email or 10..15-digit phone */
    for (size_t i = 0; i < len; i++) {
        if (text[i] == '@' && i > 0 && i + 4 < len) {
            size_t s = i;
            while (s > 0 && (pf_is_alnum((unsigned char)text[s-1]) || text[s-1] == '.' || text[s-1] == '_' ||
                             text[s-1] == '%' || text[s-1] == '+' || text[s-1] == '-')) s--;
            size_t e = i + 1;
            size_t last_dot = 0;
            while (e < len && (pf_is_alnum((unsigned char)text[e]) || text[e] == '.' || text[e] == '-')) {
                if (text[e] == '.') last_dot = e;
                e++;
            }
            if (i - s >= 1 && i - s <= 64 && last_dot > i + 1 && e - last_dot - 1 >= 2 && e - last_dot - 1 <= 12) {
                if (!pf_ranges_overlap(ph_buf, n_ph, s, e)) {
                    pf_sdet_paint(out, tok_s, tok_e, T, s, e, 6, 1.0f);
                }
            }
        }
    }
    /* Phone patterns matching train/s_det.py _RE_PHONE exactly:
     *   1) +[1-9][0-9]{0,2}[ .-]?(?:([0-9]{1,4})|[0-9]{1,4})[ .-]?[0-9]{2,4}[ .-]?[0-9]{3,5}
     *   2) ([0-9]{3})[ .-]?[0-9]{3}[ .-][0-9]{4}
     *   3) [0-9]{3}[ .-][0-9]{3}[ .-][0-9]{4}
     *   4) 0[789]0-[0-9]{4}-[0-9]{4} */
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (!((c == '+' || c == '(' || pf_is_digit(c)) && (i == 0 || !pf_is_alnum((unsigned char)text[i-1]))))
            continue;
        size_t end = 0;
        if (c == '+') {
            /* Branch 1: E.164 / international (+cc ...) */
            size_t p = i + 1;
            if (p < len && text[p] >= '1' && text[p] <= '9') {
                /* Try cc length 1..3 (greedy like regex) */
                for (int ccl = 3; ccl >= 1 && !end; ccl--) {
                    if (p + (size_t)ccl > len) continue;
                    int ok = 1;
                    for (int k = 1; k < ccl; k++) if (!pf_is_digit((unsigned char)text[p + (size_t)k])) ok = 0;
                    if (!ok) continue;
                    size_t q = p + (size_t)ccl;
                    if (q < len && (text[q] == ' ' || text[q] == '.' || text[q] == '-')) q++;
                    if (q < len && text[q] == '(') {
                        size_t a = q + 1;
                        while (a < len && a - (q + 1) < 4 && pf_is_digit((unsigned char)text[a])) a++;
                        if (a > q + 1 && a < len && text[a] == ')') {
                            size_t r = a + 1;
                            if (r < len && (text[r] == ' ' || text[r] == '.' || text[r] == '-')) r++;
                            for (int g2 = 4; g2 >= 2 && !end; g2--) {
                                if (r + (size_t)g2 > len) continue;
                                int ok2 = 1;
                                for (int k = 0; k < g2; k++) if (!pf_is_digit((unsigned char)text[r + (size_t)k])) ok2 = 0;
                                if (!ok2) continue;
                                size_t s = r + (size_t)g2;
                                if (s < len && (text[s] == ' ' || text[s] == '.' || text[s] == '-')) s++;
                                int g3 = 0;
                                while (s + (size_t)g3 < len && g3 < 5 && pf_is_digit((unsigned char)text[s + (size_t)g3])) g3++;
                                if (g3 >= 3 && (s + (size_t)g3 == len || !pf_is_alnum((unsigned char)text[s + (size_t)g3])))
                                    end = s + (size_t)g3;
                            }
                        }
                    } else {
                        for (int g1 = 4; g1 >= 1 && !end; g1--) {
                            if (q + (size_t)g1 > len) continue;
                            int ok1 = 1;
                            for (int k = 0; k < g1; k++) if (!pf_is_digit((unsigned char)text[q + (size_t)k])) ok1 = 0;
                            if (!ok1) continue;
                            size_t r = q + (size_t)g1;
                            if (r < len && (text[r] == ' ' || text[r] == '.' || text[r] == '-')) r++;
                            for (int g2 = 4; g2 >= 2 && !end; g2--) {
                                if (r + (size_t)g2 > len) continue;
                                int ok2 = 1;
                                for (int k = 0; k < g2; k++) if (!pf_is_digit((unsigned char)text[r + (size_t)k])) ok2 = 0;
                                if (!ok2) continue;
                                size_t s = r + (size_t)g2;
                                if (s < len && (text[s] == ' ' || text[s] == '.' || text[s] == '-')) s++;
                                int g3 = 0;
                                while (s + (size_t)g3 < len && g3 < 5 && pf_is_digit((unsigned char)text[s + (size_t)g3])) g3++;
                                if (g3 >= 3 && (s + (size_t)g3 == len || !pf_is_alnum((unsigned char)text[s + (size_t)g3])))
                                    end = s + (size_t)g3;
                            }
                        }
                    }
                }
            }
        } else if (c == '(') {
            /* Branch 2: (ddd)[ .-]?ddd[ .-]dddd */
            if (i + 12 <= len && pf_is_digit((unsigned char)text[i+1]) && pf_is_digit((unsigned char)text[i+2])
                && pf_is_digit((unsigned char)text[i+3]) && text[i+4] == ')') {
                size_t q = i + 5;
                if (q < len && (text[q] == ' ' || text[q] == '.' || text[q] == '-')) q++;
                if (q + 8 <= len && pf_is_digit((unsigned char)text[q]) && pf_is_digit((unsigned char)text[q+1]) && pf_is_digit((unsigned char)text[q+2])
                    && (text[q+3] == ' ' || text[q+3] == '.' || text[q+3] == '-')
                    && pf_is_digit((unsigned char)text[q+4]) && pf_is_digit((unsigned char)text[q+5]) && pf_is_digit((unsigned char)text[q+6]) && pf_is_digit((unsigned char)text[q+7])
                    && (q + 8 == len || !pf_is_alnum((unsigned char)text[q+8])))
                    end = q + 8;
            }
        } else {
            /* Branch 3: ddd[ .-]ddd[ .-]dddd */
            if (i + 12 <= len && pf_is_digit((unsigned char)text[i+1]) && pf_is_digit((unsigned char)text[i+2])
                && (text[i+3] == ' ' || text[i+3] == '.' || text[i+3] == '-')
                && pf_is_digit((unsigned char)text[i+4]) && pf_is_digit((unsigned char)text[i+5]) && pf_is_digit((unsigned char)text[i+6])
                && (text[i+7] == ' ' || text[i+7] == '.' || text[i+7] == '-')
                && pf_is_digit((unsigned char)text[i+8]) && pf_is_digit((unsigned char)text[i+9]) && pf_is_digit((unsigned char)text[i+10]) && pf_is_digit((unsigned char)text[i+11])
                && (i + 12 == len || !pf_is_alnum((unsigned char)text[i+12]))) {
                end = i + 12;
            }
            /* Branch 4: 0[789]0-dddd-dddd */
            if (!end && i + 13 <= len && text[i] == '0' && (text[i+1] == '7' || text[i+1] == '8' || text[i+1] == '9') && text[i+2] == '0'
                && text[i+3] == '-' && pf_is_digit((unsigned char)text[i+4]) && pf_is_digit((unsigned char)text[i+5]) && pf_is_digit((unsigned char)text[i+6]) && pf_is_digit((unsigned char)text[i+7])
                && text[i+8] == '-' && pf_is_digit((unsigned char)text[i+9]) && pf_is_digit((unsigned char)text[i+10]) && pf_is_digit((unsigned char)text[i+11]) && pf_is_digit((unsigned char)text[i+12])
                && (i + 13 == len || !pf_is_alnum((unsigned char)text[i+13]))) {
                end = i + 13;
            }
        }
        if (end > i) {
            if (!pf_ranges_overlap(cl_buf, n_cl, i, end) && !pf_ranges_overlap(ph_buf, n_ph, i, end)) {
                pf_sdet_paint(out, tok_s, tok_e, T, i, end, 6, 1.0f);
                i = end - 1;
            }
        }
    }
    if (ph_buf != ph_stk) free(ph_buf);
    if (cl_buf != cl_stk) free(cl_buf);
}

#endif /* PF_SDET_H */

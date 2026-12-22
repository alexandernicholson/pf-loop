# Configuration, Portability & Approximate Modes

## Complete CLI & Environment Reference

```text
# Server, Reverse Proxy, Rules & Observability (recommended default for production)
./pf --serve PORT          # HTTP/1.1 keep-alive server, Decision API & reverse proxy on 127.0.0.1:PORT
./pf --workers N           # bounded HTTP worker pool size (default 64; paired with kqueue on macOS)
./pf --upstream URL        # upstream base URL for /v1/chat/completions & /v1/messages
./pf --rules PATH          # deterministic JSON allowlist/denylist rules (literals & POSIX regexes)
./pf --session-ttl SEC     # X-PF-Session-Id vault TTL in seconds (default 1800; 256-slot LRU)
./pf --audit-log PATH      # append-only zero-PII JSONL audit log (never writes raw text or PII)
./pf --linger MS           # Metal adaptive batcher max linger (ms)
./pf --linger-gap US       # Metal idle-gap flush trigger (us)
./pf --ane-linger US       # ANE B=16 micro-batcher max linger (us, default 600; 0 at C=1)
./pf --dispatch-tok N      # immediate-dispatch token watermark
./pf --linger-fixed        # disable adaptive linger
./pf --no-keepalive        # disable HTTP/1.1 keep-alive
./pf --seg-cache / --no-seg-cache # toggle exact 128-bit inter-cascade segment cache (auto in --serve)

# CLI & Batch
./pf "text"                # mask single string
./pf -f file               # read file ("-" = stdin)
./pf -j / --json           # emit JSONL spans with byte offsets
./pf --vault               # emit indexed placeholders (<PRIVATE_PERSON_1>) + JSON vault map
./pf --lines / -l          # one document per line (packed batching; combine with --seg-cache to dedup)
./pf --batch N             # token budget per batch (default 65536 Metal / 16384 CPU)
./pf --ctx N               # max context window (default 4096)
./pf --argmax              # per-token argmax instead of Viterbi
./pf --stats               # detailed ANE / Metal / SME2 timing on stderr

# Hardware & Accuracy Controls
./pf --exact               # reference-matching BFDOT CPU path (bit-identical)
./pf --metal / --cpu       # force Metal GPU or CPU/SME2 backend
./pf --hetero / --no-hetero# toggle concurrent Metal GPU + CPU SME2 (auto >= 32k tok)
./pf --no-cache            # disable mmap caches in model/.pf_*.cache
./pf --screen / --no-screen# toggle Direct ANE cascade (auto when assets exist)
./pf --screen-mode M       # ANE preset: ultra | strict (default) | fast | turbo
./pf --screen-thresh F     # override ANE clean-skip logit threshold
./pf --slice-pad N         # +-token context padding around ANE-flagged long-doc slices (default 256)
./pf --direct-margin F     # override direct-PII margin threshold (disables FoK)
./pf --no-direct-pii       # clean-skip only on ANE (all flagged docs -> 1.5B)
./pf --no-int8 / --int8    # toggle Hadamard INT8 experts on CPU/SME2

# Calibration, Trimming & Distillation
./pf --trim trim/w480.mask # narrower experts (~1.2x faster, approximate)
./pf --case-beta B         # CASE contribution-aware expert skipping (gate * ||W_down||_rms, opt-in)
./pf --skip-beta B         # drop low-weight router slots (approximate, default off)
./pf --calib out.bin       # dump per-neuron expert importance stats for trim.py
./pf --dump-teacher out.bin# dump compact binary teacher ids/tags/probs
./pf --dump-logprobs / --dump-tokens

# Environment Variables
PF_MODEL=/path/to/model    # checkpoint directory (default ./model)
PF_NO_METAL=1              # disable Metal GPU (compile-time via make or runtime)
PF_NO_ANE=1                # disable Direct ANE (compile-time via make or runtime)
PF_NO_SCREEN=1             # runtime opt-out of ANE cascade
PF_NO_CACHE=1              # disable weight/tokenizer caches
PF_HETERO=0|1              # override heterogeneous GPU+CPU mode
PF_THREADS=N               # override CPU worker thread count
```

## Deterministic Rules Engine (`--rules rules.json`)

Pass `--rules PATH` in either CLI or `--serve` mode to enforce deterministic
business-specific allowlists and denylists alongside the neural model:

```json
{
  "allowlist": ["Acme Corp", "/^internal-[0-9]+$/"],
  "denylist": [
    {"label": "EMPLOYEE_ID", "regex": "EMP-[0-9]{6}"},
    {"label": "SECRET", "regex": "internal_tok_[A-Za-z0-9]{16}"}
  ]
}
```

- `allowlist` entries wrapped in `/.../` compile as POSIX Extended Regular
  Expressions; plain strings match case-insensitively. Any model span
  overlapping an allowlist match is suppressed.
- `denylist` rules always run — including on ANE clean-skips and `SegCache`
  hits — and emit `<LABEL>` (or indexed `<LABEL_1>` in vault/proxy mode).

## Portability & Build Variants

One binary adapts at runtime to the host CPU/GPU/ANE:

- **macOS (Apple Silicon M4+ / M3 / M2 / M1)**: `make` builds Metal + Direct
  ANE + SME2 + NEON `BFDOT` + `NSURLSession` HTTPS reverse proxy + `kqueue`
  reactor. Runtime checks select Apple9 Metal, Direct ANE (if
  `model/pf_screener_*` exists), and SME2 (`FEAT_SME2`).
- **Universal BF16 Mac binary (M2–M4+)**:
  `make CFLAGS="-O3 -std=c11 -Wall -Wextra -mcpu=apple-m2"`
- **CPU-only / Linux (x86-64 AVX2+FMA, AWS Graviton 3/4, or scalar C)**:
  ```sh
  cc -O3 -std=c11 -march=native -pthread -o pf pf.c -lm
  ```
  Includes the bounded pthread HTTP worker pool, `SegCache`, session-sticky
  vaults, `--rules`, `/metrics`, and a built-in pure-C POSIX HTTP/1.1 streaming
  reverse proxy fallback for `--upstream http://...` (put behind Envoy/nginx or
  a TLS sidecar for upstream HTTPS). Add `-DPF_NO_SME` to build without SME2.
  `BFDOT`, `AVX2`, and scalar C produce byte-identical output. `--int8`
  accumulates in exact INT32 across SME2 `SMOPA`, NEON `SDOT`, and scalar C.

## Approximate Modes

### Expert Width Trimming (`--trim`)

`--trim MASK` keeps only the highest-importance intermediate neurons of every
expert and re-packs densely at load (`trim/w480.mask` keeps 480 of 640 neurons
= 75% of expert compute). **Not output-preserving** — validate on your corpus.

| Eval set | lines changed | span F1 vs untrimmed | char F1 vs gold (untrimmed → trimmed) |
|---|---:|---:|---|
| 6k loghub lines, 12 systems | `13.7%` | `0.880` | (no gold) |
| 1k English, PII-Masking-300k | `5.2%` | `0.991` | `0.926 → 0.926` |
| 1.5k Japanese, openpii-1.5m ja + Sumi | `28.1%` | `0.944` | `0.796 → 0.797` |

Build a custom mask for your traffic (width must be a multiple of 8):

```sh
./pf --lines --calib en.bin   -f english.txt  > /dev/null
./pf --lines --calib ja.bin   -f japanese.txt > /dev/null
./pf --lines --calib logs.bin -f logs.txt     > /dev/null
python3 trim.py my.mask 480 en.bin ja.bin logs.bin
```

### Dynamic Expert Skipping (`--case-beta`, `--skip-beta`)

- `--case-beta B` weights each routed expert by `gate * ||W_down||_rms` before
  pruning low-contribution slots (consistently higher F1 than naive router-only
  skipping at the same compute budget).
- `--skip-beta B` drops router slots whose weight is below `B × top_slot` and
  renormalizes. Even `B=0.02` flips ~8% of dense-PII docs (mostly near-tie span
  edges); `B=0.6` is ~30% faster. Both default to off (`0.0`).

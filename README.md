# `pf-Loop` (`pf`)

`pf` is a zero-dependency C + Objective-C privacy redaction engine, guardrail
Decision API, and reversible OpenAI/Anthropic LLM proxy. On Apple Silicon, `pf`
runs **`pf-Loop`** — a standalone **234.9 MB neural-weight (`254.8 MB` full package; `150M-A5.5M`, `150M-A1.6M` at
`k=0`) adaptive looped privacy filter** powered by a
**218M tok/s C `o200k_base` tokenizer**, **sub-millisecond Direct ANE + Metal `k=0`**
(`~0.3 ms` ANE pass, `0.54 ms` HTTP p50, `1.86 ms` p99, `1.83M tok/s` 5-suite batch mean, up to `3.00M tok/s`), and **native Metal
FP16 Tensor-Core adaptive depth (`k=1..8`) with FFD active-segment compaction** — delivering **`92.5–92.6%` 5-suite Macro Strict F1 (`95.0–95.1%` Relax F1, `3.2%` Char Leak)**, **`82.3–82.4%` Strict F1 (`+25.3` to `+25.4 pp` over OpenAI PF)** across all 8 unseen benchmarks (`67,157` docs), **`96.7%` Typed Token F1 (`97.3%` Binary)** across all 6 languages of OpenAI's 47.7K-doc `PII-Masking-300k` benchmark, and **`8.2×–38.9×`** higher throughput than `openai/privacy-filter` in matched batched PyTorch MPS FP16 (**`5.7×–29.0×`** vs. native C/SME2 `OpenAI PF`, up to **`5,407×`** vs. OpenAI's official `opf` GitHub harness, and `+27.2–27.3 pp` Strict F1 at up to `1,382×` the speed of `NVIDIA GLiNER-PII` in its official harness).

See the technical paper at [docs/paper/pf-loop.pdf](docs/paper/pf-loop.pdf) for
the full architecture, anti-collapse loop diagnostics, 8-benchmark evaluation,
and competitor Pareto analysis.

## System Architecture

```mermaid
flowchart TB
    IN["HTTP Server (kqueue Reactor + 64 Workers: /redact, /v1/decisions, /v1/moderations, /v1/chat/completions, /v1/messages, /metrics) or CLI"]:::io
    TOK["o200k_base C Tokenizer (218M tok/s) + s_det[8] Deterministic Verifier (~6 us/doc) + FFD Bin Packer (~94% fill)"]:::io
    SC{"Exact 128-bit SegCache (4-way, 0.09 ms hit)"}:::cache

    subgraph T1 ["Tier 1: pf-Loop k=0 Prelude (150M-A1.6M, Non-Dilated Canon + SwiGLU)"]
        direction LR
        ANE1["Single Requests (C=1): Direct ANE W=64/128/256 (0.54 ms HTTP p50, ~5 W)"]:::ane
        HET1["Batches (nw >= 32, ultra): Direct ANE B=16 || Native Metal GPU B=128 (1.83M-3.00M tok/s)"]:::gpu
        ENG["Folded emb.f16 (153.6 MB) + 8-Head INT8 Engram (69.2 MB mmap) + s_det[8]"]:::mem
        ENG --> ANE1
        ENG --> HET1
    end

    DEC{"Segment Early-Exit Gate (min p_exit >= tau, Clean & Confident Fast-Exit)"}:::gate
    FAST["Tier-1 Exit (0.54 ms HTTP C=1 / 1.83M tok/s ultra)"]:::clean

    subgraph T2 ["Tier 2: Metal GPU Adaptive Core (k=1..8, FFD Active-Segment Compaction)"]
        direction LR
        KN["2x Shared GatedAttn (6x64) + Canon + ValRes + Delta-AttnRes (5.52M Core, 11.0 MB FP16)"]:::gpu
        REF["Exact 33x33 Linear-Chain BIOES CRF + Optional SpanDecisionRefiner"]:::cpu
        KN --> REF
    end

    T3{"Optional Tier 3 (--judge-url): Uncertain Spans Only"}:::gate
    JUDGE["External Decision API (e.g., Nemotron 3.5 Decision 8B via POST /v1/decisions)"]:::direct

    VIT["BIOES Span Decode + Rules Engine (--rules) + Session-Sticky Vault"]:::out
    OUT["Redacted JSON / Decision API / Streaming SSE Re-Hydrated Proxy (Text & Tool Calls) + Audit Log"]:::io

    IN --> TOK --> SC
    SC -->|"Cache hit"| VIT
    SC -->|"Miss"| ENG
    ANE1 --> DEC
    HET1 --> DEC
    DEC -->|"Exited segments (ultra/fast/strict/deep)"| FAST --> VIT
    DEC -->|"Escalated segments (FFD compacted)"| KN
    REF --> T3
    T3 -->|"Confident span"| VIT
    T3 -->|"Uncertain span (optional --judge-url)"| JUDGE --> VIT
    VIT --> OUT

    classDef io fill:#F1F5F9,stroke:#94A3B8,color:#1E293B,stroke-width:1.5px
    classDef cache fill:#FEF9C3,stroke:#EAB308,color:#1E293B,stroke-width:1.5px
    classDef mem fill:#F3E8FF,stroke:#C084FC,color:#1E293B,stroke-width:1.5px
    classDef ane fill:#E8F4FD,stroke:#60A5FA,color:#1E293B,stroke-width:1.5px
    classDef gate fill:#FFF4E5,stroke:#FBBF24,color:#1E293B,stroke-width:1.5px
    classDef clean fill:#E6F7EC,stroke:#4ADE80,color:#1E293B,stroke-width:1.5px
    classDef direct fill:#E0F2FE,stroke:#38BDF8,color:#1E293B,stroke-width:1.5px
    classDef gpu fill:#FDE8EC,stroke:#F472B6,color:#1E293B,stroke-width:1.5px
    classDef cpu fill:#FEF3C7,stroke:#F59E0B,color:#1E293B,stroke-width:1.5px
    classDef out fill:#ECFDF5,stroke:#34D399,color:#1E293B,stroke-width:1.5px
    style T1 fill:#F8FAFF,stroke:#93C5FD,color:#1E293B,stroke-width:1.5px
    style T2 fill:#FFF7FA,stroke:#F9A8D4,color:#1E293B,stroke-width:1.5px
```

## Operating Modes

`pf` adapts loop depth per packed document segment via a risk-targeted calibrated
exit gate and FFD active-segment VRAM compaction. In `ultra` (`k=0`), single
requests run directly on Apple Neural Engine (`W=64/128/256`, `~5 W`) while
batches (`nw >= 32`) use concurrent Direct ANE (`B=16`) + Metal GPU (`B=128`)
work-stealing; `turbo`/`fast`/`strict`/`deep` execute on Metal GPU. Choose the
accuracy/speed point with `--screen-mode`:

| Mode | Budget | 5-Suite Strict F1 | 5-Suite Relax F1 | Char Leak | HTTP p50 / p99 | Mean 5-Suite tok/s | Best For |
|---|---|---:|---:|---:|---:|---:|---|
| **`ultra`** | `k=0` (Direct ANE + Metal) | `89.5%` | `92.6%` | `5.4%` | **`0.54` / `1.86 ms`** | **`1,829k tok/s`** (`3.00M` on 47.7K) | Sub-ms edge guardrails & multi-million tok/s log pipelines |
| **`turbo`** | `k=1` | `92.1%` | `94.8%` | **`3.1%`** | `2.29` / `6.14 ms` | **`569k tok/s`** | High-volume real-time APIs & streaming guardrails |
| **`fast`** | `k=0→2` | **`92.6%`** | **`95.1%`** | `3.2%` | `3.60` / `8.40 ms` | **`401k tok/s`** | Best speed-accuracy balance (`92.4%` Prec, `0.34%` over-mask) |
| **`strict`** | `k=1→4` | `92.5%` | `95.0%` | `3.2%` | `2.19` / `8.83 ms` | `359k tok/s` | Default compliance mode (`92.3%` Prec, `0.35%` over-mask) |
| **`deep`** | `k=1→8` | `92.5%` | `95.0%` | **`3.1%`** | `1.74` / `9.72 ms` | `253k tok/s` | Maximum-depth contextual disambiguation & long documents |

Add `--judge-url http://127.0.0.1:8787/v1/decisions` to enable **Tier-3
Adjudication**, routing uncertain spans to an external OpenAI-compatible
Decision API (such as NVIDIA Nemotron 3.5 Decision 8B).

## Benchmarks (Apple M4 Max)

### Eight-Benchmark Strictly Unseen Evaluation (67,157 Documents)

Measured end-to-end on the native `./pf` binary (`--screen-mode strict`, default) across **67,157 strictly unseen documents** (verified `0.00%` exact NFKC SHA-256 hash, repository/entity-group, verbatim gold-secret, and 32-permutation 32-bit MinHash LSH `J >= 0.80` overlap against the `1,274,607`-doc training corpus), compared against `openai/privacy-filter` (04/26, `1.4B-A51M` MoE, 3.0 GB):

| Unseen Benchmark (Docs) | `ultra` (`k=0`) | `turbo` (`k=1`) | `fast` (`k=0→2`) | **`strict` (`k=1→4`, 95% CI)** | `deep` (`k=1→8`) | `openai/privacy-filter` | `strict` Relax / Leak | Speed (`ultra` / `strict` vs OpenAI C/SME2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ai4privacy-300k** (1.5K) | `87.7%` | **`92.3%`** | `92.2%` | **`92.3%`** `(91.3–93.1)` | **`92.3%`** | `83.9%` | `96.1%` / `2.4%` | `1,782k` / `373k` vs `19k` |
| **Nemotron-PII-EN** (1.5K) | `94.7%` | `97.4%` | `97.4%` | **`97.5%`** `(97.1–97.9)` | **`97.5%`** | `71.3%` | `98.5%` / `0.7%` | `2,082k` / `381k` vs `110k` |
| **Nemotron-PII-JP** (1K) | `96.7%` | **`99.3%`** | **`99.3%`** | **`99.3%`** `(99.0–99.5)` | **`99.3%`** | `36.8%` | `99.9%` / `0.0%` | `1,972k` / `454k` vs `54k` |
| **Gretel-Finance** (1K) | `73.7%` | `78.4%` | **`78.9%`** | **`78.9%`** `(77.1–80.6)` | **`78.9%`** | `45.3%` | `85.2%` / `12.9%` | `1,935k` / `224k` vs `57k` |
| **Secrets+Clean** (1.5K) | `94.6%` | `93.3%` | **`95.1%`** | `94.8%` `(93.4–96.2)` | `94.6%` | `36.3%` | `95.5%` / `0.0%` | `1,375k` / `364k` vs `76k` |
| **PII-Masking-300k** 6-lang (47.7K) | `83.6%` | `86.6%` | **`86.7%`** | **`86.7%`** `(86.5–87.0)` | **`86.7%`** | `85.4%` | `91.3%` / `2.3%` | `3,000k` / `341k` vs `60k` |
| **CredData-35** repos (4.2K) | `42.3%` | **`57.1%`** | `55.9%` | `55.2%` `(52.3–58.2)` | `55.1%` | `56.7%` | `62.5%` / `45.2%` | `2,574k` / `264k` vs `56k` |
| **SPY Zero-Shot** (8.7K) | `51.3%` | **`54.2%`** | `54.0%` | `53.9%` `(53.6–54.1)` | `53.9%` | `40.6%` | `55.5%` / `16.1%` | `2,667k` / `166k` vs `65k` |
| **Macro (5 Frozen Suites)** | `89.5%` | `92.1%` | **`92.6%`** | `92.5%` | `92.5%` | `54.7%` | `95.0%` / `3.2%` | **`1,829k` / `359k`** vs `63k` |
| **Macro (All 8 Unseen)** | `78.0%` | `82.3%` | **`82.4%`** | `82.3%` | `82.3%` | `57.0%` | `85.6%` / `10.0%` | **`2,173k` / `321k`** vs `62k` |

- **Contextual secrets & feature transfer (`Secrets+Clean`):** **`100.0%`** byte-mask coverage (`>= 50%` byte overlap; `99.6%` exact typed `secret` span recall in `fast`/`strict`/`deep`) across all three slices — `351/351` verifier-covered prefixes, `285/285` prefix-free verifier-blind passwords, and `114/114` zero-shot `s_det[3]` transfer providers (`SG.`, `npm_`, absent from training text) with `0.00%` character leak and `5.1–5.2%` clean-doc FPR (vs `31.5%` for OpenAI PF).
- **OpenAI Model Card 6-language protocol (`PII-Masking-300k`, 47,728 docs):** `pf-Loop strict` beats `openai/privacy-filter` on **all 6 languages** (`EN 97.0%`, `DE 96.9%`, `FR 97.1%`, `ES 97.2%`, `IT 96.3%`, `NL 95.8%` — overall **`96.7%` Typed / `97.3%` Binary** vs `93.8%` / `94.7%`), while `turbo` matches `96.6%` Typed in **`8.7 s`** (`674k tok/s`) and `ultra` runs all 47,728 docs in **`2.1 s`** (`3.00M tok/s`).
- **Matched PyTorch MPS FP16 Fairness (5-suite macro):** Isolating architecture from native Metal/ANE engineering, `pf-Loop` runs at **`548.5k tok/s` (`k=0`, `89.4%`)**, **`224.3k tok/s` (`k=1`, `92.2%`)**, and **`116.1k tok/s` (`strict`, `92.6%`)** in PyTorch MPS FP16 vs **`14.1k tok/s` (`54.7%`)** for `openai/privacy-filter` (`8.2×–38.9×` pure architectural speedup; `5.7×–29.0×` inside the same native C/SME2/Metal binary).

### End-to-End HTTP `/redact` Tail Latency (`pf-Loop fast`)

Live localhost HTTP `/redact` latency including JSON parsing, `o200k_base`
tokenization (`218M tok/s` C engine), ANE/sparse-Metal cascade, and JSON
serialization:

| Prompt Length | `C=1` p50 / p99 | `C=8` p50 / p99 | `C=64` p50 / p99 (Throughput) |
|---|---:|---:|---:|
| **`50` tokens** | **`0.72 ms`** / `2.65 ms` | `4.86 ms` / `7.91 ms` | `33.1 ms` / `74.9 ms` (`86.8k tok/s` peak) |
| **`500` tokens** | **`3.91 ms`** / `12.30 ms` | `14.99 ms` / `31.71 ms` | `126.8 ms` / `132.4 ms` (`254.0k tok/s`) |
| **`4,000` tokens** | **`35.83 ms`** / `36.50 ms` | `283.7 ms` / `291.5 ms` | `754.5 ms` / `1,122.6 ms` (**`284.7k tok/s`**) |

See [docs/benchmarks.md](docs/benchmarks.md) for the full 6-competitor
benchmark suite (Presidio, Piiranha-v1, Horizon, GLiNER, GLiNER2, OpenAI
privacy-filter), per-category recall & character leak tables, raw engine
rooflines, and legacy `openai/privacy-filter` 1.5B MoE comparisons.

## Quick Start (HTTP Server & Reverse Proxy — Recommended Default)

### 1. One-Command Build & Model Setup

`make setup` builds `./pf` and on Apple Silicon automatically downloads the
standalone prebuilt `pf-Loop` model from
[alexandernicholson/pf-loop](https://huggingface.co/alexandernicholson/pf-loop) (uses `hf` if
installed, or pure `curl` with zero Python dependencies):

```sh
make setup
```

*(Non-Apple-Silicon / Linux hosts automatically download `openai/privacy-filter`
and run on portable SIMD CPU + POSIX HTTP/1.1 reverse proxy.)*

### 2. Run the HTTP/1.1 Server, Decision API, or Reversible LLM Proxy

```sh
./pf --serve 8080 --rules rules.json --audit-log audit.jsonl
```

```sh
# 1. Drop-in Reversible OpenAI / Anthropic Reverse Proxy (text + tool calls + SSE streaming!)
#    Pass X-PF-Session-Id to keep <PRIVATE_PERSON_1> consistent across multi-turn chats & tool calls.
OPENAI_BASE_URL=http://127.0.0.1:8080/v1
ANTHROPIC_BASE_URL=http://127.0.0.1:8080

# 2. OpenAI-compatible Decision / Guardrail API (batched input[], policies, block_categories)
curl -s localhost:8080/v1/decisions -d '{
  "input": ["Normal tech question", "My API key is sk-proj-9aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2u"],
  "policy": "redact", "block_categories": ["secret"], "include_redacted": true}'

# 3. Session-Sticky Reversible Vault Redaction + Re-hydration
curl -s -H "X-PF-Session-Id: chat-42" "localhost:8080/redact?vault=1" \
  -d '{"text":"Email Maya Chen at maya.chen@gmail.com"}'
# -> {"text":"Email <PRIVATE_PERSON_1> at <PRIVATE_EMAIL_1>","vault":{"<PRIVATE_PERSON_1>":"Maya Chen","<PRIVATE_EMAIL_1>":"maya.chen@gmail.com"}}
curl -s -H "X-PF-Session-Id: chat-42" localhost:8080/rehydrate \
  -d '{"text":"Sent to <PRIVATE_PERSON_1> (<PRIVATE_EMAIL_1>)."}'
# -> {"text":"Sent to Maya Chen (maya.chen@gmail.com)."}

# 4. Optional Tier-3 Conformal Judge (adjudicates only uncertain spans via POST /v1/decisions)
./pf --serve 8080 --screen-mode strict \
  --judge-url http://127.0.0.1:8787/v1/decisions --judge-model nemotron-3.5-decision-8b
```

| Endpoint | Behavior |
|---|---|
| `POST /redact` | Masks `"text"` / `"texts[*]"` (add `?vault=1` or `"vault":true` for indexed placeholders + `"vault"` map; add `X-PF-Session-Id` for multi-turn consistency) |
| `POST /redact/openai` | Masks `messages[*].content` (string or `parts[].text`) and `tool_calls[*].function.arguments` (supports `?vault=1` & `X-PF-Session-Id`) |
| `POST /redact/anthropic` | Masks `system` / `system[*].text`, `messages[*].content`, `tool_result` content, and `tool_use` `input` fields (supports `?vault=1` & `X-PF-Session-Id`) |
| `POST /rehydrate` | Restores indexed `<PRIVATE_*_N>` placeholders using a `"vault"` map or `X-PF-Session-Id` session store in O(N) C |
| `POST /v1/moderations` | OpenAI Moderations-compatible batch endpoint (`input: string \| string[]` → `flagged`, `categories`, `category_scores`) |
| `POST /v1/decisions` | Guardrail Decision API (`decision: allow\|redact\|block`, `tier: cache\|ane-loop\|ane\|moe`, `block_categories`, optional `include_redacted` / `include_spans`) |
| `POST /v1/chat/completions` | Transparent reversible OpenAI reverse proxy (redacts messages & tool arguments, forwards to `--upstream`, re-hydrates JSON & token-split SSE text + `tool_calls` arguments in real time!) |
| `POST /v1/messages` | Transparent reversible Anthropic reverse proxy (redacts messages & `tool_use`/`tool_result`, forwards to `--upstream`, re-hydrates JSON & token-split SSE `text` + `partial_json` in real time!) |
| `GET /metrics` | Prometheus `text/plain; version=0.0.4` counters & gauges (`pf_requests_total`, `pf_tokens_total`, `pf_seg_cache_hits_total`, `pf_session_vaults_active`, etc.) |
| `GET /health`, `GET /stats` | Health check and live JSON counters (`forwards`, `seg_cache_hits`, `cancelled`, `timed_out`, `decisions`, `session_vaults`) |

All HTTP routes support **exact 128-bit `SegCache`** (`--no-seg-cache` to disable),
**deterministic `--rules rules.json`** allowlists/denylists, **zero-PII `--audit-log`**,
**cooperative client-disconnect cancellation**, and **`X-Request-Timeout-Ms`**
deadline eviction (`408 Request Timeout`).

### 3. Quick CLI Example

```sh
$ ./pf "Call Maya Chen at +1 (415) 555-0124 or maya@example.com"
Call <PRIVATE_PERSON> at <PRIVATE_PHONE> or <PRIVATE_EMAIL>
```

Batch-redact newline-delimited files (`--lines`), emit JSON byte-offset spans
(`-j`), or emit indexed reversible vault JSON (`--vault`):

```sh
./pf --lines -f corpus.txt > redacted.txt
./pf -j "Email maya@example.com"
./pf --vault "Tell Maya Chen to email maya@example.com"
```

## Common Flags

```text
./pf --serve 8080          # start HTTP/1.1 server, Decision API & reverse proxy
./pf --screen-mode M       # pf-Loop mode: strict (default) | ultra | turbo | fast | deep
./pf --no-hetero           # run 100% on Direct ANE (~5 W, no GPU co-execution)
./pf --judge-url URL       # optional Tier-3 Decision API endpoint for uncertain spans
./pf --judge-model NAME    # model name for --judge-url (default nemotron-3.5-decision-8b)
./pf --workers 64          # bounded HTTP worker pool size (default 64; paired with kqueue on macOS)
./pf --upstream URL        # custom upstream base URL for /v1/chat/completions & /v1/messages
./pf --rules rules.json    # deterministic regex/literal allowlist & custom denylist rules
./pf --session-ttl 1800    # X-PF-Session-Id vault TTL in seconds (default 1800)
./pf --audit-log audit.log # zero-PII JSONL audit log (counts, categories, tier, latency — never raw text)
./pf --lines -f file       # packed batch mode (one document per line; add --seg-cache to dedup)
./pf -j "text"             # JSONL output with byte offsets
./pf --vault "text"        # indexed placeholders (<PRIVATE_PERSON_1>) + JSON vault map
./pf --stats               # print ANE + Metal GPU timing breakdown on stderr
```

## Documentation

- [docs/paper/pf-loop.pdf](docs/paper/pf-loop.pdf) — Seven-page technical paper covering architecture, anti-collapse loop training, segment early-exit with FFD Metal compaction, 8-benchmark evaluation, competitor Pareto analysis, and OpenAI Model Card token-level benchmarks.
- [docs/architecture.md](docs/architecture.md) — `pf-Loop` GatedAttn + Canon + Delta-AttnRes + 8-head Byte-Polynomial Engram + `s_det[8]` + FFD active-segment VRAM compaction + `W=64/128/256` sub-ms Direct ANE `k=0` + Native Metal FP16 Tensor-Core adaptive depth (`k=1..8`) + `33×33` CRF + optional `SpanDecisionRefiner`, `kqueue` reactor, `SegCache`, session-sticky vaults, tool-call SSE proxy, and rules engine.
- [docs/benchmarks.md](docs/benchmarks.md) — Full 8-benchmark unseen evaluation, 6-competitor comparison, per-category recall/char-leak tables, HTTP tail latency, raw engine rooflines, and `openai/privacy-filter` 1.5B MoE comparisons.
- [docs/training.md](docs/training.md) — 1.27M-doc 4-bucket corpus & 0.00% leakage audit, progressive-depth anti-collapse training, `k=8` deep tail + File-Scope context + ArtRL rewrites, risk-targeted exit calibration, and dual Metal/Direct-ANE export.
- [docs/tuning.md](docs/tuning.md) — Complete CLI/env reference, `--rules` schema, portability builds, and legacy `openai/privacy-filter` options.

Categories: `account_number`, `private_address`, `private_date`,
`private_email`, `private_person`, `private_phone`, `private_url`, `secret`.

## License

- **Code:** GNU Affero General Public License v3.0 only ([LICENSE](LICENSE) — `AGPL-3.0-only`).
- **Pretrained `pf-Loop` Weights:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ([LICENSE-WEIGHTS](LICENSE-WEIGHTS) — `CC-BY-NC-SA-4.0`).
- **Commercial Licensing:** Commercial licenses are available directly from **Alexander Nicholson** — see [COMMERCIAL.md](COMMERCIAL.md).

# Training `pf-Loop` (and Legacy ANE Cascade)

Prebuilt standalone `pf-Loop` weights (`254.8 MB` full package including 4
precompiled Direct-ANE `k=0` `.mlmodelc` plans, tokenizer assets, and lookup
tables; `234.9 MB` neural weights) are staged for Apple Silicon distribution and
downloaded automatically by `make setup`.

For full architectural, anti-collapse, and 8-benchmark evaluation details, see
the technical paper at [docs/paper/pf-loop.pdf](paper/pf-loop.pdf).

## Training `pf-Loop` from Scratch

The full reproducible pipeline lives in `train/`:

1. **Freeze 8 unseen evaluation benchmarks (`train/build_gold_eval.py`, `train/build_eval_extra.py`):**
   - **5 frozen gold suites (6,500 docs, 22,384 spans):** `ai4privacy/pii-masking-300k` (`validation`, 1,500 docs), `nvidia/Nemotron-PII` (`test`, 1,500 docs), `nvidia/Nemotron-PII-Japan` (1,000 docs strictly reserved), `gretelai/synthetic_pii_finance_multilingual` (`test`, 1,000 docs), and synthetic code/DevOps secrets + 750 hard clean decoys (`1,500` docs, including `SG.`/`npm_` providers absent from training text).
   - **3 extended out-of-distribution & OpenAI Model Card suites (60,657 docs):** `Samsung/CredData` (35 strictly held-out Apache-2.0 repositories, `4,241` chunks), full 6-language `ai4privacy/pii-masking-300k` (`47,728` docs: EN, DE, FR, ES, IT, NL), and zero-shot `SPY` legal/medical (`8,688` docs).
2. **4-bucket 1.27M-doc corpus & zero-leakage guard (`train/audit_1m_leakage.py`):**
   Curates `1,274,607` documents aligned to 8 canonical classes (harmonized open permissive PII + verified clean negatives + multi-domain active-learning docs + blind-verified ArtRL adversarial rewrites & File-Scope counterfactuals). Enforces **0.00% exact NFKC SHA-256 hash, repository/entity-group, verbatim gold-secret, and 32-permutation 32-bit MinHash LSH (`J >= 0.80`) overlap** across all 8 unseen evaluation suites and calibration splits, and purges `SG.`/`npm_` strings from training text while retaining them in `s_det[3]` to evaluate zero-shot feature transfer.
3. **Stage 1 — Progressive-depth anti-collapse pretraining (`train/train_pf_loop_v2.py`):**
   Trains `PfLoopV2TrainModel` (`C=384`, `FF=1024`, `6×64` Qwen element-wise GatedAttn, 2 shared blocks, non-dilated Canon-A/B/C/D, Loop-1 Value Residuals, Factored EngramGate, Delta-AttnRes, `5.52M` core / `1.59M` `k=0` active, `33×33` BIOES CRF for `k >= 1` on boundary-repaired packed segments) for 3 epochs (`1.35M` windows, `345M` tokens) across `k ∈ {0, 1, 2, 4}` with Engram LR `<= 2.0e-4`, zero weight decay on Engram/RMSNorm/biases/scalars, and all four zero-runtime-cost anti-collapse objectives.
4. **Stage 2 — Deep tail `k=8`, file-scope context & ArtRL (`train/train_pf_loop_v2.py`):**
   Trains 2 epochs (`700k` dense compiled windows, `179M` tokens, matching native Metal segment execution) adding an `18%` deep-tail sample (`k ∈ {6, 8}`), File-Scope cross-window headers, and blind-verified ArtRL adversarial rewrites.
5. **Stage 3 — `SpanDecisionRefiner`, risk-targeted exit calibration & dual Metal/Direct-ANE export (`train/train_refiner_v2.py`, `train/export_pf_loop_v2.py`):**
   Trains the `0.26M` `SpanDecisionRefiner` (calibrated to pass-through unless `--judge-url` is enabled), calibrates risk-targeted per-mode early-exit cutoffs on 6,041 disjoint calibration documents (`alpha ∈ {0.025, 0.015, 0.010}` with safety clamps), folds embeddings into `emb.f16`, quantizes Engram rows to INT8 (`engram.q8`), and exports `core.f16` (`PFN2`, `11.03 MB` FP16) + 4 Direct-ANE `k=0` `.mlmodelc` plans (`W ∈ {64,128,256}`, `B ∈ {1,16}`).
6. **Full 8-benchmark, matched MPS fairness & latency verification (`train/eval_all_benchmarks.py`, `train/eval_competitors.py`, `train/eval_mps_fairness.py`):**
   Verifies Direct-ANE `k=0` parity (`prob_MAE = 1.94e-5`), fixed-depth Metal vs. PyTorch parity (`<= 0.02 pp` macro Strict F1 across `k >= 1`), all 8 unseen benchmarks, matched PyTorch MPS FP16 fairness, and single-doc HTTP p50/p95/p99 tail latency.

---

## Legacy 1.5B MoE ANE Screener Distillation

Prebuilt legacy screener weights are published at
[`ctrltokyo/privacy-filter-ane-engram`](https://huggingface.co/ctrltokyo/privacy-filter-ane-engram):

```sh
hf download ctrltokyo/privacy-filter-ane-engram --local-dir model --exclude README.md
```

To retrain or customize the ANE cascade on your own domain, offline distillation
runs on PyTorch MPS + `coremltools` inside a git-ignored `train/.venv` (the
C/Objective-C `pf` runtime has zero Python or CoreML runtime dependencies).

## Environment Setup

```sh
uv venv --python python3.11 train/.venv
uv pip install --python train/.venv/bin/python \
  torch numpy safetensors coremltools datasets huggingface_hub
```

## 1. Build & Teacher-Label the Distillation Corpus

`./pf --dump-teacher` saves compact binary shards containing exact 33-class
Viterbi BIOES tags plus 9-channel continuous teacher probabilities (`p_any` +
8 category probabilities) at ~95–115k tok/s on Metal+SME2:

```sh
train/.venv/bin/python train/build_corpus.py
train/.venv/bin/python train/build_corpus_v2.py

./pf --no-screen --lines --stats --dump-teacher train/data/train_r1.bin  -f train/data/train_r1.txt
./pf --no-screen --lines --stats --dump-teacher train/data/train_v2a.bin -f train/data/train_v2a.txt
./pf --no-screen --lines --stats --dump-teacher train/data/train_v2b.bin -f train/data/train_v2b.txt
./pf --no-screen --lines --stats --dump-teacher train/data/mine_pool.bin -f train/data/mine_pool.txt
./pf --no-screen --lines --stats --dump-teacher train/data/calib.bin     -f train/data/calib.txt
./pf --no-screen --lines --stats --dump-teacher train/data/test.bin      -f train/data/test.txt
```

Generate the 60,000 counterfactual hard-boundary documents (`ArtDistill` shards
covering public-vs-private names, real secrets vs hashes/UUIDs/placeholders,
multi-clause addresses, and dense multi-entity tickets/logs/JSON):

```sh
PYTHONPATH=train train/.venv/bin/python -u train/build_artdistill_v35.py
PYTHONPATH=train train/.venv/bin/python -u train/build_artdistill_v4.py
```

## 2. Distill, Calibrate & Export the ANE Cascade

The training pipeline distills the 4-layer `ALiBi-CCAA` + 8-head Token &
Byte-Polynomial Engram backbone on `train_r1 + train_v2a + train_v2b +
artdistill_*` (48M tokens total, using active easy-window pruning), trains the
multi-scale FP16-safe Decoupled Feeling-of-Knowing (FoK) 34th channel on
strictly unseen `mine_pool.bin`, calibrates `ultra` / `strict` / `fast` /
`turbo` thresholds on `calib.bin`, evaluates strictly out-of-sample on
`test.bin`, and compiles clean FP16 `.mlmodelc` graphs for `B=1` and `B=16`:

```sh
# 1. Base Engram backbone (~42 min on M4 Max MPS)
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v3.py
# 2. Counterfactual fine-tune + initial FoK warm-start (~10 min)
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v35.py
# 3. 4L-CCAA + 8-head Byte-Polynomial Engram distillation (~22 min)
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v4.py
# 4. Multi-scale FP16-safe Decoupled FoK calibration & FP16 B=1/B=16 export (~3 min)
PYTHONPATH=train train/.venv/bin/python -u train/upgrade_fok.py
```

Move the exported runtime assets into `model/`:

- `pf_screener_b1.mlmodelc`, `pf_screener_b16.mlmodelc` (~4.6 MiB each, FP16 MIL graphs)
- `pf_screener_emb.f16` (98 MiB, folded teacher embedding + 24-dim orthographic prior)
- `pf_screener_engram.q8` (66 MiB, lossless per-row INT8 + FP16-scale 8-head table)
- `pf_screener_canon.u32` (3.1 MiB, packed canonical ID + byte prefix/suffix + shape tables)
- `pf_screener.json` (model metadata + calibrated conformal thresholds)

## Verification & Research Scripts

- `train/verify_v3_parity.py` — PyTorch FP32 vs CoreML FP16 logit & argmax parity check.
- `train/eval_v3_deferral_scores.py` — Deferral score comparison (`min_margin`, union-bound risk, entropy, Mondrian risk).
- `train/bench_v4_archs.py` & `train/bench_direct_ane.m` — Direct `_ANEClient` microbenchmarks.
- `train/probe_nestone.py` — Intermediate-layer early-exit probe on `pf`'s 8-layer 1.5B MoE.

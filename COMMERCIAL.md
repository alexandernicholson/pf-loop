# Licensing & Commercial Use (`pf-Loop`)

`pf-Loop` is dual-licensed by **Alexander Nicholson** to support open academic
research and community experimentation while funding continued development
through commercial licensing.

## 1. Source Code — GNU AGPLv3 (`LICENSE`)

All `pf-Loop` source code in this repository (including the native C,
Objective-C, Metal, and Apple Neural Engine runtime, training/calibration
pipelines, and evaluation scripts) is licensed under the **GNU Affero General
Public License v3.0 only (`AGPL-3.0-only`)** — see [LICENSE](LICENSE).

Under `AGPL-3.0-only`, if you modify the software or offer it over a network
(for example as an API, SaaS guardrail, proxy, or internal enterprise service),
you must make the complete corresponding source code of the integrated service
available under `AGPL-3.0-only`.

*(Note: The legacy `openai/privacy-filter` runner in
`alexandernicholson/pf` remains under its original `Apache-2.0` license.)*

## 2. Pretrained Model Weights — CC BY-NC-SA 4.0 (`LICENSE-WEIGHTS`)

The pretrained `pf-Loop` model weights (including `core.f16`, `emb.f16`,
`engram.q8`, `crf33.bin`, `span_refiner.bin`, and compiled `.mlmodelc` ANE
plans) are licensed under **Creative Commons Attribution-NonCommercial-ShareAlike
4.0 International (`CC-BY-NC-SA-4.0`)** — see [LICENSE-WEIGHTS](LICENSE-WEIGHTS).

- **Permitted without fee:** Academic research, personal experimentation,
  benchmarking, non-commercial redistribution, and non-commercial fine-tuning
  or adaptation with attribution to **Alexander Nicholson** (`pf-Loop`, 2026)
  under the same `CC-BY-NC-SA-4.0` license (ShareAlike).
- **Not permitted without a commercial license:** Any commercial or production
  deployment (including internal enterprise deployment), commercial SaaS/API
  hosting, or using the weights (or fine-tuned/distilled derivatives) in any
  commercial or revenue-generating service.

## 3. Commercial Licenses

If you want to use `pf-Loop` code or pretrained weights in a commercial product,
internal enterprise pipeline, or proprietary service without `AGPL-3.0-only` or
`CC-BY-NC-SA-4.0` restrictions, commercial licenses are available directly from
**Alexander Nicholson** (including proprietary deployment rights for code and
weights, fine-tuning rights, and optional custom domain calibration).

To request a commercial license, open a private inquiry via GitHub
(`@alexandernicholson`) or contact the author directly.

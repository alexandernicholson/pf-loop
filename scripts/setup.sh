#!/usr/bin/env bash
# scripts/setup.sh — Build ./pf and fetch pretrained pf-Loop weights (Apple Silicon)
# or legacy OpenAI Privacy Filter weights (Linux / non-ANE hosts).
# Works with zero Python dependencies (uses hf CLI if available, else pure curl).
set -euo pipefail

MODEL_DIR="${PF_MODEL:-model}"
HF_LOOP_REPO="${PF_LOOP_REPO:-alexandernicholson/pf-loop}"
HF_BASE_REPO="${PF_BASE_REPO:-openai/privacy-filter}"
TIKTOKEN_URL="https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
SKIP_BUILD=0
LEGACY_15B=0

for arg in "$@"; do
    case "$arg" in
        --model-dir=*) MODEL_DIR="${arg#*=}" ;;
        --no-build)    SKIP_BUILD=1 ;;
        --legacy-15b)  LEGACY_15B=1 ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--model-dir=DIR] [--no-build] [--legacy-15b]

Builds ./pf and downloads the default model:
  - Apple Silicon (macOS arm64): standalone 254.8 MB pf-Loop package ($HF_LOOP_REPO)
  - Linux / non-ANE hosts (or --legacy-15b): openai/privacy-filter (1.4B-A51M MoE)
EOF
            exit 0
            ;;
    esac
done

download_file() {
    local url="$1" dst="$2"
    if [ -s "$dst" ]; then
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    echo "  -> Downloading $(basename "$dst")..."
    curl -fL --retry 3 --progress-bar "$url" -o "$dst.tmp"
    mv "$dst.tmp" "$dst"
}

echo "==> [1/3] Checking build..."
if [ "$SKIP_BUILD" -eq 0 ] && [ -f Makefile ]; then
    make -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
fi

mkdir -p "$MODEL_DIR"
OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$LEGACY_15B" -eq 0 ] && [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    LOOP_DIR="$MODEL_DIR/pf_loop"
    echo "==> [2/3] Fetching standalone pf-Loop ANE+Metal package ($HF_LOOP_REPO -> $LOOP_DIR, ~255 MB)..."
    if [ ! -s "$LOOP_DIR/pf_loop_v2.json" ] || [ ! -s "$LOOP_DIR/emb.f16" ] || [ ! -s "$LOOP_DIR/core.f16" ] || [ ! -d "$LOOP_DIR/pf_loop_v2_k0_w64_b1.mlmodelc" ]; then
        if command -v hf >/dev/null 2>&1; then
            hf download "$HF_LOOP_REPO" --local-dir "$LOOP_DIR" --exclude "README.md"
        else
            LOOP_FILES=(
                "pf_loop_v2.json" "o200k_base.tiktoken" "emb.f16" "engram.q8" "core.f16"
                "canon.u32" "pref3.u32" "suff3.u32" "shape.u32"
                "crf33.bin" "span_refiner.bin"
                "pf_loop_v2_k0_w64_b1.mlmodelc/metadata.json" "pf_loop_v2_k0_w64_b1.mlmodelc/model.mil"
                "pf_loop_v2_k0_w64_b1.mlmodelc/coremldata.bin" "pf_loop_v2_k0_w64_b1.mlmodelc/analytics/coremldata.bin"
                "pf_loop_v2_k0_w64_b1.mlmodelc/weights/weight.bin"
                "pf_loop_v2_k0_w128_b1.mlmodelc/metadata.json" "pf_loop_v2_k0_w128_b1.mlmodelc/model.mil"
                "pf_loop_v2_k0_w128_b1.mlmodelc/coremldata.bin" "pf_loop_v2_k0_w128_b1.mlmodelc/analytics/coremldata.bin"
                "pf_loop_v2_k0_w128_b1.mlmodelc/weights/weight.bin"
                "pf_loop_v2_k0_w256_b1.mlmodelc/metadata.json" "pf_loop_v2_k0_w256_b1.mlmodelc/model.mil"
                "pf_loop_v2_k0_w256_b1.mlmodelc/coremldata.bin" "pf_loop_v2_k0_w256_b1.mlmodelc/analytics/coremldata.bin"
                "pf_loop_v2_k0_w256_b1.mlmodelc/weights/weight.bin"
                "pf_loop_v2_k0_w256_b16.mlmodelc/metadata.json" "pf_loop_v2_k0_w256_b16.mlmodelc/model.mil"
                "pf_loop_v2_k0_w256_b16.mlmodelc/coremldata.bin" "pf_loop_v2_k0_w256_b16.mlmodelc/analytics/coremldata.bin"
                "pf_loop_v2_k0_w256_b16.mlmodelc/weights/weight.bin"
            )
            for f in "${LOOP_FILES[@]}"; do
                download_file "https://huggingface.co/$HF_LOOP_REPO/resolve/main/$f" "$LOOP_DIR/$f"
            done
        fi
    else
        echo "  -> pf-Loop assets already present in $LOOP_DIR"
    fi
    if [ -s "$LOOP_DIR/o200k_base.tiktoken" ] && [ ! -s "$MODEL_DIR/o200k_base.tiktoken" ]; then
        cp "$LOOP_DIR/o200k_base.tiktoken" "$MODEL_DIR/o200k_base.tiktoken"
    fi
else
    echo "==> [2/3] Fetching OpenAI Privacy Filter weights ($HF_BASE_REPO -> $MODEL_DIR)..."
    if [ ! -s "$MODEL_DIR/config.json" ] || [ ! -s "$MODEL_DIR/model.safetensors" ]; then
        if command -v hf >/dev/null 2>&1; then
            hf download "$HF_BASE_REPO" original/config.json original/model.safetensors --local-dir "$MODEL_DIR"
            [ -f "$MODEL_DIR/original/config.json" ] && mv -f "$MODEL_DIR/original/config.json" "$MODEL_DIR/config.json"
            [ -f "$MODEL_DIR/original/model.safetensors" ] && mv -f "$MODEL_DIR/original/model.safetensors" "$MODEL_DIR/model.safetensors"
            rmdir "$MODEL_DIR/original" 2>/dev/null || true
        else
            download_file "https://huggingface.co/$HF_BASE_REPO/resolve/main/original/config.json" "$MODEL_DIR/config.json"
            download_file "https://huggingface.co/$HF_BASE_REPO/resolve/main/original/model.safetensors" "$MODEL_DIR/model.safetensors"
        fi
    fi
    download_file "$TIKTOKEN_URL" "$MODEL_DIR/o200k_base.tiktoken"
fi

echo "==> [3/3] Running smoke test..."
PF_BIN="./pf"
if [ -x "$PF_BIN" ]; then
    OUT="$("$PF_BIN" --model "$MODEL_DIR" "Call Maya Chen at +1 (415) 892-3410 or maya.chen@gmail.com")"
    echo "  -> Output: $OUT"
fi

echo ""
echo "Ready! Start the HTTP server / OpenAI & Anthropic reverse proxy:"
echo "  $PF_BIN --model $MODEL_DIR --serve 8080"

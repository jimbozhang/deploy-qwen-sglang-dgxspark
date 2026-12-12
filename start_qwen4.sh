#!/bin/bash
# Start sglang with Qwen4-35B-A3B NVFP4 and DFlash2 speculative decoding.
# Target model: RadixArk/Qwen4-35B-A3B-NVFP4 (hybrid attention MoE, multimodal).
# Draft model:  RadixArk/Qwen4-35B-A3B-Dflash2 (BF16, block size 8).
# Image:        lmsysorg/sglang:qwen4 (sglang day-0 build, arm64 available).
#
# Qwen4Tokenizer renders through its native Python encoder and ignores
# --chat-template, so Claude Code compatibility is patched into a copy of
# that encoder (patch_qwen4_encoder.sh) and overlaid onto the model mount.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_ROOT="$HOME/pretrained"
CACHE_DIR="$HOME/.cache/qwen4/sglang"
TARGET_DIR="$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-NVFP4"
DRAFT_DIR="$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2"

for d in "$TARGET_DIR" "$DRAFT_DIR"; do
  if [ ! -d "$d" ]; then
    echo "Error: Model directory not found: $d"
    echo "Download it first:"
    echo "  huggingface-cli download RadixArk/$(basename "$d") --local-dir $d"
    exit 1
  fi
done

# Patch the compat chat template for Claude Code (effort levels +
# tool_reference blocks). The main model directory has no top-level
# chat_template.jinja; Qwen4 ships it under tokenizer-compat/.
mkdir -p "$CACHE_DIR" "$HOME/.cache/qwen4/hf"
PATCHED_TEMPLATE="$CACHE_DIR/chat_template_patched.jinja"
bash "$SCRIPT_DIR/patch_qwen4_chat_template.sh" \
  "$TARGET_DIR/tokenizer-compat/chat_template.jinja" \
  "$PATCHED_TEMPLATE"

# Qwen4Tokenizer renders through its native Python encoder and ignores
# --chat-template, so the Jinja patch above cannot handle Claude Code's
# tool_reference blocks. Patch the encoder and overlay it onto the
# read-only model mount.
PATCHED_ENCODER="$CACHE_DIR/encoding_qwen4_patched.py"
bash "$SCRIPT_DIR/patch_qwen4_encoder.sh" \
  "$TARGET_DIR/encoding_qwen4.py" \
  "$PATCHED_ENCODER"

docker run -d --name qwen4-sglang \
  --gpus all --ipc=host --shm-size=32g \
  -p 8000:8000 \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e HF_HUB_DISABLE_XET=1 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HOME=/root/.cache/huggingface \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -v "$MODEL_ROOT:/models:ro" \
  -v "$PATCHED_ENCODER:/models/RadixArk/Qwen4-35B-A3B-NVFP4/encoding_qwen4.py:ro" \
  -v "$HOME/.cache/qwen4/hf:/root/.cache/huggingface" \
  -v "$CACHE_DIR:/cache" \
  lmsysorg/sglang:qwen4 \
  python3 -m sglang.launch_server \
    --trust-remote-code \
    --model-path /models/RadixArk/Qwen4-35B-A3B-NVFP4 \
    --chat-template /cache/chat_template_patched.jinja \
    --served-model-name qwen-local \
    --tp-size 1 \
    --host 0.0.0.0 --port 8000 \
    --context-length 262144 \
    --kv-cache-dtype fp8_e4m3 \
    --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --mamba-ssm-dtype bfloat16 \
    --mamba-radix-cache-strategy extra_buffer \
    --no-ple-offload-embedding \
    --mem-fraction-static 0.65 \
    --chunked-prefill-size 8192 \
    --cuda-graph-backend-prefill disabled \
    --cuda-graph-max-bs-decode 8 \
    --disable-flashinfer-autotune \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /models/RadixArk/Qwen4-35B-A3B-Dflash2 \
    --speculative-dflash-block-size 8 \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-use-block-verification \
    --max-running-requests 6 \
    --allow-auto-truncate \
    --enable-metrics

echo "Following logs (Ctrl+C to stop, container keeps running)..."
docker logs -f qwen4-sglang

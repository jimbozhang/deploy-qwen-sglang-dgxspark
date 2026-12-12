# Deploy Qwen on DGX Spark

Serve Qwen3.5/Qwen4 models via [sglang](https://github.com/sgl-project/sglang) and use them as the Claude Code backend.

| Model | Script | Quantization | Speculative Decoding |
|---|---|---|---|
| [RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) | `start_qwen38.sh` | NVFP4 + FP8 | [DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) |
| [DavidAU Qwen3.8-27B-TURBO-Fable-...-Heretic](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU) | `start_qwen38_heretic.sh` | NVFP4 + vision tower (from the original BF16 checkpoint) | None |
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `start_qwen4.sh` | NVFP4 experts + FP8 PLE (multimodal) | [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

## 1. Download Models

```bash
export MODEL_ROOT=~/pretrained

pip install huggingface_hub

# Base model
huggingface-cli download RadixArk/Qwen3.8-27B-NVFP4 \
  --local-dir $MODEL_ROOT/RadixArk/Qwen3.8-27B-NVFP4

# DFlash2 draft model
huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 \
  --local-dir $MODEL_ROOT/z-lab/Qwen3.8-27B-DFlash2

# Heretic model — by DavidAU, NVFP4 quantized by Solstice-AI (text-only)
huggingface-cli download Solstice-AI/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU-NVFP4 \
  --local-dir $MODEL_ROOT/Solstice-AI/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU-NVFP4

# Heretic vision source — full BF16 original (contains the vision tower)
huggingface-cli download DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU \
  --local-dir $MODEL_ROOT/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU

# Qwen4-35B-A3B — NVFP4 target and its DFlash2 draft
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir $MODEL_ROOT/RadixArk/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir $MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2

# If huggingface.co is blocked, use the mirror:
#   export HF_ENDPOINT=https://hf-mirror.com
```

The Heretic NVFP4 quant dropped the vision tower. `setup_qwen38_heretic_vl.sh`
builds a vision-enabled overlay under `models/heretic-735-882-vl/` (gitignored)
by extracting the 333 `model.visual.*` tensors from the original checkpoint and
symlinking the read-only NVFP4 text weights.

```bash
./setup_qwen38_heretic_vl.sh
```

## 2. Pull Docker Images

```bash
# Qwen3.8 models
docker pull lmsysorg/sglang:dev-qwen38-27b-dflash2

# Qwen4 models (day-0 image, arm64 included)
docker pull lmsysorg/sglang:qwen4
```

## 3. Start the Server

```bash
# Option A: Qwen3.8 RadixArk + DFlash2 (default, fastest)
./start_qwen38.sh

# Option B: Qwen3.8 DavidAU Heretic (uncensored, vision-enabled, no DFlash2)
./start_qwen38_heretic.sh

# Option C: Qwen4 RadixArk + DFlash2
./start_qwen4.sh
```

Only one server can bind port 8000 at a time; stop the running one first.

Every start script serves the same model name, `qwen-local`, so the Claude
Code configuration below stays unchanged when you switch between Qwen3.8 and
Qwen4. Qwen4Tokenizer renders through its native Python encoder and ignores
`--chat-template`, and that encoder rejects the `tool_reference` blocks Claude
Code sends after ToolSearch. `start_qwen4.sh` therefore patches a copy of the
encoder (`patch_qwen4_encoder.sh`) and overlays it onto the model directory to
drop those blocks; the referenced tool schemas are already rendered in the
`<tools>` block. Effort levels are normalized by sglang's Qwen4 request
handling (`medium` → `high`, `max` → `xhigh`). The `tokenizer-compat/` Jinja
template is still patched by `patch_qwen4_chat_template.sh` and passed as
`--chat-template`, but the native tokenizer path does not consume it.
Qwen4 launch flags follow the sglang cookbook for
DGX Spark (GB10): PLE stays on the GPU (`--no-ple-offload-embedding`),
`--mem-fraction-static 0.65`, FP8 KV cache, and DFlash2 with a BF16 draft KV
cache. The 262144 context length leaves headroom on the 128 GB unified pool;
raise it only if you watch memory closely.

Wait until the log shows `The server is fired up and ready to roll!`, then verify:

```bash
curl http://localhost:8000/v1/models
```

## 4. Configure Claude Code

Add the following to your Claude Code settings file (`~/.claude/settings.json`
on Linux/macOS, `%USERPROFILE%\.claude\settings.json` on Windows). All models
are served under the same name, `qwen-local`.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://<server's lan ip>:8000",
    "ANTHROPIC_API_KEY": "sk-local-no-key-needed",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen-local",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen-local",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen-local",
    "CLAUDE_CODE_SUBAGENT_MODEL": "qwen-local",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "120000",
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "130000",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1"
  },
  "skipWebFetchPreflight": true,
  "permissions": {
    "allow": [
      "Agent",
      "Bash",
      "Edit",
      "PowerShell",
      "WebFetch",
      "Write"
    ],
    "defaultMode": "auto"
  },
  "model": "qwen-local",
  "skipDangerousModePermissionPrompt": true,
  "autoCompactEnabled": true
}
```

`CLAUDE_CODE_USE_POWERSHELL_TOOL` is only needed on Windows clients; drop it on Linux/macOS.

### Why the permissions are so permissive

`permissions.allow` pre-approves every tool this setup uses (`Bash`, `Edit`,
`Write`, `Agent`, ...), `defaultMode: auto` keeps sessions in auto mode, and
`skipDangerousModePermissionPrompt` suppresses the warning prompt. Together
they amount to unrestricted shell and file access. This is not a safe default;
use it only with a local, trusted model and a trusted working directory.

The reason is latency. In auto mode, a tool call that is not pre-approved
requires a permission decision, and that decision is another model round trip.
Against a local backend the extra round trip adds seconds to every tool call
and can time out on long-context sessions, leaving the session stalled or the
tool call dropped. Pre-approving the tool set removes that round trip and lets
tool calls run immediately. If you do not hit these timeouts, narrow
`permissions.allow` to the tools you actually need and drop
`skipDangerousModePermissionPrompt`.

The server itself binds `0.0.0.0:8000` without authentication, so anything on
the LAN can use it. Keep it on a trusted network, or change `--host 0.0.0.0`
to `--host 127.0.0.1` in the start scripts if only local access is needed.

## 5. Stop the Server

```bash
# Stop every container this project may have started
./stop.sh

# Stop a specific container
./stop.sh qwen38-sglang
./stop.sh qwen4-sglang
```

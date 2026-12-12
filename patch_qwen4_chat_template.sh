#!/bin/bash
# Patch the Qwen4 compatibility chat template (tokenizer-compat/) for use
# behind Claude Code.
#
# 1. Map Claude Code's effort levels onto Qwen4's effort levels
#    (xhigh/high/low/off): 'max' -> 'xhigh', 'medium' -> 'high'.
# 2. Ignore tool_reference content blocks instead of raising. Claude Code
#    emits these when ToolSearch loads a deferred tool. The referenced
#    schemas are already rendered in the <tools> block, so dropping the
#    reference is safe.
#
# Usage: patch_qwen4_chat_template.sh <source_template> <destination_template>

set -e

SRC="$1"
DST="$2"

if [ -z "$SRC" ] || [ -z "$DST" ]; then
  echo "Usage: $0 <source_template> <destination_template>"
  exit 1
fi

mkdir -p "$(dirname "$DST")"
cp "$SRC" "$DST"

# Remap after reasoning_effort has been normalized to its default. The
# template only accepts xhigh/high/low/off; 'max' and 'medium' come from
# Claude Code. Templates without the anchor are left unchanged.
sed -i "/{%- set reasoning_effort = reasoning_effort | default(none) -%}/a\\
    {%- if reasoning_effort == 'max' -%}\\n        {%- set reasoning_effort = 'xhigh' -%}\\n    {%- elif reasoning_effort == 'medium' -%}\\n        {%- set reasoning_effort = 'high' -%}\\n    {%- endif -%}" "$DST"

# Claude Code sends tool_reference blocks inside tool_result content after a
# ToolSearch call. The template only understands text/image/video/audio parts
# and otherwise raises, which turns every later request in that session into
# a 500.
sed -i "s#raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.')#('' if item.get('type') == 'tool_reference' else raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.'))#" "$DST"

echo "Patched chat template: $DST"

#!/bin/bash
# Patch Qwen4's native Python chat encoder (encoding_qwen4.py) so it ignores
# Claude Code `tool_reference` content blocks instead of raising.
#
# Qwen4Tokenizer.apply_chat_template always goes through its native encoder and
# ignores tokenizer.chat_template, so --chat-template cannot handle these
# blocks. Claude Code emits tool_reference blocks in tool results after a
# ToolSearch call; the referenced schemas are already rendered in the <tools>
# block, so dropping the reference is safe.
#
# The model file uses CRLF line endings; the inserted branch keeps them.
#
# Usage: patch_qwen4_encoder.sh <source_encoder> <destination_encoder>

set -e

SRC="$1"
DST="$2"

if [ -z "$SRC" ] || [ -z "$DST" ]; then
  echo "Usage: $0 <source_encoder> <destination_encoder>"
  exit 1
fi

mkdir -p "$(dirname "$DST")"

# Replace the unknown-part else header with a tool_reference skip branch
# followed by the original else header. Exactly one match is expected.
if ! perl -0777 -pe '
    my $n = 0;
    s{^([ \t]*)else:  # unknown part -> stringify defensively as data(\r?\n)}{
        $n++;
        my ($indent, $nl) = ($1, $2);
        join("", map { "$indent$_$nl" } (
            "elif ptype == \"tool_reference\":",
            "    # Claude Code ToolSearch sends these; tool schemas are",
            "    # already rendered in the <tools> block.",
            "    continue",
        )) . $indent . "else:  # unknown part -> stringify defensively as data" . $nl;
    }gme;
    END { exit($n == 1 ? 0 : 3) }
' "$SRC" > "$DST"; then
  rm -f "$DST"
  echo "Error: expected exactly one patch anchor in $SRC" >&2
  exit 1
fi

if ! grep -q 'elif ptype == "tool_reference":' "$DST"; then
  rm -f "$DST"
  echo "Error: patched encoder failed verification" >&2
  exit 1
fi

echo "Patched Qwen4 encoder: $DST"

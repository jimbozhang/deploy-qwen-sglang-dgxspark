#!/bin/bash
# Stop and remove the sglang container(s) started by this project.
# Usage: ./stop.sh [container-name ...]
# Default: qwen38-sglang qwen4-sglang

if [ $# -gt 0 ]; then
  containers=("$@")
else
  containers=(qwen38-sglang qwen4-sglang)
fi

for name in "${containers[@]}"; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    docker stop "$name" >/dev/null && docker rm "$name" >/dev/null
    echo "Stopped and removed $name"
  else
    echo "No container named $name"
  fi
done

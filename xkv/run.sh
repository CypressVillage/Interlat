#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
src=${C2C_ROOT:-"$PWD/vendor/C2C-xkv"}
rev=5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf
if [[ $(git -C "$src" rev-parse HEAD) != "$rev" ]]; then
  echo "Expected thu-nics/C2C at $rev; see xkv/README.md" >&2
  exit 1
fi
export PYTHONPATH="$src:$PWD/vendor/kvloom-py312${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
exec uv run --no-project --python "${XKV_PYTHON:-$HOME/vllm-lab/.venv/bin/python}" python "$@"

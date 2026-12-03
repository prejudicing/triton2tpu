#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export UV_PROJECT_ENVIRONMENT="$project_root/.venv-cmodel"
export TPUC_ROOT="$UV_PROJECT_ENVIRONMENT/lib/python3.10/site-packages/tpu_mlir"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PATH="$TPUC_ROOT/bin:$PATH"
export PYTHONPATH="$TPUC_ROOT:$TPUC_ROOT/python:$TPUC_ROOT/lib"
# Prefer host glibc over the Ubuntu 22.04 copy bundled in the wheel.
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:$TPUC_ROOT/lib:$TPUC_ROOT/lib/third_party"

if (( $# == 0 )); then
    set -- python
fi
if [[ -f "$TPUC_ROOT/bin/$1" ]]; then
    set -- "$TPUC_ROOT/bin/$1" "${@:2}"
fi
exec uv run --project "$project_root/01-environment-validation/environments/cmodel" --locked "$@"

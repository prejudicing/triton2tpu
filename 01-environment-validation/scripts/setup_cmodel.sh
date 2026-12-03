#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export UV_PROJECT_ENVIRONMENT="$project_root/.venv-cmodel"
exec uv sync --project "$project_root/01-environment-validation/environments/cmodel" --locked

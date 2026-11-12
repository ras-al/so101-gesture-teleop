#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
exec "${SCRIPT_DIR}/.venv/bin/pytest" "$@"


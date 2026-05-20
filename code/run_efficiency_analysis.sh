#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
conda run -n songcw python analyze_efficiency.py --run-all --save-dir efficiency_reports "$@"

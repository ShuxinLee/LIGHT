#!/usr/bin/env bash
set -euo pipefail
: "${SUMO_HOME:?Set SUMO_HOME to the SUMO installation (typically /usr/share/sumo)}"
export PYTHONPATH="$SUMO_HOME/tools:$(cd "$(dirname "$0")/../src" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=42
python "$(dirname "$0")/preflight.py"

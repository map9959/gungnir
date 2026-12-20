#!/usr/bin/env bash
# Lean GPU job wrapper: exclusive flock + cgroup-scoped teardown + optional rocprofv3 counters.
# Usage:
#   scripts/run_gpu.sh [--timeout 300] [--profile OUT_DIR] -- COMMAND [ARGS...]
set -euo pipefail

LOCK_FILE="${GUNGNIR_GPU_LOCK:-/tmp/opencode/gungnir-gpu.lock}"
TIMEOUT_SEC=300
PROFILE_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --timeout) TIMEOUT_SEC="$2"; shift 2 ;;
        --profile) PROFILE_DIR="$2"; shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 [--timeout SEC] [--profile OUT_DIR] -- COMMAND [ARGS...]" >&2
    exit 2
fi

mkdir -p "$(dirname "$LOCK_FILE")"

run_cmd=("$@")
if [[ -n "$PROFILE_DIR" ]]; then
    mkdir -p "$PROFILE_DIR"
    run_cmd=(rocprofv3 --kernel-trace --stats -d "$PROFILE_DIR" -- "${run_cmd[@]}")
fi

if command -v systemd-run >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
    exec flock -n "$LOCK_FILE" \
        systemd-run --user --scope --quiet \
        -p "RuntimeMaxSec=${TIMEOUT_SEC}" \
        -p "TimeoutStopSec=15" \
        -- "${run_cmd[@]}"
else
    exec flock -n "$LOCK_FILE" \
        timeout -k 15 "${TIMEOUT_SEC}" "${run_cmd[@]}"
fi

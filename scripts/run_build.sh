#!/usr/bin/env bash
# Lean build job wrapper: single-lane build flock + cgroup-scoped teardown.
#
# Prevents concurrent multi-worktree builds from oversubscribing CPU/RAM or
# interfering with quiet-machine benchmarks (scripts/run_gpu.sh --bench / --profile).
# Never acquires GPU_LOCK, preserving the deadlock-free order GPU_LOCK -> BUILD_LOCK.
#
# Usage:
#   scripts/run_build.sh [--timeout SEC] [--wait SEC | --no-wait] -- COMMAND [ARGS...]
#   scripts/run_build.sh --status
set -euo pipefail

GPU_LOCK="${GUNGNIR_GPU_LOCK:-/tmp/opencode/gungnir-gpu.lock}"
BUILD_LOCK="${GUNGNIR_BUILD_LOCK:-/tmp/opencode/gungnir-build.lock}"
TIMEOUT_SEC=1800
WAIT_SEC="${GUNGNIR_LOCK_WAIT:-3600}"
NO_WAIT=0
SHOW_STATUS=0

usage() {
    cat >&2 <<EOF
Usage:
  $0 [--timeout SEC] [--wait SEC | --no-wait] -- COMMAND [ARGS...]
  $0 --status

Options:
  --timeout SEC  Runtime limit via systemd scope / timeout (default: ${TIMEOUT_SEC}s)
  --wait SEC     Seconds to wait for build lock before failing (default: ${WAIT_SEC}s)
  --no-wait      Fail immediately if the build lock is held
  --status       Print current GPU and build lock status and exit
EOF
}

format_holder() {
    local lock_file="$1"
    if [[ ! -s "$lock_file" ]]; then
        printf 'unknown holder'
        return
    fi
    local pid="" role="" started="" cwd="" cmd=""
    while IFS='=' read -r k v; do
        case "$k" in
            pid) pid="$v" ;;
            role) role="$v" ;;
            started) started="$v" ;;
            cwd) cwd="$v" ;;
            cmd) cmd="$v" ;;
        esac
    done < "$lock_file"
    printf 'pid=%s role=%s started=%s cwd=%s cmd=%s' \
        "${pid:-?}" "${role:-?}" "${started:-?}" "${cwd:-?}" "${cmd:-?}"
}

print_lock_status() {
    local name="$1"
    local lock_file="$2"
    if [[ ! -e "$lock_file" ]]; then
        printf '%-6s free (%s)\n' "${name}:" "$lock_file"
        return
    fi
    if (
        exec 7<>"$lock_file"
        flock -x -n 7
    ) 2>/dev/null; then
        printf '%-6s free (%s)\n' "${name}:" "$lock_file"
    else
        printf '%-6s held (%s)\n' "${name}:" "$(format_holder "$lock_file")"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --timeout)
            [[ $# -ge 2 ]] || { echo "Error: --timeout requires a value" >&2; exit 2; }
            TIMEOUT_SEC="$2"; shift 2 ;;
        --wait)
            [[ $# -ge 2 ]] || { echo "Error: --wait requires a value" >&2; exit 2; }
            WAIT_SEC="$2"; NO_WAIT=0; shift 2 ;;
        --no-wait)
            NO_WAIT=1; shift ;;
        --status)
            SHOW_STATUS=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        --)
            shift; break ;;
        *)
            break ;;
    esac
done

if [[ "$SHOW_STATUS" -eq 1 ]]; then
    print_lock_status "gpu" "$GPU_LOCK"
    print_lock_status "build" "$BUILD_LOCK"
    exit 0
fi

if [[ $# -eq 0 ]]; then
    usage
    exit 2
fi

mkdir -p "$(dirname "$BUILD_LOCK")"
run_cmd=("$@")

exec 8<>"$BUILD_LOCK"
if ! flock -x -n 8; then
    if [[ "$NO_WAIT" -eq 1 || "$WAIT_SEC" -le 0 ]]; then
        echo "[run_build] build lock is busy ($(format_holder "$BUILD_LOCK"))" >&2
        exit 1
    fi
    echo "[run_build] waiting up to ${WAIT_SEC}s for build lock ($(format_holder "$BUILD_LOCK"))" >&2
    if ! flock -x -w "$WAIT_SEC" 8; then
        echo "[run_build] timed out waiting for build lock ($(format_holder "$BUILD_LOCK"))" >&2
        exit 1
    fi
fi

printf 'pid=%s\nrole=build\nstarted=%s\ncwd=%s\ncmd=%s\n' \
    "$$" "$(date -Iseconds)" "$PWD" "${run_cmd[*]}" > "$BUILD_LOCK"

if command -v systemd-run >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
    # Leave shell expressions in bash -c arguments for the child shell.
    scope_args=()
    if systemd-run --expand-environment=no --help >/dev/null 2>&1; then
        scope_args+=(--expand-environment=no)
    fi
    exec systemd-run --user --scope --quiet "${scope_args[@]}" \
        -p "RuntimeMaxSec=${TIMEOUT_SEC}" \
        -p "TimeoutStopSec=15" \
        -- "${run_cmd[@]}"
else
    exec timeout -k 15 "${TIMEOUT_SEC}" "${run_cmd[@]}"
fi

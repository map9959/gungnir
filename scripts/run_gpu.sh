#!/usr/bin/env bash
# Lean GPU job wrapper: blocking flock + optional quiet-machine build lock +
# cgroup-scoped teardown + optional rocprofv3 counters.
#
# Lock ordering (deadlock-free): GPU_LOCK -> BUILD_LOCK.
#   - Default mode:        acquires GPU_LOCK (waits up to --wait SEC).
#   - --bench/--exclusive: acquires GPU_LOCK, then BUILD_LOCK (no concurrent builds
#                          competing for the 100W APU PPT or LPDDR5X bus).
#   - --profile OUT_DIR:   implies --exclusive and wraps command with rocprofv3.
#
# Usage:
#   scripts/run_gpu.sh [--timeout SEC] [--wait SEC | --no-wait] \
#                      [--bench | --exclusive] [--profile OUT_DIR] -- COMMAND [ARGS...]
#   scripts/run_gpu.sh --status
set -euo pipefail

GPU_LOCK="${GUNGNIR_GPU_LOCK:-/tmp/opencode/gungnir-gpu.lock}"
BUILD_LOCK="${GUNGNIR_BUILD_LOCK:-/tmp/opencode/gungnir-build.lock}"
TIMEOUT_SEC=300
WAIT_SEC="${GUNGNIR_LOCK_WAIT:-3600}"
NO_WAIT=0
EXCLUSIVE_BUILD=0
PROFILE_DIR=""
PMC=""
SHOW_STATUS=0

usage() {
    cat >&2 <<EOF
Usage:
  $0 [--timeout SEC] [--wait SEC | --no-wait] [--bench | --exclusive] [--profile OUT_DIR] -- COMMAND [ARGS...]
  $0 --status

Options:
  --timeout SEC      Runtime limit via systemd scope / timeout (default: ${TIMEOUT_SEC}s)
  --wait SEC         Seconds to wait for lock(s) before failing (default: ${WAIT_SEC}s)
  --no-wait          Fail immediately if a required lock is held
  --bench            Quiet-machine mode: also acquire build lock (alias: --exclusive)
  --exclusive        Alias for --bench
  --profile OUT_DIR  Wrap command with rocprofv3 --kernel-trace --stats (implies --exclusive)
  --pmc NAME[,NAME]  Collect a compatible counter set in one pass (requires --profile)
  --status           Print current GPU and build lock status and exit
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
        --bench|--exclusive)
            EXCLUSIVE_BUILD=1; shift ;;
        --profile)
            [[ $# -ge 2 && -n "$2" ]] || { echo "Error: --profile requires a directory" >&2; exit 2; }
            PROFILE_DIR="$2"; EXCLUSIVE_BUILD=1; shift 2 ;;
        --pmc)
            [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] ||
                { echo "Error: --pmc requires comma-separated counter names" >&2; exit 2; }
            PMC="$2"; shift 2 ;;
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

mkdir -p "$(dirname "$GPU_LOCK")"
if [[ "$EXCLUSIVE_BUILD" -eq 1 ]]; then
    mkdir -p "$(dirname "$BUILD_LOCK")"
fi

run_cmd=("$@")
if [[ -n "$PMC" && -z "$PROFILE_DIR" ]]; then
    echo "Error: --pmc requires --profile" >&2
    exit 2
fi
if [[ -n "$PROFILE_DIR" ]]; then
    mkdir -p "$PROFILE_DIR"
    profiler=(rocprofv3 --kernel-trace --stats -d "$PROFILE_DIR")
    if [[ -n "$PMC" ]]; then
        profiler+=(--pmc "$PMC")
    fi
    run_cmd=("${profiler[@]}" -- "${run_cmd[@]}")
fi

ROLE="gpu"
if [[ -n "$PROFILE_DIR" ]]; then
    ROLE="profile"
elif [[ "$EXCLUSIVE_BUILD" -eq 1 ]]; then
    ROLE="bench"
fi

DEADLINE=$((SECONDS + WAIT_SEC))

acquire_lock() {
    local fd="$1"
    local label="$2"
    local lock_file="$3"

    if flock -x -n "$fd"; then
        return 0
    fi

    if [[ "$NO_WAIT" -eq 1 || "$WAIT_SEC" -le 0 ]]; then
        echo "[run_gpu] ${label} lock is busy ($(format_holder "$lock_file"))" >&2
        return 1
    fi

    local remaining=$((DEADLINE - SECONDS))
    if [[ "$remaining" -le 0 ]]; then
        echo "[run_gpu] timed out waiting for ${label} lock ($(format_holder "$lock_file"))" >&2
        return 1
    fi

    echo "[run_gpu] waiting up to ${remaining}s for ${label} lock ($(format_holder "$lock_file"))" >&2
    if ! flock -x -w "$remaining" "$fd"; then
        echo "[run_gpu] timed out waiting for ${label} lock ($(format_holder "$lock_file"))" >&2
        return 1
    fi
}

write_lock_info() {
    local lock_file="$1"
    printf 'pid=%s\nrole=%s\nstarted=%s\ncwd=%s\ncmd=%s\n' \
        "$$" "$ROLE" "$(date -Iseconds)" "$PWD" "${run_cmd[*]}" > "$lock_file"
}

# Acquire in strict global order: GPU_LOCK -> BUILD_LOCK.
exec 9<>"$GPU_LOCK"
acquire_lock 9 "GPU" "$GPU_LOCK"
write_lock_info "$GPU_LOCK"

if [[ "$EXCLUSIVE_BUILD" -eq 1 ]]; then
    exec 8<>"$BUILD_LOCK"
    acquire_lock 8 "build" "$BUILD_LOCK"
    write_lock_info "$BUILD_LOCK"
fi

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

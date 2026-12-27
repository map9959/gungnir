#!/bin/bash
# Run at repo root. FIRST and SECOND contain 1.json, 2.json, ... in request order.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 PANEL FIRST SECOND NEW_OUTPUT_DIR [subset]" >&2
    exit 2
fi
panel=$1 first=$2 second=$3 out=$4
suffix= count=200 writing=181
if [[ ${5:-} == subset ]]; then
    suffix=-subset count=20 writing=19
elif [[ $# -eq 5 ]]; then
    exit 2
fi
umask 077
mkdir "$out"
answer() {
    jq -ej '.choices[0].message.content |
        if type=="string" and (index("\u0000")==null) then ., "\u0000"
        else error("invalid answer") end' "$1"
}
for side in first second; do
    for ((i=1;i<=count;i++)); do
        f=${!side}/$i.json
        jq -ej '.choices[0].finish_reason |
            if .=="stop" or .=="length" then ., "\u0000"
            else error("invalid finish reason") end' "$f"
        answer "$f"
    done | "$panel" "--grade$suffix" >"$out/$side"
done
paste "$out/first" "$out/second" | "$panel" "--paired$suffix" >"$out/automatic"
for ((i=writing;i<=count;i++)); do
    answer "$first/$i.json"
    answer "$second/$i.json"
done | "$panel" "--blind$suffix" >"$out/review" 2>"$out/key"
cat "$out/automatic"

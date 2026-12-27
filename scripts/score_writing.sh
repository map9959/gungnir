#!/bin/bash
# After blind review: one line per item, ID LEFT RIGHT followed by rationale.
# Four binary digits: adherence, coherence, factual consistency, specificity.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 PANEL RESULTS RUBRIC [subset]" >&2
    exit 2
fi
mode=--paired
if [[ ${4:-} == subset ]]; then
    mode=--paired-subset
elif [[ $# -eq 4 ]]; then
    exit 2
fi
awk '
function fail() {print "Invalid review at " FILENAME ":" FNR > "/dev/stderr"; exit 1}
function pass(bits, stop) {
    return stop=="stop" && substr(bits,1,1)=="1" &&
           substr(bits,2,1)+substr(bits,3,1)+substr(bits,4,1)>=2
}
FILENAME==ARGV[1] {
    if (NF!=2 || $2!~/^[01]$/ || $1 in flip) fail()
    flip[$1]=$2
    next
}
FILENAME==ARGV[2] {
    if (NF<4 || !($1 in flip) || $1 in left ||
        $2!~/^[01][01][01][01]$/ || $3!~/^[01][01][01][01]$/) fail()
    left[$1]=$2
    right[$1]=$3
    next
}
{
    if (NF!=8 || $1!=$5) fail()
    if ($2=="writing") {
        if (!($1 in left) || $4!=-1 || $8!=-1) fail()
        $4=pass(flip[$1]?right[$1]:left[$1],$3)
        $8=pass(flip[$1]?left[$1]:right[$1],$7)
        delete flip[$1]
    }
    print
}
END {for (i in flip) exit 1}
' "$2/key" "$3" <(paste "$2/first" "$2/second") | "$1" "$mode"

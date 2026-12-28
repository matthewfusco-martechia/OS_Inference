#!/bin/bash
# Run one fixed pair from the registered independent sender study while the M5 queue owns this process.
# Launch through the shared lock. Never acquire it recursively or start a second reader.
set -euo pipefail
umask 077
ulimit -c 0
: "${OS_CORE_QUEUE:?}" "${OS_LOCAL_M5_QUEUE:?}" "${PYTHON:?}" "${TOKENIZER:?}" "${OSCILLA_MODEL_DIR:?}"
[[ "$OS_CORE_QUEUE" == 1 && "$OS_LOCAL_M5_QUEUE" == 1 && $# == 7 ]]
kind="$1"
folder="$2"
pin="$3"
idx="$4"
native="$5"
binary="$6"
fixtures="$7"
case "$kind" in
    warm|prefix|transition|boundaries|packed) script="Research/ProjectPathCheck/$kind.py" ;;
    *) exit 64 ;;
esac
[[ -f "$script" && "$idx" =~ ^(0|[1-9][0-9]{0,2})$ && $((idx%2)) == 0 ]]
"$PYTHON" -I -B -S - "$folder/plan.json" "$pin" "$idx" "$kind" <<'PY'
from hashlib import sha256
import json,sys
raw=open(sys.argv[1],"rb").read()
if sha256(raw).hexdigest()!=sys.argv[2]:
    raise SystemExit("changed sender plan")
p=json.loads(raw)
i=int(sys.argv[3])
kind=p.get("study")
if sys.argv[4]=="packed" and kind is None and p.get("profile")=="projection":
    kind="packed"
if kind!=sys.argv[4] or i+1>=len(p["commands"]) or len(p["commands"])%2:
    raise SystemExit("registration does not contain this pair")
PY
ready() {
    local state batt free gpu
    # The parent is the OS lock holder. Never run a pair via a bare user shell.
    /usr/sbin/lsof -t /private/tmp/oscilla-heavy-inference.lock 2>/dev/null | grep -x "$PPID" >/dev/null || return 1
    state=$(/usr/bin/pmset -g batt)
    [[ "$state" == *"AC Power"* ]] || return 1
    /usr/sbin/ioreg -rc AppleSmartBattery -d 1 | grep -E '"ExternalConnected" = Yes' >/dev/null || return 1
    batt=$(printf '%s\n' "$state" | awk -F '[%\t]' '/%/{gsub(/[^0-9]/,"",$2); print $2}')
    [[ "${batt:-0}" -ge "${OSCILLA_RESEARCH_MIN_CHARGE:-32}" ]] || return 1
    free=$(memory_pressure -Q | awk '/System-wide memory free/{sub(/%/,"",$NF);print $NF}')
    [[ "$free" -ge 32 ]] || return 1
    gpu=$(/usr/sbin/ioreg -r -c IOAccelerator -d 1 | grep -Eo '"Device Utilization %"=[0-9]+' | awk -F= '{if ($2>max) max=$2}END{if(NR)print max+0;else print 100}')
    [[ "$gpu" -le 15 ]] || return 1
    [[ $(df -k . | awk 'END {print $4}') -gt 10485760 ]] || return 1
    printf '%s pair index=%s gpu=%s memory_free=%s battery=%s\n' "$(date -u +%FT%TZ)" "$index" "$gpu" "$free" "$batt"
}
for index in "$idx" "$((idx+1))";do
    passed=0
    for ((j=0;j<12;j++));do
        if ready; then passed=1; break; fi
        sleep 2
    done
    # A partial pair stays incomplete if conditions change. Never retry a started command.
    [[ "$passed" == 1 ]] || { echo 'device changed or exclusive lock not owned' >&2; exit 69; }
    "$PYTHON" -I -B "$script" run "$folder" --tokenizer "$TOKENIZER" --model "$OSCILLA_MODEL_DIR" \
        --fixtures "$fixtures" --binary "$binary" --native "$native" --pin "$pin" --index "$index"
done

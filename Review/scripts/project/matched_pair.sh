#!/bin/bash
# A single pair inside the shared lock. Original runner checks inputs, history and measurements.
set -euo pipefail
umask 077
ulimit -c 0
: "${OS_CORE_QUEUE:?}" "${OS_LOCAL_M5_QUEUE:?}" "${PYTHON:?}" "${TOKENIZER:?}" "${OSCILLA_MODEL_DIR:?}"
[[ "$OS_CORE_QUEUE" == 1 && "$OS_LOCAL_M5_QUEUE" == 1 && $# -ge 5 ]]
kind=$1
folder=$2
pin=$3
idx=$4
shift 4
case "$kind" in
    fast) script=ProjectFastK32Check/fast.py ;;
    widths) script=ProjectNativeWidthCheck/width.py ;;
    history) script=ProjectMatchedHistory/matched.py ;;
    schema) script=ProjectSchemaStop/schema.py ;;
    crossed) script=ProjectSelective/panel_check.py ;;
    service) script=ProjectPathCheck/service.py ;;
    veto) script=ProjectPathCheck/veto.py ;;
    transfer) script=ProjectPrefixCheck/check.py ;;
    *) exit 64 ;;
esac
script="Research/$script"
[[ -f "$script" && "$idx" =~ ^(0|[1-9][0-9]?)$ && $((idx%2)) == 0 ]]
for arg in "$@"; do
    case "$arg" in
        --confirmation*|--index*|--pin*) exit 64 ;;
    esac
done
"$PYTHON" -I -B -S - "$folder/plan.json" "$pin" "$idx" "$kind" "$script" <<'PY'
from hashlib import sha256
from pathlib import Path
import json,sys
f,pin,idx,kind,script=sys.argv[1:]
raw=Path(f).read_bytes()
if sha256(raw).hexdigest()!=pin:
    raise SystemExit("different registration")
p=json.loads(raw)
i=int(idx)
if kind in ("service","veto"):
    if p.get("study")!=kind or p["profile"]!="screen" or len(p["commands"])!=16 or i!=0:
        raise SystemExit("different private chat screen or incomplete slot")
elif kind=="transfer":
    if (p.get("study")!="prefix-check" or p.get("profile")!="cross" or p.get("n")!=32704 or
        p.get("additional",{}).get("policy")!=sha256(Path(script).read_bytes()).hexdigest() or
        len(p["commands"])!=18 or len(p["arms"])!=18 or i not in range(6,18,2)):
        raise SystemExit("different shared-history screen or pair index")
    suffix=(i-6)//4
    orders=("SRRS","RSSR","SRRS")
    for j in (i,i+1):
        expected="stock" if orders[suffix][(j-6)%4]=="S" else "resident"
        if (p["arms"][j]!=expected or p["commands"][j]!=
              ["interactive",f"bcheck-{suffix}-{j:02}","decode","8" if suffix==1 else "1"]):
            raise SystemExit("changed prompt, trigger or arm")
else:
    if (p["runner"]!=sha256(Path(script).read_bytes()).hexdigest() or
        len(p["jobs"])!={"fast":16,"widths":16,"schema":8,"crossed":32,"history":8}[kind] or i+1>=len(p["jobs"])):
        raise SystemExit("different source or plan length")
    if kind=="crossed" and p.get("phase")!="diagnostic":
        raise SystemExit("diagnostics only")
    a,b=p["jobs"][i:i+2]
    if ((a["index"],b["index"])!=(i,i+1) or a["prompt_file_sha256"]!=b["prompt_file_sha256"]
        or a["n"]!=b["n"] or a["n"]!=32704):
        raise SystemExit("not a matched pair")
    if kind=="history" and (a.get("history_sha256")!=b.get("history_sha256") or
        not a.get("history_sha256") or {a.get("arm"),b.get("arm")}!={"g64","k32"}):
        raise SystemExit("different teacher inputs or profiles")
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
last=$((idx+1))
if [[ "$kind" == service || "$kind" == veto ]]; then
    # Keep all eight matched pairs within a single bounded slot.
    [[ "$idx" == 0 ]]
    last=15
fi
SECONDS=0
for (( index=idx;index<=last;index++ )); do
    passed=0
    for ((j=0;j<15;j++)); do
        if ready; then passed=1; break; fi
        sleep 2
    done
    [[ "$passed" == 1 ]] || { echo 'resource change before launch' >&2; exit 69; }
    if [[ ( "$kind" == service || "$kind" == veto ) && "$SECONDS" -ge 1020 ]]; then
        echo "Private service budget reached before $index" >&2
        # The parent treats 75 as a lock collision and retries the entire command.
        exit 70
    fi
    "$PYTHON" -I -B "$script" run "$folder" --pin "$pin" --index "$index" "$@"
done

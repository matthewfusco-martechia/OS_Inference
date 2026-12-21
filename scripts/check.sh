#!/usr/bin/env bash
# The one command that says whether this repo is healthy. Exit 0 means every step that ran passed.
#   scripts/check.sh           fast set (minutes): build, quick unit tests, same-output-as-MLX check
#   scripts/check.sh --full    also the slow unit tests (about 15 more minutes)
#   scripts/check.sh --strict  a step that could not run (no model) counts as a failure
# OSCILLA_MODEL_DIR is the 14B target. OSCILLA_4B_MODEL_DIR selects the original 4B reference.
# Older environments with OSCILLA_MODEL_DIR pointing at 4B may set OSCILLA_14B_MODEL_DIR.
set -uo pipefail
cd "$(dirname "$0")/.."
FULL=0; STRICT=0
for a in "$@"; do case "$a" in --full) FULL=1 ;; --strict) STRICT=1 ;; *) echo "unknown option $a" >&2; exit 64 ;; esac; done
LOG="$(mktemp -d)"; PASS=(); FAIL=(); NOTRUN=()
SLOW=(VerifyRowsGridTests LongDraftTests Integration58Tests SpecDecodeTests AttentionRowsTests)

step() { # name, command...
  local name="$1"; shift; local t0=$SECONDS
  if "$@" >"$LOG/$name.log" 2>&1; then PASS+=("$name"); echo "PASS    $name ($((SECONDS - t0)) s)"
  else FAIL+=("$name"); echo "FAIL    $name ($((SECONDS - t0)) s)"; tail -25 "$LOG/$name.log" | sed 's/^/        /'; fi
}

unit_tests() {
  if [ "$FULL" = 1 ]; then swift test; else
    local skip=(); for s in "${SLOW[@]}"; do skip+=(--skip "$s"); done
    swift test "${skip[@]}"
  fi
}

build_mac() { # mlx-swift's Metal library needs xcodebuild; SwiftPM alone cannot compile it
  (cd Apps/BaselineBench && xcodebuild build -scheme "$1" -destination 'platform=macOS' -configuration Release \
    -derivedDataPath .build/xcode -skipMacroValidation -skipPackagePluginValidation -quiet \
    'OTHER_SWIFT_FLAGS=$(inherited) -DOSCILLA_LM_F718469')
}

same_as_mlx() { # ours and MLX must write exactly the same tokens for the coding prompt
  local bin=Apps/BaselineBench/.build/xcode/Build/Products/Release/BaselineBench
  local ids=tests/fixtures/coding_prompt.qwen3.ids.json n
  n=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$ids") || return 1
  local common=(--model-dir "$regression" --prompt-ids-file "$ids" --prompt-len "$n" --gen-len 128 --prefill-step 2048)
  HF_HUB_OFFLINE=1 "$bin" "${common[@]}" --api iterator >"$LOG/mlx.json" || return 1
  HF_HUB_OFFLINE=1 OSCILLA_KV=in-place OSCILLA_MLX_WEIGHTS=alias OSCILLA_WEIGHTS_MAP=shared \
    "$bin" "${common[@]}" --api native --native-math mixed >"$LOG/ours.json" || return 1
  python3 -I - "$LOG/mlx.json" "$LOG/ours.json" <<'PY'
import json, sys
a, b = (json.load(open(p))["token_ids"] for p in sys.argv[1:3])
if a != b or len(a) != 128:
    d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    sys.exit(f"tokens differ: MLX wrote {len(a)}, ours {len(b)}, first difference at token {d}")
print("128 tokens identical")
PY
}

step build swift build
step unit-tests unit_tests
primary="${OSCILLA_MODEL_DIR:-}"
regression="${OSCILLA_4B_MODEL_DIR:-}"
target="${OSCILLA_14B_MODEL_DIR:-}"
if [ -f "$primary/config.json" ]; then
  if python3 -I -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["hidden_size"] != 2560)' "$primary/config.json"; then
    regression="$primary"
  else
    target="$primary"
  fi
fi

if [ -n "$target$regression" ]; then
  step build-bench build_mac BaselineBench
  step build-oscilla build_mac oscilla
fi
if [ -n "$regression" ] && [ -f "$regression/config.json" ]; then
  step same-as-mlx same_as_mlx
  step cpp-4b env OSCILLA_MODEL_DIR="$regression" python3 -I scripts/compare.py --quick --regression --output "$LOG/4b.json"
else
  NOTRUN+=(same-as-mlx cpp-4b); echo "NOT RUN 4B regression (set OSCILLA_4B_MODEL_DIR)"
fi
if [ -n "$target" ] && [ -f "$target/config.json" ]; then
  step cpp-14b env OSCILLA_MODEL_DIR="$target" python3 -I scripts/compare.py --quick --output "$LOG/14b.json"
else
  NOTRUN+=(cpp-14b); echo "NOT RUN 14B target (set OSCILLA_MODEL_DIR)"
fi

echo "check: ${#PASS[@]} passed, ${#FAIL[@]} failed, ${#NOTRUN[@]} not run   logs: $LOG"
[ "${#FAIL[@]}" -eq 0 ] || exit 1
[ "$STRICT" = 0 ] || [ "${#NOTRUN[@]}" -eq 0 ] || exit 1
exit 0

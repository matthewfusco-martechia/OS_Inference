#!/usr/bin/env bash
# The one command that says whether this repo is healthy. Exit 0 means every step that ran passed.
#   scripts/check.sh           fast set (minutes): build, quick unit tests, same-output-as-MLX check
#   scripts/check.sh --full    also the slow unit tests (about 15 more minutes)
#   scripts/check.sh --strict  a step that could not run (no model) counts as a failure
# The model check needs OSCILLA_MODEL_DIR to point at Qwen3-4B-Instruct-2507 4-bit (MLX format).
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

build_bench() { # mlx-swift's Metal library needs xcodebuild; SwiftPM alone cannot compile it
  (cd Apps/BaselineBench && xcodebuild build -scheme BaselineBench -destination 'platform=macOS' -configuration Release \
    -derivedDataPath .build/xcode -skipMacroValidation -skipPackagePluginValidation -quiet \
    'OTHER_SWIFT_FLAGS=$(inherited) -DOSCILLA_LM_F718469')
}

same_as_mlx() { # ours and MLX must write exactly the same tokens for the coding prompt
  local bin=Apps/BaselineBench/.build/xcode/Build/Products/Release/BaselineBench
  local ids=tests/fixtures/coding_prompt.qwen3.ids.json n
  n=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$ids") || return 1
  local common=(--model-dir "$OSCILLA_MODEL_DIR" --prompt-ids-file "$ids" --prompt-len "$n" --gen-len 128 --prefill-step 2048)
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
if [ -n "${OSCILLA_MODEL_DIR:-}" ] && [ -f "$OSCILLA_MODEL_DIR/config.json" ]; then
  step build-bench build_bench
  step same-as-mlx same_as_mlx
else
  NOTRUN+=(same-as-mlx); echo "NOT RUN same-as-mlx (set OSCILLA_MODEL_DIR to the model folder)"
fi
# Acceptance tests 1, 5 and 6 (docs/M1-acceptance.md) join this script when the code they test exists.

echo "check: ${#PASS[@]} passed, ${#FAIL[@]} failed, ${#NOTRUN[@]} not run   logs: $LOG"
[ "${#FAIL[@]}" -eq 0 ] || exit 1
[ "$STRICT" = 0 ] || [ "${#NOTRUN[@]}" -eq 0 ] || exit 1
exit 0

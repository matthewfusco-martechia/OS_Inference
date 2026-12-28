#!/bin/bash
# Offline checks only. Do not load the model, run inference or access Keychain.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
: "${TOKENIZER:?Set TOKENIZER to the registered tokenizer.json}"
: "${PYTHON:=python3}"
: "${MLX_LM_CHECKOUT:=Apps/BaselineBench/.build/xcode/SourcePackages/checkouts/mlx-swift-lm}"
core=Sources/OscillaEngine
out=.build/project/check
mkdir -p "$out"
flags=(-std=c++17 -Wall -Wextra -Werror -I "$core/include" -I "$core")
clang++ "${flags[@]}" "$core/Engine.cpp" "$core/ProjectPrefix.cpp" \
    tests/project/ProjectPrefixTests.cpp -o "$out/prefix"
"$out/prefix"
clang++ "${flags[@]}" "$core/ProjectBudget.cpp" tests/project/ProjectBudgetTests.cpp -o "$out/budget"
"$out/budget" >"$out/simulated.jsonl"
echo "PASS allocation tests and $(wc -l < "$out/simulated.jsonl" | tr -d ' ') simulated scenarios"
bash tests/project/check_safety.sh
"$PYTHON" -I -B -S scripts/project/registration_test.py
clang++ "${flags[@]}" -c "$core/ProjectBudget.cpp" -o "$out/planner.o"
plan_src=Apps/BaselineBench/Sources/OscillaSessionKit/ProjectPlan.swift
for scenario in Layer Scale; do
    define=OS_PROJECT_LAYER_CHAT
    if [[ "$scenario" = Scale ]]; then define=OS_PROJECT_SCALE; fi
    swiftc -swift-version 5 "-D$define" -import-objc-header "$core/include/OscillaProjectBudget.h" \
        "$plan_src" "tests/project/Project${scenario}Tests.swift" "$out/planner.o" -lc++ -o "$out/$scenario"
    "$out/$scenario"
done
swiftc -swift-version 5 -DOS_PROJECT_LAYER_CHAT -DOS_PROJECT_ARRIVALS \
    "$plan_src" tests/project/ProjectArrivalTests.swift -o "$out/arrival"
"$out/arrival"
bash scripts/project/archive_checks.sh serial >"$out/storage.json"
bash scripts/project/archive_checks.sh parallel >"$out/storage-parallel.json"
cmp "$out/storage.json" "$out/storage-parallel.json"
"$PYTHON" -I -B -S -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["passed"]==len(x["checks"]) and x["passed"]>=75; print("PASS",x["passed"],"offline storage checks")' "$out/storage.json"
"$PYTHON" -I -B -S tests/project/check_plans.py "$MLX_LM_CHECKOUT"
for suite in verify_test report_test chat_test hash_study_test layer_chat_test arrivals_test scale_test milestone_test \
             boundary_test boundary_run_test heldout_test pack_trial_test; do
    "$PYTHON" -I -B "scripts/project/$suite.py" --tokenizer "$TOKENIZER"
done
echo "PASS offline project checks. Hardware, identity entitlements and the Mac milestone remain separate."

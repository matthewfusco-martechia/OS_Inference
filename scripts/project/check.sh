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
bash scripts/project/archive_checks.sh serial >"$out/storage.json"
bash scripts/project/archive_checks.sh parallel >"$out/storage-parallel.json"
cmp "$out/storage.json" "$out/storage-parallel.json"
"$PYTHON" -I -B -S -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["passed"]==len(x["checks"]) and x["passed"]>=96; print("PASS",x["passed"],"offline storage checks")' "$out/storage.json"
"$PYTHON" -I -B -S tests/project/check_plans.py "$MLX_LM_CHECKOUT"
for suite in verify_test report_test chat_test hash_study_test; do
    "$PYTHON" -I -B "scripts/project/$suite.py" --tokenizer "$TOKENIZER"
done
"$PYTHON" -I -B scripts/project/milestone_test.py --tokenizer "$TOKENIZER"
echo "PASS offline project checks. Hardware, identity entitlements and the Mac milestone remain separate."

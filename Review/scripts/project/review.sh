#!/bin/bash
# Offline audit from this checkout. No weights, build tools, model server, or account.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
: "${TOKENIZER:?Set TOKENIZER to the pinned Qwen3 tokenizer.json}"
: "${PYTHON:=python3}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "$#" -gt 1 || ( "$#" == 1 && "$1" != "--tests" ) ]]; then
    echo "usage: bash scripts/project/review.sh [--tests]" >&2
    exit 64
fi
if [[ "$#" == 1 ]]; then
    echo "project/deletion_ledger"
    "$PYTHON" -I -B -S Research/ProjectDeletion/test_ledger.py
    echo "project/attention-replay"
    "$PYTHON" -I -B -S Research/ProjectAttentionReplay/test_replay.py
    echo "project/live-history"
    "$PYTHON" -I -B Research/ProjectEight/test_measure.py --tokenizer "$TOKENIZER"
    echo "project/lookahead"
    source_args=()
    if [[ -n "${LOOKAHEAD_PARENT:-}" ]]; then
        source_args=(--parent "$LOOKAHEAD_PARENT")
    elif [[ -d Research/RegisteredSources ]]; then
        source_args=(--parent "$PWD/Research/RegisteredSources")
    fi
    "$PYTHON" -I -B -S Research/ProjectLookahead/test_lookahead.py ${source_args[@]+"${source_args[@]}"}
    echo "project/adjacent"
    "$PYTHON" -I -B -S Research/ProjectAdjacent/test_adjacent.py ${source_args[@]+"${source_args[@]}"}
    echo "project/single-station"
    "$PYTHON" -I -B Research/ProjectRecall/recall_test.py --tokenizer "$TOKENIZER" \
        --wording docs/prefill/project-cycle/evidence/wording
    echo "project/square"
    "$PYTHON" -I -B -S Research/ProjectSquare/test_square.py --evidence docs/prefill/project-cycle/evidence
    echo "project/hardware-selection"
    "$PYTHON" -I -B -S Research/ProjectSelection/test_selection.py --repo .
    "$PYTHON" -I -B -S Research/ProjectSelection/selection.py --repo . | cmp - Research/ProjectSelection/report.json
    echo "project/stop-at-eos"
    "$PYTHON" -I -B Research/ProjectStopCheck/stop_test.py --tokenizer "$TOKENIZER"
    echo "project/allocator"
    "$PYTHON" -I -B Research/ProjectReclaim/reclaim_test.py --tokenizer "$TOKENIZER"
    echo "project/private-suffix"
    mix=docs/prefill/project-cycle/evidence/length-mix.json
    "$PYTHON" -I -B -S Research/ProjectPrefixPlan/test_compare.py "$mix"
    "$PYTHON" -I -B -S Research/ProjectPrefixPlan/compare.py "$mix" --verify Research/ProjectPrefixPlan/reference.json
    echo "project/quick"
    "$PYTHON" -I -B -S scripts/project/quick_check_test.py
    echo "project/standard-cli"
    "$PYTHON" -I -B Research/ProjectStockMac/milestone_test.py --tokenizer "$TOKENIZER"
    echo "project/attention-budget"
    "$PYTHON" -I -B -S Research/ProjectHistoryBudget/test_history.py
    "$PYTHON" -I -B -S Research/ProjectHistoryBudget/history.py | cmp - Research/ProjectHistoryBudget/report.json
    echo "project/anchor-identity"
    "$PYTHON" -I -B Research/ProjectAnchorCheck/anchor_test.py --tokenizer "$TOKENIZER"
    echo "project/ffn-budget"
    "$PYTHON" -I -B -S Research/ProjectBlockBudget/test_budget.py
    "$PYTHON" -I -B -S Research/ProjectBlockBudget/budget.py | cmp - Research/ProjectBlockBudget/report.json
    echo "project/label-pairs"
    "$PYTHON" -I -B Research/ProjectCrossover/crossover_test.py --tokenizer "$TOKENIZER"
    echo "project/ready-fixtures"
    "$PYTHON" -I -B Research/ProjectReady/test_ready.py --repo . --tokenizer "$TOKENIZER"
    echo "project/ready-audit"
    "$PYTHON" -I -B Research/ProjectReadyCheck/check_test.py --tokenizer "$TOKENIZER"
    echo "project/length-mix"
    "$PYTHON" -I -B -S Research/ProjectLengthMix/test_mix.py
    echo "project/positions"
    "$PYTHON" -I -B Research/ProjectPositions/positions_test.py --tokenizer "$TOKENIZER"
    echo "project/cache-groups"
    "$PYTHON" -I -B Research/ProjectG32Check/g32_test.py --tokenizer "$TOKENIZER"
    echo "project/vector-check"
    "$PYTHON" -I -B -S Research/ProjectVectorCheck/check_test.py --evidence-root docs/prefill/project-cycle/evidence
    echo "project/history_replay_test"
    "$PYTHON" -I -B scripts/project/history_replay_test.py --tokenizer "$TOKENIZER" \
        --evidence docs/prefill/project-cycle/evidence
    for suite in gpu hot panel residual tail throughput frag collective; do
        echo "first_read/project_${suite}_test"
        "$PYTHON" -I -B -S "scripts/first_read/project_${suite}_test.py"
    done
    for suite in scorecard cycle_crosscheck registration kv_quality grouped_decode decode_chat ios_build; do
        echo "project/${suite}_test"
        "$PYTHON" -I -B -S "scripts/project/${suite}_test.py"
    done
    for suite in verify report chat hash_study layer_chat arrivals scale milestone boundary boundary_run \
                 heldout ceiling pack_trial quality schedule_diagnostic study_exports; do
        echo "project/${suite}_test"
        "$PYTHON" -I -B "scripts/project/${suite}_test.py" --tokenizer "$TOKENIZER"
    done
fi
"$PYTHON" -I -B scripts/project/scorecard.py --tokenizer "$TOKENIZER"

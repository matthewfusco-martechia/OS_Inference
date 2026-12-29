#!/bin/bash
# Replay with a tokenizer, local research tree and standard Python tools. No inference.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
: "${TOKENIZER:?Set TOKENIZER to the local pinned Qwen3 tokenizer.json}"
: "${PYTHON:=python3}"
: "${1:?Pass the expected SHA-256 of the second catalog}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
pin=$1
shift
if [[ "$#" -gt 1 || ( "$#" == 1 && "$1" != "--tests" ) ]]; then
  echo "usage: bash scripts/project/second_review.sh CATALOG_HASH [--tests]" >&2
  exit 64
fi
L=Research/ProjectLiveCheck
R=Research/ProjectOutcomes
if [[ $# == 1 ]]; then
  swift=()
  stage=()
  producer=()
  counts=()
  timed_state=()
  short_rows=()
  controls=()
  early_parent=()
  layer_source=()
  restore_parent=()
  affine=()
  prefix_sources=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    : "${PB:?Set PB to the pinned private pbench source directory}"
    "$PYTHON" -I -B -S Research/ProjectChatHandoff/offline.py --base ../project-sender-fault
    "$PYTHON" -I -B -S Research/ProjectInterruptionBudget/test.py --base ../project-before-commit --native
    swift=(--swift)
    "$PYTHON" -I -B -S Research/ProjectBackendClocks/test_wire.py --source .
    "$PYTHON" -I -B -S Research/ProjectClockAccuracy/test_sender.py --source .
    "$PYTHON" -I -B -S Research/ProjectBackendClocks/check_types.py --source . --pbench "$PB"
    stage=(--stage)
    early_parent=(--parent ../project-quality2/.build/project/select-k32)
    restore_parent=(--parent ../project-admission)
    "$PYTHON" -I -B -S Research/ProjectRestoreFit/offline.py "${restore_parent[@]}"
    "$PYTHON" -I -B -S Research/ProjectRestoreBudget/budget.py --engine Sources/OscillaEngine >/dev/null
    "$PYTHON" -I -B -S Research/ProjectRestoreAdmission/check.py --readers ../project-admission ../project-warm-interactive |
        cmp - Research/ProjectRestoreAdmission/results.json
    producer=(--parent "$PB")
    counts=(--pbench "$PB")
    timed_state=(--sources "$PB")
    controls=(--g64 ../project-session/.build/project/g1/64 --k32 ../project-quality2/.build/project/select-k32 --pbench "$PB")
    affine=(--pbench "$PB" --mlx "$PWD/../qwen-prefill/.build/checkouts/mlx-swift")
    short_rows=(--native)
    prefix_sources=(--native "$PWD/../project-prefix-attention" --pbench "$PB")
    "$PYTHON" -I -B -S Research/ProjectSenderIsolation/check.py
    "$PYTHON" -I -B -S Research/ProjectCompatibleOrder/test_verify.py --engine .
    "$PYTHON" -I -B -S Research/ProjectCompatibleOrder/verify.py --engine . | cmp - Research/ProjectCompatibleOrder/verify.json
    "$PYTHON" -I -B -S Research/ProjectBackgroundProbe/test_probe.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectMixedIssue/test_probe.py --source "$PB/sourcem5attnl"
    "$PYTHON" -I -B -S Research/ProjectHistoryFragments/test_fragments.py --parent "$PB/sourcem5attnl"
    "$PYTHON" -I -B -S Research/ProjectInboxRetirement/test_check.py ../project-sender-device
    "$PYTHON" -I -B -S Research/ProjectInboxRetirement/check.py --run ../project-sender-device | cmp - Research/ProjectInboxRetirement/report.json
    "$PYTHON" -I -B -S Research/ProjectDistinctChat/test_stage.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectSharedKeys/test_stage.py --combined ../project-combined --native
    "$PYTHON" -I -B -S Research/ProjectSharedReceiver/test_stage.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectWarmKeys/test_stage.py
    "$PYTHON" -I -B -S Research/ProjectWarmKeys/stage.py
    "$PYTHON" -I -B -S Research/ProjectLateWarm/stage.py
    "$PYTHON" -I -B -S Research/ProjectSharedPacked/test_stage.py --combined ../project-combined --pbench "$PB"
    "$PYTHON" -I -B Research/ProjectWidthInventory/test_study.py --combined ../project-combined --tokenizer "$TOKENIZER"
    "$PYTHON" -I -B -S Research/ProjectTransferCancel/test_stage.py --base ../project-safe-transition
    "$PYTHON" -I -B -S Research/ProjectDecodeYield/test_stage.py --base ../project-before-commit --native
    "$PYTHON" -I -B -S Research/ProjectRetainedChat/test_retained.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectRetainedChat/fixture.py --combined ../project-combined |
        swift -swift-version 5 -package-name BaselineBench -module-cache-path "$PWD/.build/retained-module-cache" \
          -DOS_PROJECT_COMBINED -DOS_PROJECT_BACKGROUND_RELEASE -DOS_PROJECT_RETAINED_CHAT - |
        grep -x 'retained guard fixture passed'
    "$PYTHON" -I -B -S Research/ProjectBackgroundRelease/check.py --verify ../project-combined ../project-warm-interactive ../project-reliable-interactive | cmp - Research/ProjectBackgroundRelease/results.json
    "$PYTHON" -I -B -S Research/ProjectBackgroundRelease/typecheck.py --combined ../project-combined --xcode "${XCODE:?Provide pinned Xcode products}" | cmp - Research/ProjectBackgroundRelease/typecheck.json
    "$PYTHON" -I -B -S Research/ProjectLiveAdmission/test_reader.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectLiveAdmission/typecheck.py --combined ../project-combined --xcode "$XCODE" | cmp - Research/ProjectLiveAdmission/typecheck.json
    "$PYTHON" -I -B -S Research/ProjectPrefixDrain/check.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectPrefixDrain/typecheck.py --combined ../project-combined --xcode "$XCODE" | cmp - Research/ProjectPrefixDrain/typecheck.json
    "$PYTHON" -I -B -S Research/ProjectPrefixDevice/stage.py | cmp - Research/ProjectPrefixDevice/typecheck.json
    "$PYTHON" -I -B -S Research/ProjectPrefixJoint/stage.py | cmp - Research/ProjectPrefixJoint/typecheck.json
    "$PYTHON" -I -B -S Research/ProjectPrivateWitness/test_sources.py ../project-combined
    "$PYTHON" -I -B -S Research/ProjectPrefixBridge/typecheck.py --combined ../project-combined --xcode "$XCODE" | cmp - Research/ProjectPrefixBridge/typecheck.json
    "$PYTHON" -I -B -S Research/ProjectPrefixBridge/check.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectCreatorRollback/stage.py --combined ../project-combined
    "$PYTHON" -I -B -S Research/ProjectReceiverDrain/test_drain.py --combined ../project-combined
    layer_source=(--source ../qwen-prefill)
    "$PYTHON" -I -B -S Research/ProjectShuffleEngine/test_stage.py --native
    "$PYTHON" -I -B -S Research/ProjectMaxima/maxima.py --source "$PB/sourcem5attnl/M5AttentionNextSource.swift" >/dev/null
    "$PYTHON" -I -B -S Research/ProjectFollowUpReview/test_probe.py
    "$PYTHON" -I -B -S Research/ProjectStandardDecode/test_screen.py --engine "$PWD/../project-interactive-check"
    "$PYTHON" -I -B -S Research/ProjectCriticalPath/test_probe.py --engine "$PWD/../project-interactive-check"
    "$PYTHON" -I -B -S Research/ProjectShuffledMerge/test_screen.py --engine "$PWD/../project-interactive-check"
  fi
  for f in Research/ProjectPathCheck/test_pairs.py Research/ProjectPathCheck/test_prefix.py Research/ProjectAC/test_controls.py Research/ProjectAmdahl/test_budget.py \
           "$L"/check_*_test.py "$L"/test_windows.py "$R"/test_*.py;do
    case "$f" in */check_reliable_test.py|*/check_warm_test.py|*/check_boundaries_test.py) continue;; esac
    echo "$f"
    "$PYTHON" -I -B -S "$f"
  done
  for f in Research/Project{DeviceMatrix,Palette,DualStream}/test_probe.py;do
    echo "$f"
    "$PYTHON" -I -B -S "$f"
  done
  "$PYTHON" -I -B -S Research/ProjectProducers/test_probe.py ${producer[@]+"${producer[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPanelLocality/test_probe.py ${producer[@]+"${producer[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPromptOverlap/test_probe.py ${producer[@]+"${producer[@]}"}
  "$PYTHON" -I -B -S Research/ProjectWordDecode/test_probe.py ${producer[@]+"${producer[@]}"}
  "$PYTHON" -I -B -S Research/ProjectShortLogits/test_probe.py ${short_rows[@]+"${short_rows[@]}"}
  "$PYTHON" -I -B -S Research/ProjectShuffleRun/test_probe.py
  "$PYTHON" -I -B -S Research/ProjectStableScreen/test_step.py
  "$PYTHON" -I -B -S Research/ProjectStableScreen/test_release.py
  "$PYTHON" -I -B -S Research/ProjectCompatibleOrder/test_order.py
  "$PYTHON" -I -B Research/ProjectBackgroundCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectDistinctChatCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectDistinctChatCheck/test_chain.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectSharedKeys/test_ledger.py
  "$PYTHON" -I -B Research/ProjectSharedKeysCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectSharedKeysCheck/test_link.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectSharedReceiverCheck/test_study.py --tokenizer "$TOKENIZER"
  receivers=()
  choices=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    receivers=(--combined ../project-combined)
    choices=(--parent ../project-quality2/.build/project/select-k32)
  fi
  "$PYTHON" -I -B Research/ProjectLateReceiver/test_study.py --tokenizer "$TOKENIZER" ${receivers[@]+"${receivers[@]}"}
  "$PYTHON" -I -B -S Research/ProjectKeyRegions/test_regions.py ${receivers[@]+"${receivers[@]}"}
  "$PYTHON" -I -B -S Research/ProjectChoiceMargin/test_study.py ${choices[@]+"${choices[@]}"}
  "$PYTHON" -I -B Research/ProjectSharedPackedCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectTransferCancelCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectCorrectLatency/test_latency.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectOrderAttribution/test_review.py
  "$PYTHON" -I -B -S Research/ProjectLossIsolation/test_review.py
  "$PYTHON" -I -B Research/ProjectCrossHistory/test_study.py --tokenizer "$TOKENIZER" ${stage[@]+"${stage[@]}"}
  "$PYTHON" -I -B -S Research/ProjectCorrectThroughput/test_review.py
  "$PYTHON" -I -B -S Research/ProjectMemoryEnvelope/check.py
  "$PYTHON" -I -B -S Research/ProjectAdmissionMetrics/check.py
  "$PYTHON" -I -B -S Research/ProjectAdmissionMetrics/test_audit.py
  "$PYTHON" -I -B -S Research/ProjectAdmissionProbe/test_probe.py
  "$PYTHON" -I -B -S Research/ProjectRestoreFit/test_stage.py "${restore_parent[@]}"
  "$PYTHON" -I -B -S Research/ProjectRestoreFitCheck/test_study.py
  "$PYTHON" -I -B -S Research/ProjectRestoreBudget/test_budget.py
  "$PYTHON" -I -B -S Research/ProjectMemoryObservations/test_review.py
  "$PYTHON" -I -B -S Research/ProjectPackedDecision/test_decision.py
  "$PYTHON" -I -B -S Research/ProjectFreshWork/test_pv.py
  "$PYTHON" -I -B -S Research/ProjectFreshArchitecture/test_panels.py
  "$PYTHON" -I -B -S Research/ProjectFreshElision/test_elision.py
  "$PYTHON" -I -B -S Research/ProjectFFNSkip/test_proof.py
  "$PYTHON" -I -B -S Research/ProjectActivationCounts/test_counts.py ${counts[@]+"${counts[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPrecisionDecision/test_review.py
  "$PYTHON" -I -B -S Research/ProjectPrecisionJoin/test_review.py
  "$PYTHON" -I -B -S Research/ProjectPrecisionCrossover/test_review.py
  matrices=()
  panels=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    matrices=(--parent "$PB")
    panels=(--parent "$PB/sourcem5attnl")
  fi
  "$PYTHON" -I -B -S Research/ProjectMixedOperands/test_probe.py ${matrices[@]+"${matrices[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPairedPanels/test_panels.py ${panels[@]+"${panels[@]}"}
  "$PYTHON" -I -B -S Research/ProjectStaggeredAttention/test_stagger.py ${panels[@]+"${panels[@]}"}
  "$PYTHON" -I -B -S Research/ProjectTimedState/test_state.py ${timed_state[@]+"${timed_state[@]}"}
  "$PYTHON" -I -B -S Research/ProjectNaturalState/test_natural.py ${timed_state[@]+"${timed_state[@]}"}
  "$PYTHON" -I -B -S Research/ProjectColdAdmission/test_review.py
  "$PYTHON" -I -B -S Research/ProjectReservationTransition/check.py
  "$PYTHON" -I -B -S Research/ProjectClockLimit/test_limit.py
  "$PYTHON" -I -B -S Research/ProjectFreshStrategy/test_prefix.py
  "$PYTHON" -I -B -S Research/ProjectFreshStrategy/prefix.py | cmp - Research/ProjectFreshStrategy/report.json
  "$PYTHON" -I -B -S Research/ProjectOrderGuard/test_guard.py
  "$PYTHON" -I -B -S Research/ProjectWarmAnswers/test_review.py
  "$PYTHON" -I -B -S Research/ProjectWarmKeys/test_study.py
  "$PYTHON" -I -B -S Research/ProjectLateWarm/test_study.py
  "$PYTHON" -I -B -S Research/ProjectLayerTurnover/check.py
  "$PYTHON" -I -B -S Research/ProjectVisibleCallback/test_review.py
  priority=()
  head_options=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    priority=(--base ../project-before-commit --native --swift)
    head_options=(--base ../project-private-service --xcode "$PWD/../qwen-prefill/Apps/BaselineBench/.build/xcode" --swift)
  fi
  "$PYTHON" -I -B -S Research/ProjectChatPriority/test_study.py
  "$PYTHON" -I -B -S Research/ProjectChatPriority/test_stage.py ${priority[@]+"${priority[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPrivateService/test.py ${head_options[@]+"${head_options[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPromptPolling/test_polling.py
  "$PYTHON" -I -B -S Research/ProjectLaunchFootprint/test_footprint.py ${timed_state[@]+"${timed_state[@]}"}
  tight=()
  chunk_sources=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    tight=(--sources "$PB" --engine Sources/OscillaEngine --cache ../qwen-prefill/.build/checkouts/mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift)
    chunk_sources=(--sources "$PB")
  fi
  "$PYTHON" -I -B -S Research/ProjectTightCache/test_tight.py ${tight[@]+"${tight[@]}"}
  "$PYTHON" -I -B -S Research/ProjectChunkDrain/test_chunk.py ${chunk_sources[@]+"${chunk_sources[@]}"}
  "$PYTHON" -I -B -S Research/ProjectSustainedChat/test_study.py --base ../project-before-commit ${swift[@]+"${swift[@]}"}
  "$PYTHON" -I -B -S Research/ProjectRestoreService/test_service.py ${restore_parent[@]+"${restore_parent[@]}"}
  "$PYTHON" -I -B Research/ProjectActivationCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectRouteEvidence/test_generate.py
  "$PYTHON" -I -B -S Research/ProjectRouteEvidence/generate.py --check
  "$PYTHON" -I -B -S Research/ProjectChatHandoff/test_study.py
  "$PYTHON" -I -B -S Research/ProjectWidthAdmission/check.py | cmp - Research/ProjectWidthAdmission/results.json
  "$PYTHON" -I -B -S Research/ProjectLiveAdmission/check.py ${swift[@]+"${swift[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPrefixDrain/check.py
  "$PYTHON" -I -B -S Research/ProjectPrefixRegistry/check.py
  "$PYTHON" -I -B -S Research/ProjectCreatorRollback/check.py
  "$PYTHON" -I -B -S Research/ProjectCreatorOwner/check.py
  "$PYTHON" -I -B -S Research/ProjectTensorCustody/check.py
  "$PYTHON" -I -B -S Research/ProjectCombinedSafety/test_guard.py
  "$PYTHON" -I -B -S Research/ProjectUnrelatedRepeat/test_study.py
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" != 1 ]]; then
    "$PYTHON" -I -B -S Research/ProjectPrefixBridge/check.py
  fi
  "$PYTHON" -I -B -S Research/ProjectPrefixDevice/test_probe.py
  "$PYTHON" -I -B -S Research/ProjectPrefixJoint/test_joint.py
  "$PYTHON" -I -B -S Research/ProjectWarmParity/test_review.py
  "$PYTHON" -I -B -S Research/ProjectHalfExact/test_probe.py
  "$PYTHON" -I -B -S Research/ProjectWidthInventory/check_native.py
  "$PYTHON" -I -B -S Research/ProjectAdaptiveDispatch/check.py
  "$PYTHON" -I -B -S Research/ProjectRouteBudget/test_budget.py
  "$PYTHON" -I -B -S Research/ProjectRouteBudget/test_host.py
  "$PYTHON" -I -B -S Research/ProjectRouteBudget/counterexample.py | cmp - Research/ProjectRouteBudget/result.json
  "$PYTHON" -I -B -S Research/ProjectAdaptiveLaunch/test_launch.py
  "$PYTHON" -I -B -S Research/ProjectAdaptiveLaunch/replay.py | cmp - Research/ProjectAdaptiveLaunch/results.json
  "$PYTHON" -I -B -S Research/ProjectBoundedRoute/test_route.py
  "$PYTHON" -I -B -S Research/ProjectBoundedRoute/route.py | cmp - Research/ProjectBoundedRoute/report.json
  "$PYTHON" -I -B -S Research/ProjectDecodeYield/test_study.py
  "$PYTHON" -I -B Research/ProjectRetainedCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectReleaseReview/test_review.py
  "$PYTHON" -I -B -S Research/ProjectBackgroundRelease/test_check.py
  "$PYTHON" -I -B -S Research/ProjectCompatibleOrder/order.py | cmp - Research/ProjectCompatibleOrder/order.json
  "$PYTHON" -I -B -S Research/ProjectShuffleReview/test_review.py
  "$PYTHON" -I -B -S Research/ProjectWidthReview/test_review.py
  "$PYTHON" -I -B -S Research/ProjectWarmReview/test_review.py
  "$PYTHON" -I -B -S Research/ProjectFollowUpCompile/test_follow.py
  "$PYTHON" -I -B -S Research/ProjectWarmCompletion/test_review.py
  "$PYTHON" -I -B -S Research/ProjectAttentionBudget/test_attention.py
  "$PYTHON" -I -B -S Research/ProjectAttentionBudget/attention.py | cmp - Research/ProjectAttentionBudget/report.json
  "$PYTHON" -I -B -S Research/ProjectMaxima/test_maxima.py
  "$PYTHON" -I -B -S Research/ProjectMaxima/maxima.py | cmp - Research/ProjectMaxima/report.json
  "$PYTHON" -I -B -S Research/ProjectMatrixContiguous/test_probe.py ${affine[@]+"${affine[@]}"}
  "$PYTHON" -I -B -S Research/ProjectMatrixNext/test_probe.py ${affine[@]+"${affine[@]}"}
  "$PYTHON" -I -B -S Research/ProjectBackendQuality/test_review.py
  "$PYTHON" -I -B -S Research/ProjectBackendObserver/test_observer.py
  "$PYTHON" -I -B -S Research/ProjectClockAccuracy/test_score.py
  "$PYTHON" -I -B -S Research/ProjectClockBuild/test_guard.py
  "$PYTHON" -I -B Research/ProjectClockBuild/test_catalog.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectNaturalState/test_archive.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectSharedAnswers/test_review.py
  "$PYTHON" -I -B -S Research/ProjectSharedAttribution/test_review.py
  "$PYTHON" -I -B -S Research/ProjectVectorOrder/test_order.py
  "$PYTHON" -I -B -S Research/ProjectVectorOrder/order.py | cmp - Research/ProjectVectorOrder/report.json
  "$PYTHON" -I -B -S Research/ProjectAgentQuality/test_join.py
  "$PYTHON" -I -B -S Research/ProjectAgentQuality/join.py | cmp - Research/ProjectAgentQuality/report.json
  "$PYTHON" -I -B -S Research/ProjectReopenCost/test_review.py
  "$PYTHON" -I -B -S Research/ProjectReopenCost/review.py --check
  "$PYTHON" -I -B -S Research/ProjectArithmeticRates/test_rates.py
  "$PYTHON" -I -B -S Research/ProjectArithmeticRates/rates.py | cmp - Research/ProjectArithmeticRates/report.json
  "$PYTHON" -I -B -S Research/ProjectSpeedFrontier/test_frontier.py
  "$PYTHON" -I -B -S Research/ProjectSpeedFrontier/frontier.py | cmp - Research/ProjectSpeedFrontier/report.json
  "$PYTHON" -I -B -S Research/ProjectGateWork/test_gate.py
  "$PYTHON" -I -B -S Research/ProjectGateWork/gate.py | cmp - Research/ProjectGateWork/report.json
  "$PYTHON" -I -B -S Research/ProjectWriterHandoff/test_handoff.py
  "$PYTHON" -I -B -S Research/ProjectWriterTrial/test_study.py --full-source
  "$PYTHON" -I -B -S Research/ProjectReadyRoute/test_ready.py
  "$PYTHON" -I -B -S Research/ProjectFirstTurnReady/test_ready.py --source
  "$PYTHON" -I -B -S Research/ProjectFirstTurnTrial/test_trial.py --source
  "$PYTHON" -I -B -S Research/ProjectBulkCritical/test_bulk.py
  "$PYTHON" -I -B -S Research/ProjectFreshPipeline/test_pipeline.py
  "$PYTHON" -I -B -S Research/ProjectRequestSchedule/test_schedule.py
  "$PYTHON" -I -B -S Research/ProjectReadyRoute/review.py | cmp - Research/ProjectReadyRoute/report.json
  "$PYTHON" -I -B -S Research/ProjectReadyRoute/review.py --header | cmp - Research/ProjectReadyRoute/Cards.h
  "$PYTHON" -I -B -S Research/ProjectBulkCritical/bulk.py | cmp - Research/ProjectBulkCritical/report.json
  "$PYTHON" -I -B -S Research/ProjectFreshPipeline/pipeline.py | cmp - Research/ProjectFreshPipeline/report.json
  "$PYTHON" -I -B -S Research/ProjectRequestSchedule/schedule.py | cmp - Research/ProjectRequestSchedule/report.json
  "$PYTHON" -I -B -S Research/ProjectEarlierValue/test_study.py ${layer_source[@]+"${layer_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectOperandAttribution/test_review.py
  "$PYTHON" -I -B -S Research/ProjectMissAttribution/test_review.py
  "$PYTHON" -I -B -S Research/ProjectMissTrial/test_study.py
  "$PYTHON" -I -B -S Research/ProjectEarlierPanel/test_panel.py
  "$PYTHON" -I -B -S Research/ProjectPanelStop/test_review.py
  "$PYTHON" -I -B -S Research/ProjectPairedDecode/test_pair.py --root .
  "$PYTHON" -I -B -S Research/ProjectPairedHost/test_host.py
  "$PYTHON" -I -B -S Research/ProjectPairedCustody/test_custody.py
  "$PYTHON" -I -B -S Research/ProjectPairedPilot/test_verify.py
  "$PYTHON" -I -B -S Research/ProjectPairedPilot/test_panel.py
  "$PYTHON" -I -B Research/ProjectPairedPilot/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectOverlapAdmission/test_overlap.py --root .
  "$PYTHON" -I -B -S Research/ProjectOlderCheck/test_review.py
  "$PYTHON" -I -B -S Research/ProjectRecallRepair/test_repair.py --source ../qwen-prefill
  "$PYTHON" -I -B -S Research/ProjectRecallTrial/test_study.py --source ../qwen-prefill
  "$PYTHON" -I -B -S Research/ProjectRecallReadback/test_check.py
  "$PYTHON" -I -B -S Research/ProjectColumnSplit/test_split.py
  "$PYTHON" -I -B -S Research/ProjectColumnSplit/fixture.py | cmp - Research/ProjectColumnSplit/fixture.json
  "$PYTHON" -I -B -S Research/ProjectColumnSplit/split.py | cmp - Research/ProjectColumnSplit/split.json
  "$PYTHON" -I -B -S Research/ProjectMatrixParity/test_trial.py --vendor ../project-interactive-check/Apps/BaselineBench/.build/xcode/SourcePackages/checkouts/mlx-swift/Source/Cmlx/mlx-generated
  "$PYTHON" -I -B -S Research/ProjectHeterogeneous/test_decision.py --developer /Applications/Xcode.app/Contents/Developer
  "$PYTHON" -I -B -S Research/ProjectK16Cases/test_cases.py
  "$PYTHON" -I -B -S Research/ProjectSMEParity/test_fixture.py
  "$PYTHON" -I -B -S Research/ProjectRequestPath/test_path.py
  "$PYTHON" -I -B -S Research/ProjectHeterogeneous/decision.py | cmp - Research/ProjectHeterogeneous/report.json
  "$PYTHON" -I -B -S Research/ProjectK16Cases/cases.py | cmp - Research/ProjectK16Cases/summary.json
  "$PYTHON" -I -B -S Research/ProjectRequestPath/path.py | cmp - Research/ProjectRequestPath/report.json
  "$PYTHON" -I -B -S Research/ProjectRestoreChatPitch/test_pitch.py --parent ../project-admission
  "$PYTHON" -I -B -S Research/ProjectBatchAdmission/test_step.py --root .
  "$PYTHON" -I -B -S Research/ProjectRestoreChatPitch/ledger.py | cmp - Research/ProjectRestoreChatPitch/report.json
  "$PYTHON" -I -B -S Research/ProjectBatchAdmission/audit.py | cmp - Research/ProjectBatchAdmission/report.json
  "$PYTHON" -I -B -S Research/ProjectOlderValues/test_study.py --source ../qwen-prefill
  "$PYTHON" -I -B -S Research/ProjectStrictAttribution/test_review.py
  "$PYTHON" -I -B Research/ProjectStrictAttribution/test_panel.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectStrictAttribution/review.py | cmp - Research/ProjectStrictAttribution/report.json
  "$PYTHON" -I -B -S Research/ProjectRestoreKeys/test_stage.py --parent ../project-admission --combined ../project-combined
  "$PYTHON" -I -B -S Research/ProjectRestoreKeyQuality/test_quality.py
  "$PYTHON" -I -B Research/ProjectRestoreKeyCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectPanelReader/test_refusal.py
  "$PYTHON" -I -B -S Research/ProjectFollowUpSubmission/test_bound.py
  "$PYTHON" -I -B -S Research/ProjectFollowUpSubmission/bound.py | cmp - Research/ProjectFollowUpSubmission/report.json
  "$PYTHON" -I -B -S Research/ProjectRestorePitch/test_pitch.py --parent ../project-admission
  "$PYTHON" -I -B -S Research/ProjectRestorePitch/pitch.py | cmp - Research/ProjectRestorePitch/report.json
  "$PYTHON" -I -B -S Research/ProjectRestoreChunkMarks/test_marks.py --parent ../project-admission --reference docs/prefill/project-cycle2/evidence/rc-32704-01/data/09.json
  "$PYTHON" -I -B -S Research/ProjectRestoreTile/test_tile.py --parent ../project-admission
  "$PYTHON" -I -B -S Research/ProjectRestoreWitness/test_witness.py
  "$PYTHON" -I -B Research/ProjectRestoreChunkProbe/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectForegroundReserve/test_reserve.py
  "$PYTHON" -I -B -S Research/ProjectForegroundReserve/reserve.py | cmp - Research/ProjectForegroundReserve/report.json
  "$PYTHON" -I -B -S Research/ProjectKeyCorrection/test_check.py
  "$PYTHON" -I -B -S Research/ProjectKeyCorrection/check.py | cmp - Research/ProjectKeyCorrection/report.json
  "$PYTHON" -I -B -S Research/ProjectLaunchAccounting/test_account.py --parents
  "$PYTHON" -I -B -S Research/ProjectLaunchAccounting/account.py | cmp - Research/ProjectLaunchAccounting/report.json
  "$PYTHON" -I -B -S Research/ProjectReceiverDrain/test_refusal.py
  "$PYTHON" -I -B -S Research/ProjectGenerationInterrupt/test_study.py
  restored=docs/prefill/project-cycle2/evidence/rc-32704-01/data
  "$PYTHON" -I -B -S Research/ProjectRestorePeak/test_check.py "$restored"
  "$PYTHON" -I -B -S Research/ProjectRestorePeak/check.py "$restored" | cmp - Research/ProjectRestorePeak/report.json
  "$PYTHON" -I -B -S Research/ProjectRetiringHistories/test_retirement.py --engine Sources/OscillaEngine
  "$PYTHON" -I -B -S Research/ProjectRetiringHistories/check.py --engine Sources/OscillaEngine
  tail_data=docs/prefill/project-cycle2/evidence/w-generation-32704-01/data
  "$PYTHON" -I -B -S Research/ProjectWarmQueueAudit/test_audit.py --tail "$tail_data"
  "$PYTHON" -I -B -S Research/ProjectWarmQueueAudit/audit.py "$tail_data" | cmp - Research/ProjectWarmQueueAudit/report.json
  "$PYTHON" -I -B -S Research/ProjectRestoreOverlap/test_overlap.py ${restore_parent[@]+"${restore_parent[@]}"}
  "$PYTHON" -I -B -S Research/ProjectRestoreOverlap/review.py | cmp - Research/ProjectRestoreOverlap/report.json
  "$PYTHON" -I -B -S Research/ProjectRetiringHistories/replay.py | cmp - Research/ProjectRetiringHistories/report.json
  hs_source=()
  completion_source=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    hs_source=(--source ../qwen-prefill)
    completion_source=(--source ../project-fast-k32/.build/project/fast-k32-01)
  fi
  "$PYTHON" -I -B -S Research/ProjectHistorySplit/test_study.py ${hs_source[@]+"${hs_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectSplitPanel/test_check.py
  "$PYTHON" -I -B -S Research/ProjectK32Completion/test_study.py ${completion_source[@]+"${completion_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectK32Completion/test_view.py
  point_source=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    point_source=(--source "$PB/sourcem5attnl")
  fi
  "$PYTHON" -I -B -S Research/ProjectPointwise/test_probe.py ${point_source[@]+"${point_source[@]}"}
  scheduled_source=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    scheduled_source=(--parent "$PB")
  fi
  "$PYTHON" -I -B -S Research/ProjectAttentionSchedule/test_schedule.py ${scheduled_source[@]+"${scheduled_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectDeviceDecision/test_decision.py
  "$PYTHON" -I -B -S Research/ProjectDeviceDecision/decision.py | cmp - Research/ProjectDeviceDecision/report.json
  device_matrix_parent=()
  follow_commit_source=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    device_matrix_parent=(--parent "$PB")
    follow_commit_source=(--source ../project-interactive-check)
  fi
  "$PYTHON" -I -B -S Research/ProjectDeviceMatrixPlan/test_probe.py ${device_matrix_parent[@]+"${device_matrix_parent[@]}"}
  "$PYTHON" -I -B -S Research/ProjectDeviceMatrixPlan/test_view.py
  "$PYTHON" -I -B -S Research/ProjectCrossChunkFFN/test_adjacent.py
  "$PYTHON" -I -B -S Research/ProjectTurnCommit/test_window.py ${follow_commit_source[@]+"${follow_commit_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectTurnCommitTrial/test_trial.py ${follow_commit_source[@]+"${follow_commit_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectCrossChunkFFN/adjacent.py | cmp - Research/ProjectCrossChunkFFN/report.json
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    "$PYTHON" -I -B -S Research/ProjectLongHandoff/test_study.py --source
  else
    "$PYTHON" -I -B -S Research/ProjectLongHandoff/test_study.py
  fi
  "$PYTHON" -I -B -S Research/ProjectSessionPanels/test_check.py
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    "$PYTHON" -I -B -S Research/ProjectSustainedLong/test_study.py --base ../project-before-commit
  else
    "$PYTHON" -I -B -S Research/ProjectSustainedLong/test_study.py
  fi
  "$PYTHON" -I -B -S Research/ProjectLiveBudget/test_budget.py
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    "$PYTHON" -I -B -S Research/ProjectOrderRobustness/test_study.py --source ../qwen-prefill
  else
    "$PYTHON" -I -B -S Research/ProjectOrderRobustness/test_study.py
  fi
  "$PYTHON" -I -B -S Research/ProjectOrderRobustness/test_check.py
  split_check=()
  fit_read_check=()
  if [[ "${OS_PROJECT_MAC_SOURCE:-0}" == 1 ]]; then
    split_check=(--check-source)
    fit_read_check=(--source ../qwen-prefill --swift)
  fi
  "$PYTHON" -I -B -S Research/ProjectDigitChoice/test_study.py ${split_check[@]+"${split_check[@]}"}
  "$PYTHON" -I -B -S Research/ProjectDigitChoice/test_catalog.py
  "$PYTHON" -I -B -S Research/ProjectDigitAudit/test_review.py
  "$PYTHON" -I -B -S Research/ProjectCurrentRow/test_study.py ${split_check[@]+"${split_check[@]}"}
  "$PYTHON" -I -B -S Research/ProjectFitRead/test_stage.py ${fit_read_check[@]+"${fit_read_check[@]}"}
  "$PYTHON" -I -B -S Research/ProjectFitTrial/test_study.py
  "$PYTHON" -I -B -S Research/ProjectRecoveryPanels/test_check.py
  "$PYTHON" -I -B -S Research/ProjectWarmContinuity/test_review.py
  "$PYTHON" -I -B -S Research/ProjectRestoreCap/test_stage.py ${restore_parent[@]+"${restore_parent[@]}"}
  "$PYTHON" -I -B -S Research/ProjectRestoreCapCheck/test_study.py
  "$PYTHON" -I -B -S Research/ProjectLoadBound/test_load.py
  "$PYTHON" -I -B -S Research/ProjectPrivateWitness/test_receipt.py
  "$PYTHON" -I -B -S Research/ProjectPrivateDrain/test_probe.py
  "$PYTHON" -I -B -S Research/ProjectLoadBound/load.py | cmp - Research/ProjectLoadBound/report.json
  "$PYTHON" -I -B -S Research/ProjectClockPreflight/test_init.py
  "$PYTHON" -I -B -S Research/ProjectOverlapCeiling/test_ceiling.py
  "$PYTHON" -I -B -S Research/ProjectPipelinePriming/test_gate.py
  "$PYTHON" -I -B -S Research/ProjectRouteRegret/test_regret.py
  "$PYTHON" -I -B -S Research/ProjectOverlapCeiling/ceiling.py | cmp - Research/ProjectOverlapCeiling/report.json
  "$PYTHON" -I -B -S Research/ProjectRouteRegret/regret.py | cmp - Research/ProjectRouteRegret/report.json
  "$PYTHON" -I -B -S Research/ProjectNextProjection/test_proof.py
  "$PYTHON" -I -B -S Research/ProjectNextProjection/proof.py | cmp - Research/ProjectNextProjection/report.json
  "$PYTHON" -I -B -S Research/ProjectExactCodes/test_proof.py
  "$PYTHON" -I -B -S Research/ProjectExactCodes/proof.py | cmp - Research/ProjectExactCodes/report.json
  for f in Research/ProjectPathCheck/{test_packet,test_staged}.py "$L"/{test_contract,test_dynamic_contract,test_sender}.py Research/ProjectCombinedCheck/test_study.py;do
    echo "$f"
    "$PYTHON" -I -B "$f" "$TOKENIZER"
  done
  "$PYTHON" -I -B Research/ProjectCombinedStop/test_review.py docs/prefill/project-cycle2/excluded/c-screen-8192-01 --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S "$L/check_reliable_test.py" --refs docs/prefill/project-cycle/evidence/stop-8192
  "$PYTHON" -I -B -S "$L/check_warm_test.py" --evidence docs/prefill/project-cycle/evidence
  "$PYTHON" -I -B -S "$L/check_boundaries_test.py" --evidence docs/prefill/project-cycle/evidence
  "$PYTHON" -I -B -S Research/ProjectPathCheck/test_service.py
  "$PYTHON" -I -B -S Research/ProjectPathCheck/test_veto.py
  "$PYTHON" -I -B -S Research/ProjectSenderDevice/test_device.py
  "$PYTHON" -I -B -S Research/ProjectWarmEligibility/test_check.py
  "$PYTHON" -I -B Research/ProjectPrefixCheck/test_check.py --tokenizer "$TOKENIZER" \
    --sensitivity "$PWD/Research/ProjectPrefixSensitivity/sensitivity.py" \
    ${prefix_sources[@]+"${prefix_sources[@]}"}
  "$PYTHON" -I -B -S Research/ProjectPrefixSensitivity/test_sensitivity.py docs/prefill/project-cycle2/evidence/b-screen-32704-01
  "$PYTHON" -I -B Research/ProjectStockMac/milestone_test.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectStockMac/test_receipt.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectPrefixRejection/test_reject.py --tokenizer "$TOKENIZER" \
    --archive docs/prefill/project-cycle2/evidence/b-cross-32704-01-rejected/data
  "$PYTHON" -I -B -S Research/ProjectAdmissionReview/test_review.py
  "$PYTHON" -I -B -S Research/ProjectConditionalReview/test_review.py
  "$PYTHON" -I -B -S Research/ProjectPanelReview/review_test.py
  "$PYTHON" -I -B -S Research/ProjectAnswerHistory/history_test.py --archive docs/prefill/project-cycle2/evidence/k32-02
  "$PYTHON" -I -B -S Research/ProjectRecoveryReview/test_review.py --k32 docs/prefill/project-cycle2/evidence/k32-02
  "$PYTHON" -I -B -S Research/ProjectActiveKV/logical_test.py ${swift[@]+"${swift[@]}"}
  "$PYTHON" -I -B -S Research/ProjectActiveKV/audit_test.py
  "$PYTHON" -I -B -S Research/ProjectFastAudit/replay_test.py ${swift[@]+"${swift[@]}"}
  "$PYTHON" -I -B Research/ProjectFastK32Check/test_fast.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectFastFailure/test_diagnose.py
  "$PYTHON" -I -B -S Research/ProjectDictionaryAudit/test_audit.py
  "$PYTHON" -I -B Research/ProjectListOrder/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B -S Research/ProjectEarlyRetrieval/test_review.py ${early_parent[@]+"${early_parent[@]}"}
  "$PYTHON" -I -B Research/ProjectEarlyRetrievalCheck/test_study.py --tokenizer "$TOKENIZER"
  "$PYTHON" -I -B Research/ProjectLayerHistory/test_study.py --tokenizer "$TOKENIZER" ${layer_source[@]+"${layer_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectOlderKeys/test_study.py ${layer_source[@]+"${layer_source[@]}"}
  "$PYTHON" -I -B -S Research/ProjectRecoveryCriteria/test_criteria.py
  "$PYTHON" -I -B -S Research/ProjectFieldStability/test_review.py
  "$PYTHON" -I -B -S Research/ProjectFieldStability/review.py | cmp - Research/ProjectFieldStability/report.json
  "$PYTHON" -I -B -S Research/ProjectRecoveryCriteria/criteria.py | cmp - Research/ProjectRecoveryCriteria/report.json
  "$PYTHON" -I -B -S Research/ProjectFitOperand/test_fit_operand.py
  "$PYTHON" -I -B -S Research/ProjectQuestionPrecision/test_study.py ${early_parent[@]+"${early_parent[@]}"}
  "$PYTHON" -I -B -S Research/ProjectGeneratedHistory/test_study.py ${early_parent[@]+"${early_parent[@]}"}
  "$PYTHON" -I -B -S Research/ProjectTailValues/test_study.py ${early_parent[@]+"${early_parent[@]}"}
  "$PYTHON" -I -B Research/ProjectControl8K/test_study.py --tokenizer "$TOKENIZER" ${controls[@]+"${controls[@]}"}
  "$PYTHON" -I -B -S Research/ProjectQualitySplit/test_split.py
  "$PYTHON" -I -B Research/ProjectNativeWidthCheck/test_width.py --tokenizer "$TOKENIZER" \
    --screen docs/prefill/project-cycle2/evidence/k32-02/data \
    da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10 \
    ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b
  "$PYTHON" -I -B Research/ProjectMatchedHistory/test_matched.py --tokenizer "$TOKENIZER" \
    --screen docs/prefill/project-cycle2/evidence/k32-02/data \
    da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10 \
    ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b \
    ${swift[@]+"${swift[@]}"} ${stage[@]+"${stage[@]}"}
  "$PYTHON" -I -B Research/ProjectSchemaStop/schema_test.py --tokenizer "$TOKENIZER" \
    ${swift[@]+"${swift[@]}"} ${stage[@]+"${stage[@]}"}
  "$PYTHON" -I -B Research/ProjectQueryRecovery/recovery_test.py --tokenizer "$TOKENIZER" \
    --first docs/prefill/project-cycle2/evidence/first-01/data
  for f in Research/Project{NativeRange,Selective,FirstDifference}/*_test.py;do
    echo "$f"
    "$PYTHON" -I -B "$f" --tokenizer "$TOKENIZER"
  done
fi
"$PYTHON" -I -B -S Research/ProjectStockMac/receipt.py docs/prefill/project-cycle2/stock/data --suite-only \
  --pin 14f8e886e8cba765e68bbae9f64578f32898b4001fa4a516dea54563af170643
"$PYTHON" -I -B Research/ProjectStockMac/receipt.py docs/prefill/project-cycle2/aligned/data --tokenizer "$TOKENIZER" \
  --pin c11fd47f7902ccbe268bb1a7b5041faadba916939846615881f9e96aea51fd3f
"$PYTHON" -I -B "$R/exclusions.py" --tokenizer "$TOKENIZER" --pin \
  eb8c8ef7b51532af2585dce5d365d1e29c1db8d4a80c3276a589408d6784762f
"$PYTHON" -I -B "$R/catalog.py" --tokenizer "$TOKENIZER" verify --pin "$pin"
"$PYTHON" -I -B -S "$R/report.py" --pin "$pin" --check

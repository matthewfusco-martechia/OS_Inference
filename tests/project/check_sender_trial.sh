#!/bin/bash
# Swift interpreter only. No engine, weights, device or model dependencies.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
src=Research/ProjectSession
mkdir -p .build/sender-test/modules
{
    cat "$src/LiveInbox.swift" "$src/InteractiveProducer.swift"
    sed -n '/^enum WarmMode:/,/^}/p' "$src/WarmTrace.swift"
    sed -n '/^enum VetoArm:/,/^}/p' "$src/VetoControl.swift"
    sed -n '/^final class Transfer</,/^}/p' "$src/LiveContract.swift"
    cat "$src/SenderTrial.swift" tests/project/SenderTrialTests.swift
} | swift -swift-version 6 -module-cache-path "$PWD/.build/sender-test/modules" \
    -DOS_PROJECT_LIVE -DOS_PROJECT_DYNAMIC -DOS_PROJECT_INTERACTIVE \
    -DOS_PROJECT_RELIABLE -DOS_PROJECT_SENDER_DEVICE -

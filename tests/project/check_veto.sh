#!/bin/bash
# No engine build. Exercise the guarded C++ driver on a fake queue, then
# interpret the private Swift bridge and inbox with invented capabilities.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
src=Research/ProjectSession
tests=tests/project
out=.build/veto-cpu
mkdir -p "$out/modules"
clang++ -std=c++17 -Wall -Wextra -Werror -O0 -DOS_PROJECT_DYNAMIC -DOS_PROJECT_WARM \
    -DOS_PROJECT_VETO -I"$src" -ISources/OscillaEngine "$tests/VetoTests.cpp" -o "$out/driver"
"$out/driver"
for mode in old recheck; do
    {
        sed -n '/^final class TokenSink {/,/^}/p' Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift
        cat "$src/LiveInbox.swift" "$src/DynamicDecode.swift" "$src/WarmTrace.swift" "$src/VetoControl.swift"
        sed '/^private func permissions()/,$d' "$tests/LiveInboxTests.swift"
        cat "$tests/VetoTraceTests.swift"
    } | OS_PROJECT_WARM=1 OS_PROJECT_COMBINED_ACK=1 OS_PROJECT_WARM_RING=one OS_PROJECT_VETO="$mode" \
        swift -swift-version 6 -module-cache-path "$PWD/$out/modules" -Xcc -DOS_PROJECT_VETO \
        -DOS_PROJECT_LIVE -DOS_PROJECT_DYNAMIC -DOS_PROJECT_WARM -DOS_PROJECT_VETO \
        -import-objc-header "$src/WarmRing.h" - fixtures 8192 interactive arm decode 8
done

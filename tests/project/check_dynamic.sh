#!/bin/bash
# Model-free CPU tests only. No native product or probe build.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
src=Research/ProjectSession
core=Sources/OscillaEngine
tests=tests/project
out=.build/dynamic-logic
mkdir -p "$out/modules"
clang++ -Wall -Wextra -Werror -std=c++17 -O0 -DOS_PROJECT_DYNAMIC -I"$core" \
    "$tests/DynamicDecodeTests.cpp" -o "$out/test-ring"
"$out/test-ring"
{
    sed -n '/^final class TokenSink {/,/^}/p' Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift
    cat "$src/LiveInbox.swift" "$src/DynamicDecode.swift" \
        "$tests/LiveInboxTests.swift" "$tests/DynamicInboxTests.swift"
} | swift -swift-version 6 -module-cache-path "$PWD/$out/modules" -DOS_PROJECT_LIVE -DOS_PROJECT_DYNAMIC -
python3 -I -B -S "$tests/check_dynamic_test.py"
python3 -I -B -S "$tests/check_live_test.py"

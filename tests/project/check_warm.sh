#!/bin/bash
# No engine, model, GPU or package access. Compiler inputs use a fake ring only.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
src=Research/ProjectSession
tests=tests/project
dir=.build/warm-cpu
mkdir -p "$dir/modules"
for mode in stock warm; do
    opts=(-DOS_PROJECT_DYNAMIC)
    if [[ "$mode" == warm ]]; then opts+=(-DOS_PROJECT_WARM); fi
    clang++ -std=c++17 -Wall -Wextra -Werror -O0 "${opts[@]}" -I"$src" -ISources/OscillaEngine \
        "$tests/DynamicDecodeTests.cpp" -o "$dir/ring-$mode"
    "$dir/ring-$mode"
done
for mode in one two; do
    {
        sed -n '/^final class TokenSink {/,/^}/p' Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift
        cat "$src/LiveInbox.swift" "$src/DynamicDecode.swift" "$src/WarmTrace.swift" "$tests/WarmTraceTests.swift"
    } | OS_PROJECT_WARM=1 OS_PROJECT_COMBINED_ACK=1 OS_PROJECT_WARM_RING="$mode" \
        swift -swift-version 6 -module-cache-path "$PWD/$dir/modules" \
        -DOS_PROJECT_LIVE -DOS_PROJECT_DYNAMIC -DOS_PROJECT_WARM \
        -import-objc-header "$src/WarmRing.h" - fixtures 8192 interactive
done
python3 -I -B -S "$tests/check_interactive_test.py"
python3 -I -B -S "$tests/check_warm_test.py" "$@"

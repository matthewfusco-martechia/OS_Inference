#!/usr/bin/env bash
# Command Line Tools smoke test on an Apple silicon Mac. No dependency fetch.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "This test requires a native Apple silicon macOS shell." >&2
    exit 1
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/oscilla-native.XXXXXXXX")
trap 'rm -rf -- "$out"' EXIT
root=Sources/OscillaEngine
flags=(-std=c++17 -O2 -mmacosx-version-min=14.0 -I"$root" -I"$root/include")
for unit in Engine ProjectBudget ProjectPrefix; do
    xcrun clang++ "${flags[@]}" -c "$root/$unit.cpp" -o "$out/$unit.o"
done
xcrun clang++ "${flags[@]}" -fobjc-arc -c "$root/Checkpoint.mm" -o "$out/checkpoint.o"
xcrun clang++ "${flags[@]}" -fobjc-arc -c "$root/Metal/MetalBackend.mm" -o "$out/metal.o"
xcrun swiftc -parse-as-library -swift-version 6 -target arm64-apple-macos14.0 \
    -import-objc-header "$root/include/OscillaEngine.h" \
    Sources/OscillaKernels/*.swift Sources/OscillaKernels/Metal/*.swift \
    tests/NativeSmoke/main.swift "$out"/*.o -lc++ -framework Metal -framework Foundation \
    -o "$out/check-native"
"$out/check-native"

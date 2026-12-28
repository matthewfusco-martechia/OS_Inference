#!/bin/bash
# Isolated research probe. Reuse the pinned Release objects built by scripts/check.sh
# and build the current C++ core from source. Do not replace the ordinary CLI.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
xcode="$(cd "${1:-Apps/BaselineBench/.build/xcode}" && pwd)"
lib="$xcode/Build/Products/Release"
dep="$xcode/SourcePackages/checkouts"
core="Sources/OscillaEngine"
kit="Apps/BaselineBench/Sources/OscillaSessionKit"
src="Research/ProjectSession"
variant="${2:-bin}"
[[ "$variant" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 64
out="$PWD/.build/project/$variant"
swiftflags=(-swift-version 5 -DOS_PROJECT_PROBE)
case "${3:-serial}" in
    serial) ;;
    parallel) swiftflags+=(-DOS_PROJECT_PARALLEL_HASH) ;;
    stop) swiftflags+=(-DOS_PROJECT_STOP "$src/StopContract.swift") ;;
    combined|live|dynamic|interactive|reliable|warm|veto|sender-device)
        swiftflags+=(-DOS_PROJECT_COMBINED -Xcc -DOS_PROJECT_COMBINED -Xcc "-I$PWD/$core/include"
                    "$src/StopContract.swift" "$src/CombinedPlan.swift" "$src/CombinedContract.swift")
        if [[ "$3" != combined ]]; then
            swiftflags+=(-DOS_PROJECT_LIVE "$src/LiveInbox.swift" "$src/LivePass.swift" "$src/LiveContract.swift")
        fi
        if [[ "$3" != combined && "$3" != live ]]; then
            swiftflags+=(-DOS_PROJECT_DYNAMIC -Xcc -DOS_PROJECT_DYNAMIC
                        "$src/DynamicDecode.swift" "$src/DynamicContract.swift")
        fi
        if [[ "$3" == interactive || "$3" == reliable || "$3" == warm || "$3" == veto || "$3" == sender-device ]]; then
            swiftflags+=(-DOS_PROJECT_INTERACTIVE "$src/InteractiveProducer.swift" "$src/InteractiveContract.swift")
        fi
        if [[ "$3" == reliable ]]; then
            swiftflags+=(-DOS_PROJECT_RELIABLE "$src/ReliableContract.swift")
        fi
        if [[ "$3" == warm || "$3" == veto || "$3" == sender-device ]]; then
            swiftflags+=(-DOS_PROJECT_WARM -Xcc -DOS_PROJECT_WARM
                        "$src/WarmTrace.swift" "$src/WarmControl.swift")
        fi
        if [[ "$3" == veto || "$3" == sender-device ]]; then
            swiftflags+=(-DOS_PROJECT_VETO -Xcc -DOS_PROJECT_VETO "$src/VetoControl.swift")
        fi
        if [[ "$3" == sender-device ]]; then
            swiftflags+=(-DOS_PROJECT_SENDER_DEVICE "$src/SenderTrial.swift")
        fi ;;
    *) echo "Select serial, parallel, stop, combined, live, dynamic, interactive, reliable, warm, veto or sender-device" >&2; exit 64 ;;
esac
if [[ -e "$out/project-probe" ]]; then echo "Choose a new build variant" >&2; exit 73; fi
mkdir -p "$out/headers"
test "$(git -C "$dep/mlx-swift-lm" rev-parse HEAD)" = f7184693987515412daf57f0fc2f4e2066a57524
for b in "$lib"/*.bundle; do ln -sfn "$b" "$out/$(basename "$b")"; done
printf 'module OscillaEngine {header "%s" export *}\nmodule yyjson {header "%s" export *}\nmodule _NumericsShims {header "%s" export *}\n' \
    "$PWD/$core/include/OscillaEngine.h" "$dep/yyjson/src/yyjson.h" \
    "$dep/swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h" > "$out/headers/module.modulemap"
objs=()
for f in "$core"/*.cpp "$core"/*.mm "$core"/Metal/*.mm "$src"/ArchiveIO.cpp; do
    obj="$out/$(basename "$f").o"
    opts=(-fvisibility=hidden)
    if [[ "${3:-serial}" =~ ^(combined|live|dynamic|interactive|reliable|warm)$ ]]; then opts+=(-DOS_PROJECT_COMBINED); fi
    if [[ "${3:-serial}" =~ ^(dynamic|interactive|reliable|warm)$ ]]; then opts+=(-DOS_PROJECT_DYNAMIC); fi
    if [[ "${3:-serial}" == warm ]]; then opts+=(-DOS_PROJECT_WARM -I"$src"); fi
    if [[ "${3:-serial}" == veto || "${3:-serial}" == sender-device ]]; then
        opts+=(-DOS_PROJECT_COMBINED -DOS_PROJECT_DYNAMIC -DOS_PROJECT_WARM -DOS_PROJECT_VETO -I"$src")
    fi
    if [[ "$f" == *.mm ]]; then opts+=(-fobjc-arc); fi
    clang++ -target arm64-apple-macos14.0 -O3 -std=c++17 -DNDEBUG -I"$core/include" \
        "${opts[@]}" -c "$f" -o "$obj"
    objs+=("$obj")
done
for name in Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities Jinja \
    MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels \
    RealModule Tokenizers _NumericsShims yyjson; do
    test -s "$lib/$name.o"
    objs+=("$lib/$name.o")
done
cat "$kit/PromptReader.swift" "$src/ActiveAudit.swift" >"$out/PromptReader.swift"
swiftc -target arm64-apple-macos14.0 -parse-as-library "${swiftflags[@]}" -O -whole-module-optimization \
    -package-name BaselineBench -module-name ProjectProbe -module-cache-path "$out/../Modules" \
    -I "$lib" -I "$out/headers" -Xcc "-I$dep/mlx-swift/Source/Cmlx/include" \
    -import-objc-header "$src/ArchiveIO.h" \
    "$kit/Oscilla.swift" "$out/PromptReader.swift" "$kit/ProjectPlan.swift" "$kit/ProjectReader.swift" \
    "$kit/ProjectStorage.swift" "$src/CheckpointLease.swift" "$src/AppleArchive.swift" \
    "$src/IsolationContract.swift" "$src/AdmissionContract.swift" "$src/Probe.swift" "${objs[@]}" \
    -Xlinker -dead_strip -Xlinker -rpath -Xlinker /usr/lib/swift -lc++ \
    -framework Foundation -framework Metal -framework Accelerate -o "$out/project-probe"
shasum -a 256 "$out/project-probe"

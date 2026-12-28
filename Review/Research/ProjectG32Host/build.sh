#!/bin/bash
# Execute only in a newly generated source tree. No dependency resolution.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "Expected the pinned Xcode build directory" >&2; exit 64; }
xcode="$(cd "$1" && pwd -P)"
cd "$(dirname "$0")"
out="$PWD"
lib="$xcode/Build/Products/Release"
dep="$xcode/SourcePackages/checkouts"
core="$out/Sources/OscillaEngine"
kit="$out/Apps/BaselineBench/Sources/OscillaSessionKit"
[[ -f stage.json && ! -e oscilla && ! -L oscilla ]] || exit 73
test "$(git -C "$dep/mlx-swift-lm" rev-parse HEAD)" = f7184693987515412daf57f0fc2f4e2066a57524
test "$(git -C "$dep/mlx-swift" rev-parse HEAD)" = 7ede4fd6d05f63305c1c0ebf4f8c1909a637c574
deps=(Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities Jinja
      MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels
      RealModule Tokenizers _NumericsShims yyjson)
python3 -I -B -S - "$lib" "${deps[@]}" <<'PY'
from hashlib import sha256
from pathlib import Path
import json, sys

def digest(p):
    h = sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

receipt = Path('stage.json')
manifest = json.loads(receipt.read_bytes())
expected = manifest['output']
paths = list(Path('.').rglob('*'))
if (any(p.is_symlink() for p in paths) or
        {str(p) for p in paths if p.is_file()} != set(expected) | {'stage.json'} or
        any(digest(Path(name)) != pin for name, pin in expected.items())):
    raise SystemExit('Changed or reused stage')
lib = Path(sys.argv[1])
objects = [lib/(name+'.o') for name in sys.argv[2:]]
if not all(p.stat().st_size > 0 for p in objects):
    raise SystemExit('Missing Release objects')
inputs = {p.name:digest(p) for p in objects}
with Path('build-inputs.json').open('x') as f:
    json.dump(dict(stage=digest(receipt), objects=inputs), f, sort_keys=True, separators=(',',':'))
    f.write('\n')
PY
mkdir headers objects Modules
for b in "$lib"/*.bundle; do
    test -d "$b"
    ln -s "$b" "$out/$(basename "$b")"
done
printf 'module OscillaEngine {header "%s" export *}\nmodule yyjson {header "%s" export *}\nmodule _NumericsShims {header "%s" export *}\n' \
    "$core/include/OscillaEngine.h" "$dep/yyjson/src/yyjson.h" \
    "$dep/swift-numerics/Sources/_NumericsShims/include/_NumericsShims.h" >headers/module.modulemap
objs=()
for f in "$core"/{Engine.cpp,PromptProjection.cpp,Checkpoint.mm,Metal/MetalBackend.mm}; do
    obj="$out/objects/$(basename "$f").o"
    opts=(-fvisibility=hidden)
    if [[ "$f" == *.mm ]]; then opts+=(-fobjc-arc); fi
    clang++ -target arm64-apple-macos14.0 -O3 -std=c++17 -DNDEBUG -I"$core/include" \
        "${opts[@]}" -c "$f" -o "$obj"
    objs+=("$obj")
done
for name in "${deps[@]}"; do objs+=("$lib/$name.o"); done
swiftc -target arm64-apple-macos14.0 -parse-as-library -swift-version 5 -O -whole-module-optimization \
    -package-name BaselineBench -module-name KVProbe -module-cache-path "$out/Modules" \
    -I "$lib" -I "$out/headers" -Xcc "-I$dep/mlx-swift/Source/Cmlx/include" \
    "$kit/Oscilla.swift" "$kit/PromptReader.swift" "$kit/../oscilla/Command.swift" "${objs[@]}" \
    -Xlinker -dead_strip -Xlinker -rpath -Xlinker /usr/lib/swift -lc++ \
    -framework Foundation -framework Metal -framework Accelerate -o "$out/oscilla"
shasum -a 256 stage.json build-inputs.json oscilla

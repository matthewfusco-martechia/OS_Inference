#!/bin/bash
set -eu
cd "$(dirname "$0")"
root="$PWD"
src="${OSCILLA_PACKAGES:?Set OSCILLA_PACKAGES to the absolute cached native Packages directory}"
outdir="$root/../../.build-inkling"
mkdir -p "$outdir"
cd "$outdir"
if [[ ! -e scratch.path ]];then
 work=$(mktemp -d /private/tmp/osc-inkling-XXXXXXXX)
 echo "$work" >scratch.path
 mkdir -p "$work/Packages/OsaurusCore/.build"
 (
 cd "$src"
 cp -cR OsaurusNetworking OsaurusRepository Vendor "$work/Packages/"
 cd OsaurusCore
 cp -cR ./* "$work/Packages/OsaurusCore/"
 cp -cR .build/{artifacts,checkouts,prebuilts,repositories,workspace-state.json} "$work/Packages/OsaurusCore/.build/"
 )
fi
work=$(cat scratch.path)
checkout="$work/Packages/OsaurusCore/.build/checkouts/vmlx-swift"
python3 "$root/inject.py" "$checkout"
cd "$work/Packages/OsaurusCore"
if ! grep -q OsloSpec Package.swift;then
python3 - <<'PY'
from pathlib import Path
p=Path('Package.swift')
s=p.read_text()
i=s.index('        .executableTarget(name: "OscillaEngine"')
p.write_text(s[:i]+'''        .executableTarget(name: "OsloSpec", dependencies: [
            .product(name: "MLX", package: "vmlx-swift"),
            .product(name: "MLXLLM", package: "vmlx-swift"),
            .product(name: "MLXLMCommon", package: "vmlx-swift"),
            .product(name: "VMLXTokenizers", package: "vmlx-swift"),
        ],path:"OsloSpec"),
'''+s[i:])
PY
fi
sed -i '' 's/"OscillaCLI", "DesignLibraryTests"/"OscillaCLI", "OsloSpec", "DesignLibraryTests"/' Package.swift
mkdir -p OsloSpec
cp "$root/Bench.swift" OsloSpec/
swift build --disable-automatic-resolution --product OsloSpec -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG -j 10 >"$outdir/swift.log" 2>&1
out="$work/Packages/OsaurusCore/.build/out/Products/Release"
runtime="${OSCILLA_INKLING_RUNTIME:-$outdir/runtime}"
mkdir -p "$runtime"
name=InklingBench
cp -c "$out/OsloSpec" "$runtime/$name.new"
mv "$runtime/$name.new" "$runtime/$name"
for bundle in "$out"/*.bundle; do
 cp -cR "$bundle" "$runtime/"
done

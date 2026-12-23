#!/bin/bash
# Run from pbench as ec2-user under the pilot's inference lock. Keep both
# the original reference and the overnight builds untouched.
set -euo pipefail
v=$1
[[ "$v" =~ ^day[a-z0-9]+$ ]]
p="fast$v"
test ! -e "$v"
test ! -e "$p"
test ! -e "$p"diag
test -x ref/oscilla
cp -cR fastfreshg2 "$p"
cp "source$v/M4Plan.swift" "$p/Apps/BaselineBench/Sources/OscillaSessionKit"
cp "source$v/HiddenPack.swift" "$p/Apps/BaselineBench/Sources/OscillaSessionKit"
cp "source$v/LayerSchedule.swift" "$p/Apps/BaselineBench/Sources/OscillaSessionKit"
cp "source$v/Tiles.swift" "$p/Apps/BaselineBench/Sources/OscillaSessionKit"
cp "source$v/AttentionTiles.swift" "$p/Apps/BaselineBench/Sources/OscillaSessionKit"
cp "source$v/SplitWeights.swift" "$p/Apps/BaselineBench/Sources/OscillaSessionKit"
python3 -I -B -S "source$v/attention_source.py" "$p"
python3 -I -B -S - "$p" <<'PY'
from pathlib import Path
import sys
source=Path("quickfreshg2/.build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/gemm.cpp").read_text()
text=source.split('R"preamble(',1)[1].split(')preamble"',1)[0]
assert 'struct GEMMKernel' in text
(Path(sys.argv[1])/"gemm.h").write_text(text)
PY
if [ "${CHECK_DIRECT_KERNEL:-1}" = 1 ]; then
swiftc -swift-version 5 -parse-as-library -O -I lib -I headers/c -I headers/Cmlx -I headers/shims \
    -target arm64-apple-macos14.0 "source$v/HiddenPack.swift" "source$v/SplitWeights.swift" "source$v/check_hidden.swift" \
    lib/*.o -lc++ -framework Metal -framework Accelerate -Xlinker -dead_strip -Xlinker -rpath \
    -Xlinker /usr/lib/swift -o "meter/check$v"
"meter/check$v" >"source$v/hidden.log" 2>&1 || { head -30 "source$v/hidden.log"; exit 1; }
cat "source$v/hidden.log"
fi
python3 -I -B -S "source$v/stage.py" "$p"
cp -cR "$p" "$p"diag
(cd "$p"diag && git apply ../fastnight2/audit.patch)
for variant in "$v" "$v"diag; do
    test ! -e "$variant"
    sed "s/fastfreshg2/fast$variant/g;s/-swift-version 5/-swift-version 5 -Xcc -DACCELERATE_NEW_LAPACK/" buildfreshg2.sh >"build$variant.sh"
    /bin/bash "build$variant.sh" "$variant" >"$variant.log" 2>&1 || {
        head -60 "$variant.log" |cut -c1-240
        exit 1
    }
    "$variant/oscilla" --help | grep -- 'grouped-prefill'
    cp "fast$variant/gemm.h" "$variant"
    cp "fast$variant"/attention.{h,inc} "$variant"
    shasum -a 256 "$variant/oscilla"
    (cd "$variant" && shasum -a 256 gemm.h attention.h attention.inc > kernels.sha256)
done
date -u

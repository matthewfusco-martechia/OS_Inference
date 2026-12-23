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
    shasum -a 256 "$variant/oscilla"
done
date -u

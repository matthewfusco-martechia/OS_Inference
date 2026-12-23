#!/bin/bash
# From pbench as the benchmark user, under the single inference lock.
set -euo pipefail
bucket=$1
test -d ../results/attention3
test -x dayp/oscilla
for build in daymem dayspeed daymix; do
    (cd "source$build" && shasum -c staged.sha256 >/dev/null)
    bash "source$build/build.sh" "$build" >"source$build/build.log" 2>&1 || {
        tail -26 "source$build/build.log" | cut -c1-180
        exit 1
    }
    echo "Built and checked $build"
done
cd ../qwen
python3 -I -B -S ../pbench/attention3/layer_profile.py "$bucket" \
    dayp:attnclip:768:6:before \
    daymem:attnclip:768:6 \
    dayspeed:attnspeed:768:6 \
    daymix:attnspeedw:768:6 \
    dayspeed:attnspeedw:768:6 \
    daymix:attnspeed:768:6 \
    dayp:attnclip:768:6:after

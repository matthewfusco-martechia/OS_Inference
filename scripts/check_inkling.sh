#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p .build-inkling
xcrun clang++ -std=c++17 -Wall -Wextra -Werror -ISources/OscillaEngine/include -ISources/OscillaEngine \
  tests/inkling_session.cpp Sources/OscillaEngine/Inkling/Generate.cpp -o .build-inkling/session-test
.build-inkling/session-test
python3 -I tests/inkling_trials.py
xcrun -sdk macosx metal -std=metal3.2 -x metal -c Sources/OscillaEngine/Inkling/Experts.metal.inc -o .build-inkling/test.air

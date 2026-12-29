#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test "$OS_CORE_QUEUE" = 1 && test "$OS_LOCAL_M5_QUEUE" = 1 && test "$OS_REQUIRE_POWER" = 1
test ! -e "sme-parity" && test ! -e "metal-parity"
D=/Applications/Xcode.app/Contents/Developer
CXX="$D/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++"
SDK="$D/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
"$CXX" -std=c++17 -target arm64-apple-macos15.0 -isysroot "$SDK" -Wall -Wextra -Werror -O2 \
  -ffp-contract=off -fno-fast-math -fno-vectorize -fno-slp-vectorize -fno-modules sme.cpp -o sme-parity
"$CXX" -std=c++20 -target arm64-apple-macos26.0 -isysroot "$SDK" -Wall -Wextra -Werror -O3 \
  -fobjc-arc -fblocks -fno-modules capture.mm -framework Foundation -framework Metal -o metal-parity

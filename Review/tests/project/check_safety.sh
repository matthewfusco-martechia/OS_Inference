#!/bin/bash
# Isolated host-only test. All compiler output goes into a disposable directory.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
core=Sources/OscillaEngine
clang++ -std=c++17 -Wall -Wextra -Werror -I "$core/include" -c "$core/ProjectBudget.cpp" -o "$out/budget.o"
swiftc -swift-version 5 -package-name BaselineBench -parse-as-library -module-cache-path "$out/Modules" \
    -import-objc-header "$core/include/OscillaProjectBudget.h" \
    Apps/BaselineBench/Sources/OscillaSessionKit/ProjectStorage.swift \
    tests/project/ProjectSafetyTests.swift "$out/budget.o" -lc++ -o "$out/safety"
"$out/safety"
archive=Research/ProjectSession
clang++ -std=c++17 -Wall -Wextra -Werror -DOS_ARCHIVE_TEST -I "$archive" \
    "$archive/ArchiveIO.cpp" tests/project/ArchivePublicationTests.cpp -o "$out/publication"
"$out/publication" "$out/store"

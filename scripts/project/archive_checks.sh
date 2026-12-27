#!/bin/bash
# Offline checks for the isolated Apple archive implementation.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/../.."
out=.build/project
flags=(-DOS_PROJECT_HASH_TEST)
case "${1:-serial}" in
    serial) ;;
    parallel) flags+=(-DOS_PROJECT_PARALLEL_HASH); out="$out/parallel-hash" ;;
    *) echo "Usage: bash scripts/project/archive_checks.sh [serial|parallel]" >&2; exit 64 ;;
esac
src=Research/ProjectSession
mkdir -p "$out"
clang++ -std=c++17 -DOS_ARCHIVE_TEST -Werror -Wall -Wextra -c "$src/ArchiveIO.cpp" -o "$out/ArchiveIO.o"
swiftc "${flags[@]}" -Xcc -DOS_ARCHIVE_TEST -swift-version 5 -package-name BaselineBench -parse-as-library -module-cache-path "$out/Modules" \
    Apps/BaselineBench/Sources/OscillaSessionKit/ProjectStorage.swift "$src/CheckpointLease.swift" \
    -import-objc-header "$src/ArchiveIO.h" "$src/AppleArchive.swift" "$src/ArchiveChecks.swift" \
    "$out/ArchiveIO.o" -lc++ -o "$out/archive-checks"
"$out/archive-checks"

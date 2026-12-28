"""Compare the M5 resident-query attention kernel with and without its P×V barrier.

From pbench, with SRC pointing to the first_read scripts, run

    python3 -I -B -S "$SRC/m5_next_barrier.py" stage .
    bash barriernext/build.sh
    barriernext/bench screen > barriernext/screen.jsonl
    python3 -I -B -S "$SRC/m5_next_barrier.py" verify barriernext/screen.jsonl --phase screen

Repeat the last two steps with full after the screen passes. The resident
control keeps the midpoint barrier. The candidate retains the SIMD barrier
before P×V and the threadgroup barrier before final normalization.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys


HERE = Path(__file__).resolve().parent
VERIFIER = HERE / "m5_next_verify.py"
api = runpy.run_path(str(VERIFIER))
CONTROL = "resident"
CANDIDATE = "resident_no_pv_barrier"
METHODS = ("mlx", "token", CONTROL, CANDIDATE)
MANIFEST_PIN = "60640d9fab286c064ab7c8698e2ff731c068b06adc92ddd49fa22e7dff097eb1"
SOURCE = "M5AttentionNextSource.swift"
BRIDGE = "M5AttentionNext.swift"
BENCH = "M5AttentionNextBench.swift"


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Wrong attention input " + path.name)
    return raw.decode("utf-8")


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected attention source near " + old[:65])
    return text.replace(old, new)


# The four SIMD groups read immutable K/V and own distinct 16-row output
# tiles. Test removing only the rendezvous between the two halves of P×V.
PV_BARRIER = """        if constexpr (BV == 128) {
          if (id == 4) {
            threadgroup_barrier(mem_flags::mem_none);
          }
        }

"""


def source_pair(source, header_pin):
    prefix = '    static let resident = ###"""\n'
    suffix = '\n"""###\n}\n'
    if source.count(prefix) != 1 or not source.endswith(suffix):
        raise ValueError("Missing resident attention header")
    control = source.split(prefix)[1][:-len(suffix)]
    if sha256(control.encode()).hexdigest() != header_pin:
        raise ValueError("Different resident header")
    candidate = change(control, PV_BARRIER, "")
    if (candidate.count("threadgroup_barrier(mem_flags::mem_none);") != 1
            or candidate.count("simdgroup_barrier(mem_flags::mem_none);") != 1
            or candidate.count("otile_t::NAXFrag_t::mma(") != 1
            or "  // Normalize output\n\n  threadgroup_barrier(mem_flags::mem_none);" not in candidate):
        raise ValueError("Unexpected remaining barriers or value product")
    # Separate Metal kernel names in the bridge prevent pipeline cache
    # reuse across methods. Both dispatch the same grid and threadgroups.
    return (source[:-2] + '    static let residentNoPVBarrier = ###"""\n' + candidate + suffix,
            sha256(candidate.encode()).hexdigest())


def bridge_pair(text):
    text = change(text, 'return ["token", "vector", "resident"]',
                  "return " + json.dumps(METHODS[1:]))
    text = change(text, '''        if device == "Apple M4", ram == UInt64(24) << 30 {
            return ["token", "vector", "tile"]
        }
''', "")
    start = text.index("    private static let resident = MLXFast.metalKernel(")
    stop = text.index("    // Use the six complete", start)
    kernel = text[start:stop]
    other = change(kernel, "static let resident =", "static let residentNoPVBarrier =")
    other = change(other, '"oscilla_m5_q_resident"', '"oscilla_m5_q_resident_no_pv_barrier"')
    other = change(other, "header: M5AttentionNextSource.resident,",
                   "header: M5AttentionNextSource.residentNoPVBarrier,")
    text = text[:stop] + other + text[stop:]
    text = change(text, 'case "vector", "resident":', f'case "{CONTROL}", "{CANDIDATE}":')
    text = change(text, '        if mode == "resident" {',
                  f'''        if mode == "{CONTROL}" || mode == "{CANDIDATE}" {{
            let program = mode == "{CONTROL}" ? resident : residentNoPVBarrier''')
    return change(text, "            return resident([q, dense[0]", "            return program([q, dense[0]")


def benchmark_pair(text):
    # Check both distinct converters before timing. Both resident kernels
    # share the vector converter. Keep the fallback tests on a valid mode.
    text = change(text, 'where name != "resident"', f'where name != "{CANDIDATE}"')
    text = change(text, "The M5 resident mode uses the same conversion as vector.",
                  "The two resident modes share the same conversion.")
    if text.count('M5AttentionNext.run("vector",') != 5:
        raise ValueError("Missing probe guard cases")
    text = text.replace('M5AttentionNext.run("vector",', f'M5AttentionNext.run("{CONTROL}",')
    return change(text, "on the M5 Pro (48 GiB) or M4 (24 GiB)", "on the M5 Pro (48 GiB)")


BUILD = r'''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bin=barriernext
for b in ../qwen/Apps/BaselineBench/.build/xcode/Build/Products/Release/*.bundle; do
    test -d "$b"
    ln -sfn "../$b" "$bin/$(basename "$b")"
done
swiftc -O -whole-module-optimization -parse-as-library -swift-version 5 \
    -package-name BaselineBench -target arm64-apple-macos14.0 \
    -I lib -I headers/Cmlx -I headers/shims -I headers/c \
    "$bin/M5AttentionNextSource.swift" "$bin/M5AttentionNext.swift" "$bin/M5AttentionNextBench.swift" \
    lib/*.o -Xlinker -dead_strip -Xlinker -rpath -Xlinker /usr/lib/swift \
    -lc++ -framework Accelerate -framework Metal -o "$bin/bench"
'''


def stage(pbench):
    root = Path(pbench).resolve()
    prior, dest = root / "attnnext", root / "barriernext"
    manifest = json.loads(checked(prior / "manifest.json", MANIFEST_PIN))
    if manifest["m4_only"] or manifest["resident_tile"] != [64, 32, 128]:
        raise ValueError("Expected M5 resident-query attention")
    source = checked(prior / SOURCE, manifest["files"][SOURCE])
    bridge = checked(HERE / BRIDGE, manifest["inputs"][BRIDGE])
    bench = checked(HERE / BENCH, manifest["inputs"][BENCH])
    combined, candidate_pin = source_pair(source, manifest["resident_header_sha256"])
    files = {SOURCE: combined, BRIDGE: bridge_pair(bridge), BENCH: benchmark_pair(bench),
             "build.sh": BUILD}
    inputs = {"attnnext/manifest.json": MANIFEST_PIN, "attnnext/" + SOURCE: manifest["files"][SOURCE],
              BRIDGE: manifest["inputs"][BRIDGE], BENCH: manifest["inputs"][BENCH]}
    for script in (Path(__file__), VERIFIER):
        inputs[script.name] = sha256(script.read_bytes()).hexdigest()
    receipt = dict(device=api["M5"], methods=list(METHODS), control=CONTROL, candidate=CANDIDATE,
                   resident_tile=manifest["resident_tile"], token_body_sha256=manifest["token_body_sha256"],
                   headers_sha256={CONTROL: manifest["resident_header_sha256"], CANDIDATE: candidate_pin},
                   inputs=inputs, files={name: sha256(text.encode()).hexdigest() for name, text in files.items()})
    files["manifest.json"] = json.dumps(receipt, indent=2) + "\n"
    dest.mkdir()
    for name, text in files.items():
        with (dest / name).open("x", encoding="utf-8") as out:
            out.write(text)
    return receipt


def verify(path, phase):
    # Use the exact same order, dimensions, BF16 checks and memory accounting.
    report = api["replay"](path, phase, api["M5"], "attention", METHODS, api["attention_cases"])
    report.update(control=CONTROL, candidate=CANDIDATE)
    # replay strips raw times. Recover the paired timings only from the
    # very same bytes to expose a direct comparison against resident.
    raw = Path(path).read_bytes()
    api["check"](sha256(raw).hexdigest() == report["sha256"], "changed probe records")
    rows = []
    for line, shape in zip(raw.splitlines(), report["by_shape"]):
        trials = api["parse"](line)["trials"]
        times = {k: [t["ns"] for t in trials if t["method"] == k] for k in (CONTROL, CANDIDATE)}
        medians = shape["median_ns"]
        shape["saved_vs_resident_pct"] = api["savings"](medians[CONTROL], medians[CANDIDATE])
        rows.append(dict(shape, times=times))
    for length, summary in [(None, report["summary"]), *report["lengths"].items()]:
        group = rows if length is None else [r for r in rows if r["n"] == int(length)]
        direct = api["summarize"](group, (CONTROL, CANDIDATE))
        summary["vs_resident"] = direct["vs_resident"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("stage")
    build.add_argument("pbench", type=Path)
    replay = actions.add_parser("verify")
    replay.add_argument("path", type=Path)
    replay.add_argument("--phase", required=True, choices=("screen", "full"))
    args = parser.parse_args()
    try:
        result = stage(args.pbench) if args.action == "stage" else verify(args.path, args.phase)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.action == "verify" and not result["exact"]:
            sys.exit("DISQUALIFIED   BF16 mismatch or nonfinite output")
    except (OSError, ValueError, LookupError, ArithmeticError, TypeError, AttributeError) as exc:
        sys.exit("INVALID   " + str(exc))

"""CPU turnover evidence at scale 1:512, independently checked at full byte geometry."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
R = HERE.parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run(engine):
    base = R/"ProjectReservationTransition"
    cold = R/"ProjectColdAdmission"
    env = R/"ProjectMemoryEnvelope"
    routes = R/"ProjectRouteEvidence"
    geometry = R/"ProjectTightCache/geometry.py"
    for path, expected in {
        base/"Transition.h": "cb7eeac2a842066d9a652de6c1cf5444df9efb5b409cd855599b76225ce8b1e1",
        base/"Transition.cpp": "d09485efbc9909c7eb22344c6aaf5e6e8c83ecdaf78ea4e456acba5d219f3c1d",
        base/"test.cpp": "2c2b58d97a9c569a86d49a9b0962390b9a40fc1180b15376008f9f0808c45764",
        geometry: "11f0d9b7947094f731e638345d7992187d5a8fa40c55aef66aa8982249926882",
        cold/"ColdAdmission.cpp": "009ea208794f349fa2f025b279a671234eb5b10070807c6709d292d37a1a88ef",
        cold/"ColdAdmission.h": "7ede7ccb0e4afeeabc2e326fd531fabcd57be257477662998a288fbdfe6f9a60",
        cold/"ColdSlots.h": "cac151ce4ba601db5d086241978693413cb6160e944b61d191b6c675847508db",
        env/"MemoryEnvelope.h": "b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
        env/"MemoryEnvelope.cpp": "4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
        routes/"Evidence.h": "28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
        engine/"ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
        engine/"include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
    }.items():
        check(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == expected,
              "unexpected dependency " + path.name)
    source = (base/"test.cpp").read_text()
    fixture = source[source.index("constexpr Bytes MiB"):source.index("Release receipt(")]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        cache = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp+"/modules")
        (Path(tmp)/"Inputs.h").write_text(fixture)
        target = Path(tmp)/"test"
        subprocess.run(["c++", "-std=c++17", "-pthread", "-O1", "-Wall", "-Wextra",
                        "-Werror", "-pedantic", "-I", tmp, "-I", engine/"include",
                        "-I", base, "-I", cold, "-I", routes, "-I", env,
                        HERE/"test.cpp", HERE/"Turnover.cpp", base/"Transition.cpp",
                        cold/"ColdAdmission.cpp", env/"MemoryEnvelope.cpp",
                        engine/"ProjectBudget.cpp", "-o", target],
                       check=True, cwd=tmp, env=cache)
        lines = subprocess.check_output([target], cwd=tmp, env=cache, text=True, timeout=20)
    return audit(lines.splitlines(), runpy.run_path(str(geometry))["model"])


def full(pitch, active):
    widths = (64, 4, 4, 64, 4, 4)
    payload = occupied = 0
    for _ in range(40):
        for width in widths:
            plane = 8*pitch*width
            check(plane % 16384 == 0 and plane < 1 << 32, "plane alignment or extent")
            payload += plane
            for head in range(8):
                start = head*pitch*width
                end = start+active*width
                check(start < end <= (head+1)*pitch*width <= plane, "head overlap")
                occupied += end-start
    check(occupied == 46080*active and payload == 46080*pitch, "aggregate bytes")
    return payload


def audit(lines, model):
    check(len(lines) == 3 and lines[-1].startswith("checks "), "incomplete checks")
    result = dict(assertions=int(lines[-1].split()[1]), authority=False, simulated=True,
                  scale=512, requests=[])
    for n, line in zip((8192, 32704), lines[:2]):
        actual_n, copied, peak, final, *steps = map(int, line.split())
        ref = model(n)
        start = ((n+64+511)//512)*512
        grown = ((n+512+64+1024+511)//512)*512
        check(n == actual_n and start == ref["tight"]["pitch"]
              and grown == ref["continuation_example"]["grown_pitch"], "pitch")
        old = full(start, n+63)
        new = full(grown, n+63)
        check(start < n+512+64 <= grown, "continuation")
        chat = 2560*46080
        expected = []
        for i in range(40):
            before = chat + ((40-i)*old + i*new)//40
            overlap = before + new//40
            expected.extend((before, overlap, overlap-old//40))
        check(expected == [value*512 for value in steps], "transition live bytes")
        check(peak*512 == max(expected) == new+old//40+chat
              and final*512 == new+chat and peak*512 <= 2560 << 20, "peak or final")
        check(copied == (n+63)//512*46080, "active comparison extent")
        result["requests"].append(dict(
            n=n, scaled_checked_bytes=copied, scaled_peak_bytes=peak, layers=40,
            full_geometry=dict(active_rows=n+63, tight_pitch=start, grown_pitch=grown,
                               chat_bytes=chat, atomic_peak_bytes=old+new+chat,
                               serial_peak_bytes=peak*512, final_bytes=final*512)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=R.parent/"Sources/OscillaEngine")
    print(json.dumps(run(p.parse_args().engine.absolute()), sort_keys=True))

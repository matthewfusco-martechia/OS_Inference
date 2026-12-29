"""Cross-check pure C++ transition examples against the one-shot G64 geometry."""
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


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def review(engine):
    cold = R/"ProjectColdAdmission"
    env = R/"ProjectMemoryEnvelope"
    routes = R/"ProjectRouteEvidence"
    geometry = R/"ProjectTightCache/geometry.py"
    for path, expected in {
        geometry: "11f0d9b7947094f731e638345d7992187d5a8fa40c55aef66aa8982249926882",
        cold/"ColdAdmission.cpp": "009ea208794f349fa2f025b279a671234eb5b10070807c6709d292d37a1a88ef",
        cold/"ColdAdmission.h": "7ede7ccb0e4afeeabc2e326fd531fabcd57be257477662998a288fbdfe6f9a60",
        cold/"ColdSlots.h": "cac151ce4ba601db5d086241978693413cb6160e944b61d191b6c675847508db",
        env/"MemoryEnvelope.h": "b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
        env/"MemoryEnvelope.cpp": "4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
        routes/"Evidence.h": "28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
        engine/"ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
        engine/"include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98"
    }.items():
        check(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == expected,
              "unreviewed dependency " + path.name)
    g = runpy.run_path(str(geometry))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        cache = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp+"/modules")
        target = Path(tmp)/"arithmetic"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        "-I", engine/"include", "-I", cold, "-I", routes, "-I", env,
                        HERE/"test.cpp", HERE/"Transition.cpp", cold/"ColdAdmission.cpp",
                        env/"MemoryEnvelope.cpp", engine/"ProjectBudget.cpp", "-o", target],
                       check=True, cwd=tmp, env=cache)
        lines = subprocess.check_output([target], cwd=tmp, env=cache, text=True).splitlines()
    check(len(lines) == 3 and lines[2].startswith("checks "), "incomplete checks")
    report = dict(assertions=int(lines[2].split()[1]), authority=False, simulated=True, requests=[])
    for n, raw in zip((8192, 32704), lines[:2], strict=True):
        ref = g["model"](n)
        old = ref["tight"]["allocated"]
        new = ref["continuation_example"]["grown_pitch"] * g["ROW"]
        steps = [((40-i)*old + (i+1)*new)//40 for i in range(40)]
        chat = g["CHAT"]
        expected = [n, ref["stock"]["projected_kv"], old+chat, new+chat,
                    old+new+chat, max(steps)+chat]
        check(list(map(int, raw.split())) == expected, "C++ and G64 geometry disagree")
        report["requests"].append(dict(zip(
            ("n","stock","tight","grown","full_overlap","one_layer_overlap"), expected, strict=True)))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, default=R.parent/"Sources/OscillaEngine")
    print(json.dumps(review(p.parse_args().engine.absolute()), sort_keys=True))

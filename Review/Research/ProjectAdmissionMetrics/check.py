"""Link a C caller to the C++17 adapter and the two pinned CPU planners."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ProjectMemoryEnvelope"
CALLER = """
#include "AdmissionMetrics.h"
OscMetricResult c_caller(const OscMetricCall *live, const OscMetricBounds *bounds) {
    return osc_observe_memory(live, bounds);
}
"""


def check(engine):
    for path, pin in {
        engine / "ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
        engine / "include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
        BASE / "MemoryEnvelope.cpp": "4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
        BASE / "MemoryEnvelope.h": "b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
    }.items():
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("changed dependency " + path.name)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        env = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp+"/cache")
        obj, exe = Path(tmp)/"caller.o", Path(tmp)/"test"
        opts = ["-Wall", "-Wextra", "-pedantic", "-Werror", "-I", HERE, "-I", BASE, "-I", engine/"include"]
        subprocess.run(["cc", "-std=c11", *opts, "-x", "c", "-c", "-", "-o", obj],
                       input=CALLER.encode(), env=env, check=True)
        subprocess.run(["c++", "-std=c++17", *opts, engine/"ProjectBudget.cpp", BASE/"MemoryEnvelope.cpp",
                        HERE/"AdmissionMetrics.cpp", HERE/"test.cpp", obj, "-o", exe], env=env, check=True)
        subprocess.run([exe], env=env, check=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=HERE.parents[1]/"Sources/OscillaEngine")
    check(parser.parse_args().engine)

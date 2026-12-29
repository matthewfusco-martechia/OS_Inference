"""Recreate the profiles, build an isolated CPU harness and exercise both paths."""
from argparse import ArgumentParser
from hashlib import sha256
import os
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
R = HERE.parent
ENVELOPE = R / "ProjectMemoryEnvelope"
METRICS = R / "ProjectAdmissionMetrics"
DATA = R / "ProjectRouteEvidence"


def receipts(g):
    plan, ref, data, v, score = g["L"]["inputs"]()
    g["profiles"](plan, ref, data, v, score)
    for name in plan["schedule"]:
        task, arm, n, rep = name.split("-")
        if task == "audit":
            continue
        r = data[name]["row"]
        spec = plan["variants"][n][arm]
        actual = dict(spec, binary=r["binary_sha256"], settings=r["settings"], headers=r["headers"])
        build, binary, config = g["route"](actual)
        if actual != spec:
            raise ValueError("mismatched build")
        marker = json.dumps(r["marker"], separators=(",",":"), allow_nan=False).encode()
        items = (("8192","32704").index(n), ("original","current").index(arm),
                 ("dictionary","logbook").index(task), int(rep)-1, r["prompt_sha256"],
                 r["tokens_sha256"], sha256(marker).hexdigest() if r["marker"] else "-",
                 binary,config,build,r["cache_allocated_bytes"],r["reused_tokens"],
                 len(r["token_ids"]),g["ns"](r["ttft_s"]))
        yield " ".join(map(str,items))+"\n"


def check(engine):
    engine = engine.resolve(strict=True)
    for path, pin in {
        engine/"ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
        engine/"include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
        ENVELOPE/"MemoryEnvelope.cpp": "4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
        ENVELOPE/"MemoryEnvelope.h": "b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
        METRICS/"AdmissionMetrics.cpp": "87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
        METRICS/"AdmissionMetrics.h": "4a60b8472d7235d40b2e95a3f5c155cb9772c1d497b3a38b8cd3b78e6b787f6f",
        DATA/"Evidence.h": "28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
    }.items():
        if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("changed dependency " + path.name)
    g = runpy.run_path(str(DATA/"generate.py"))
    if g["generate"]() != (DATA/"Evidence.h").read_bytes():
        raise ValueError("archived route drift")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        env = dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache")
        exe = Path(tmp)/"checks"
        opts = ["-Wall","-Wextra","-pedantic","-Werror","-std=c++17",
                "-I",METRICS,"-I",ENVELOPE,"-I",DATA,"-I",engine/"include"]
        subprocess.run(["c++",*opts,engine/"ProjectBudget.cpp",ENVELOPE/"MemoryEnvelope.cpp",
                        METRICS/"AdmissionMetrics.cpp",HERE/"Policy.cpp",HERE/"test.cpp",
                        "-o",exe],env=env,check=True)
        subprocess.run([exe],input="".join(receipts(g)),text=True,env=env,check=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=R.parent/"Sources/OscillaEngine")
    check(parser.parse_args().engine)

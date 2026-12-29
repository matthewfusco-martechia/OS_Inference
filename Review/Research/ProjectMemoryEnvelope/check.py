"""Compile only the standalone CPU test and match its eight cases to sealed KV charges."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENGINE = {
    "ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    "include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
}
SEALED = {
    8192: "c637d3765b8ee196ee8a838a1431ee1439499c410db15d327117e437f57f5516",
    32704: "1b664e8e77a9711f4393c59761f037bf63887ed9b365628a9af52cf5d3cf61c5",
}


def read(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("source or evidence changed in " + path.name)
    return raw


def vectors():
    for n, stamp in SEALED.items():
        folder = ROOT / f"docs/prefill/project-cycle2/evidence/c-smoke-{n}-01/data"
        registry = json.loads(read(folder / "registry.json", stamp))
        for i in (9, 11, 12, 10):
            key = f"{i:02}.json"
            row = json.loads(read(folder / key, registry["files"][key]))
            a, b, t = row["events"]
            denial = a["deferral"]
            values = [e["admission"]["required"] for e in (a, b, t)]
            values.append(denial["admission"]["required"] if denial else 0)
            values.append((b if a["priority"] else t)["allocated_bytes"])
            if any(v % 46080 for v in values):
                raise ValueError("incompatible KV row")
            mode = f'{int(a["share"])}{int(a["priority"])}'
            yield " ".join([str(n), mode, *(str(v // 46080) for v in values)])


def check(engine):
    engine = engine.resolve(strict=True)
    for name, pin in ENGINE.items():
        read(engine / name, pin)
    expected = list(vectors())
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        binary = Path(temp) / "test"
        env = dict(os.environ, TMPDIR=temp, CLANG_MODULE_CACHE_PATH=str(Path(temp) / "cache"))
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        "-I", engine / "include", engine / "ProjectBudget.cpp",
                        HERE / "MemoryEnvelope.cpp", HERE / "test.cpp", "-o", binary], check=True, env=env)
        output = subprocess.check_output([binary], text=True, env=env).splitlines()
    if output[:-1] != expected or not output[-1].startswith("PASS "):
        raise ValueError("C++ charges differ from sealed admission records")
    return output[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "Sources/OscillaEngine")
    print(check(parser.parse_args().engine))

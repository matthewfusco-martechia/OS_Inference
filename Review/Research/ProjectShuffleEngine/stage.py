"""Re-link one disposable, ordinary oscilla CLI with an optional decode merge."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "ProjectFollowUpReview/stage.py"
MICRO = HERE.parent / "ProjectShuffledMerge/screen.py"
OLD = ROOT / "docs/prefill/project-cycle2/evidence/shuffle-01/data"
BASE_PIN = "de95e4a892a7806b62c144ca9e8360a0ec5f797d0295a2f5c5c2cf69f9fbb36c"
MICRO_PIN = "6b8840f8447bd72eadc7fba025270364402a33741ac6ffb0f176a5dafda41310"
PLAN = "891402d6d0704210aab3d9eac18483527a9a67748b81dcf49c0090b44aabdcd9"
EVIDENCE = "c511aff7b1b31e655e783989b47c073756b565fb5a8ba3b27845f854af4ae794"
NATIVE = "a21dc7fac2ce96e5e376af82a3367e11bbeb2167"
STOCK = "717fd8541c5a3796603cdd71f05c0baac86778bb9b5bf49734859a80ada122bc"
CORE = "Sources/OscillaEngine/"
CORE_PIN = "87fe782de7ac3beb452e5dcfcedd46b3d8d97760041b9bdad1b69f8a10dab466"
BACKEND = "Metal/MetalBackend.mm"
COMPILE = ["Checkpoint.mm", "Engine.cpp", "ProjectBudget.cpp", "ProjectPrefix.cpp", BACKEND]
OBJECTS = [Path(k).name + ".o" for k in COMPILE]
EXTRA = {
    "OscillaSessionKit.o": "2ea100c2656e8126035fd05e879020089f3bd118329a5d22238409b06c1842f3",
    "OscillaSessionKit.swiftmodule/arm64-apple-macos.swiftmodule":
        "d79ea8a391691a6727e48b959425b5add4f9765c198ce090d7c8c23eb3199c0b",
}
ENGINE = dict(schema=1, exe="oscilla",
              shader="c6f90042469c32922f203550edface596241a8f9edce7b65dc123fdabde99f35",
              inputs="9d39ead125f7779d0d953141a832d6fef20b7082283facb39a43f6231142e759",
              backend="d4c683888f5f7c4f95facd087a267ccb1bcadbb3b8bee6d335581ad513fe9fb9",
              stage="60a686e80ba84b8010938259486009861f106ed5b7fd8589db02c927d0add5f8")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    require(not path.is_symlink() and path.is_file(), "unsafe file " + path.name)
    return path.read_bytes()


def helper(path, pin):
    require(digest(read(path)) == pin, "changed dependency " + path.name)
    return runpy.run_path(str(path))


def check_receipt(obj):
    """Only the sanitized receipt and this file are required for offline metadata checks."""
    require(type(obj) is dict and set(obj) == set(ENGINE) | {"objects", "binary"}
            and compact({k: obj[k] for k in ENGINE}) == compact(ENGINE), "different overlay")
    require(type(obj["objects"]) is dict and set(obj["objects"]) == set(OBJECTS), "native link inputs")
    hashes = [obj["binary"], *obj["objects"].values()]
    require(all(type(x) is str and re.fullmatch("[a-f0-9]{64}", x) and x != "0"*64 for x in hashes)
            and len(set(hashes)) == len(hashes) and STOCK not in hashes, "missing or duplicate object")
    return obj


def marker(raw, requested, n, limit):
    require(type(requested) is bool and (n, limit) in ((16384,64), (32768,64), (42,450)),
            "unexpected route audit")
    active = n == 16384
    ref = dict(schema=1, requested=requested, available=True, steps=limit-1,
               eligible=63 if active else 0, first=16385 if active else 0, last=16447 if active else 0,
               shuffled=2520 if active and requested else 0, fallback=0)
    require(raw == b"OS_SHUFFLE " + compact(ref) + b"\n", "absent or different physical route")
    return ref


def once(s, before, after):
    require(s.count(before) == 1, "unrecognized native body")
    return s.replace(before, after)


def transform(native, shader, overlay):
    require(digest(shader) == ENGINE["shader"] and b')shuffle"' not in shader, "unqualified shader")
    injected = once(overlay.decode(), "@SHADER@", shader.decode())
    text = once(native.decode(), "#include <array>", """#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>""")
    text = once(text, "    Params defaults{};", "    Params defaults{};\n" + injected)
    text = once(text, "            compile(source);", "            compile(source);\n            prepareShuffle();")
    text = once(text, "        if (!failure.empty()) throw std::runtime_error(failure);",
                """        if (!failure.empty()) throw std::runtime_error(failure);
        emitShuffle();""")
    text = once(text, "        Command cb = [queue commandBuffer];", """        const bool eligible = eligibleShuffle(*p, step);
        const bool useShuffle = shuffleRequested && eligible && shuffledMerge != nil;
        Pipeline selectedMerge = useShuffle ? shuffledMerge : pass2;
        Command cb = [queue commandBuffer];""")
    call = "dispatch(pass2, {partials,sums,maxima,att,PARAM(blocks),PARAM(zero)}, size(c.heads),size(1024));"
    text = once(text, call, call.replace("pass2,", "selectedMerge,") + """
                if (shuffleAudit) auditShuffled += static_cast<unsigned>(selectedMerge == shuffledMerge);""")
    text = once(text, "        [cb commit];", """        [cb commit];
        if (shuffleAudit) {
            ++auditSteps;
            if (eligible) {
                if (!auditEligible) auditFirst = p->count;
                ++auditEligible;
                auditLast = p->count;
                if (shuffleRequested && !useShuffle) ++auditFallback;
            }
        }""")
    return text.encode()


def inventory(h):
    """Digest keys are relative to the native checkout and never serialized as host paths."""
    files = h["inventory"]()
    require(h["NATIVE_PIN"] == NATIVE and digest(compact(files)) == h["INPUTS_PIN"], "Release drift")
    for k, pin in EXTRA.items():
        f = h["LIB"] / k
        require(h["digest"](f) == pin, "changed Release session")
        files[str(f.relative_to(h["NATIVE"]))] = pin
    for path, pin in [(h["STOCK"], h["STOCK_PIN"]), (h["FIXTURE"], h["FIXTURE_PIN"])]:
        require(h["digest"](path) == pin, "changed stock CLI or fixture")
        files[str(path.relative_to(h["NATIVE"]))] = pin
    require(all(not (h["NATIVE"]/k).is_symlink() for k in files), "symlinked Release input")
    return files


def compose():
    h = helper(BASE, BASE_PIN)
    micro = helper(MICRO, MICRO_PIN)
    trial = micro["replay"](OLD, PLAN, EVIDENCE)
    require(trial["allow_full_comparison"] and trial["variant"] == "osc_merge_shuffle",
            "unqualified operator")
    parent = micro["G"]
    probe = parent["files"](h["NATIVE"])
    require(digest(parent["manifest"](probe)) == micro["STAGE"], "changed trial inputs")
    core = {str(p.relative_to(h["NATIVE"])): read(p) for p in (h["NATIVE"]/CORE).rglob("*") if p.is_file()}
    require(digest(compact({k:digest(v) for k,v in core.items()})) == CORE_PIN, "native code drift")
    cmd = read(h["BENCH"] / "Sources/oscilla/Command.swift")
    require(digest(cmd) == h["SOURCE"]["oscilla/Command.swift"], "changed CLI")
    inputs = digest(compact(inventory(h)))
    overlay = read(HERE / "Shuffle.inc")
    files = {"src/"+k[len(CORE):]:v for k,v in core.items()}
    files["src/"+BACKEND] = transform(core[CORE+BACKEND], probe["shuffled.metal"], overlay)
    files["Command.swift"] = cmd
    files["headers/module.modulemap"] = b'''module OscillaEngine {header "../src/include/OscillaEngine.h" export *}
module yyjson {header "yyjson.h" export *}
module _NumericsShims {header "_NumericsShims.h" export *}
'''
    links = {k:h["LIB"]/k for k in h["BUNDLES"]}
    for name in ("yyjson", "_NumericsShims"):
        path = h["HEADERS"][name]
        links["headers/"+path.name] = path
    release = [name+".o" for name in h["OBJECTS"] if name != "OscillaEngine"] + ["OscillaSessionKit.o"]
    files["stage.json"] = compact(dict(schema=1, source=NATIVE, core=CORE_PIN, inputs=inputs,
            stock=h["STOCK_PIN"], helpers=[BASE_PIN,MICRO_PIN], shader=ENGINE["shader"],
            plan=PLAN, evidence=EVIDENCE, overlay=digest(overlay), objects=OBJECTS, release=release,
            files={k:digest(v) for k,v in files.items()}, links=sorted(links))) + b"\n"
    expected = dict(ENGINE, inputs=inputs, backend=digest(files["src/"+BACKEND]), stage=digest(files["stage.json"]))
    require(expected == ENGINE, "unknown stage " + compact(expected).decode())
    return files, links, [h["LIB"]/k for k in release], h


def slot_path(slot):
    path = Path(slot).absolute()
    require(path.resolve() == path and path.parent == ROOT / ".build"
            and re.fullmatch("[a-z0-9-]+", path.name), "use a direct .build/NAME in the coordinator")
    return path


def verify_files(slot, files, links):
    for name, data in files.items():
        f = slot/name
        require(f.resolve() == f and read(f) == data, "staged file drift")
    for name, origin in links.items():
        f = slot/name
        require(f.parent.resolve() == f.parent and f.is_symlink() and f.resolve(strict=True) == origin,
                "wrong module or bundle")


def check(slot):
    slot = slot_path(slot)
    files, links, _, h = compose()
    verify_files(slot, files, links)
    expected = set(files) | set(links) | {"oscilla", "build.json"} | {"objects/"+k for k in OBJECTS}
    require({str(p.relative_to(slot)) for p in slot.rglob("*") if p.is_symlink() or not p.is_dir()} == expected,
            "unexpected build inventory")
    obj = {k:digest(read(slot/"objects"/k)) for k in OBJECTS}
    exe = slot/"oscilla"
    require(not exe.is_symlink() and exe.is_file() and os.access(exe,os.X_OK), "missing CLI")
    receipt = check_receipt(dict(ENGINE, binary=h["digest"](exe), objects=obj))
    require(read(slot/"build.json") == compact(receipt)+b"\n", "unrecognized compiled outputs")
    return receipt


def build(slot):
    require(os.getenv("OS_CORE_QUEUE") == os.getenv("OS_LOCAL_M5_QUEUE") == "1", "exclusive launcher required")
    slot = slot_path(slot)
    files, links, release, h = compose()
    slot.mkdir(mode=0o700)
    for name, data in files.items():
        dest = slot/name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    for name, origin in links.items():
        (slot/name).symlink_to(origin)
    verify_files(slot, files, links)
    (slot/"objects").mkdir(mode=0o700)
    target = ["-target", "arm64-apple-macos14.0"]
    with tempfile.TemporaryDirectory(dir=slot) as tmp:
        env = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp)
        for src, obj in zip(COMPILE, OBJECTS, strict=True):
            arc = ["-fobjc-arc", "-fblocks"] if src.endswith(".mm") else []
            subprocess.run(["/usr/bin/clang++", *target, "-std=c++17", "-DNDEBUG", "-O3", "-fvisibility=hidden",
                            *arc, "-I", slot/"src/include", "-c", slot/"src"/src, "-o", slot/"objects"/obj],
                           env=env, cwd=slot, check=True, timeout=120)
        # The Release session module was built with this lower-case Swift package identity.
        subprocess.run(["/usr/bin/swiftc", *target, "-parse-as-library", "-swift-version", "6", "-O",
                        "-whole-module-optimization", "-package-name", "baselinebench", "-module-name", "oscilla",
                        "-module-cache-path", tmp, "-I", h["LIB"], "-I", slot/"headers",
                        "-Xcc", "-I"+str(h["CMLX"]), slot/"Command.swift",
                        *(slot/"objects"/k for k in OBJECTS), *release,
                        "-Xlinker", "-dead_strip", "-Xlinker", "-rpath", "-Xlinker", "/usr/lib/swift",
                        "-lc++", "-framework", "Foundation", "-framework", "Metal", "-framework", "Accelerate",
                        "-o", slot/"oscilla"], env=env, cwd=slot, check=True, timeout=180)
    receipt = dict(ENGINE, binary=h["digest"](slot/"oscilla"),
                   objects={k:digest(read(slot/"objects"/k)) for k in OBJECTS})
    with (slot/"build.json").open("xb") as f:
        f.write(compact(check_receipt(receipt))+b"\n")
    return check(slot)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry", "build", "check"))
    parser.add_argument("slot", type=Path, nargs="?")
    options = parser.parse_args()
    if options.mode == "dry":
        require(options.slot is None, "dry takes no directory")
        compose()
        result = ENGINE
    else:
        require(options.slot is not None, "supply the private build folder")
        result = (build if options.mode == "build" else check)(options.slot)
    print(compact(result).decode())

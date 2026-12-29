"""Pinned, disabled in-memory composition only. No build or launch path."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = ROOT/"Review/Research/ProjectGenerationInterrupt/stage.py"
RECIPE = "cefa83d386ee726d093cb1dc35e824bab9b79b5c55c202334b96c3f2fd0702d9"
PUBLIC = "348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
REFERENCE = "8a41abc2c0709b8aa931f492c7a9bec7b30b637682cbfb708c31ea94433a1c0b"
C_HEADER = "209631042e8e58c99c90b59918648a8b38b4d06c127ccc78636def355dfb8e99"
S_FRAGMENT = "ebc26d5ac42e42384e21694b3a316be20700bc964a46808e26e0cad28401526c"
RESULT = "7232e62fcd233cbd45be19627827a0820b9817f99e33f7b1b52ed4b34f0d6892"
H = "Research/ProjectSession/"
K = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
BUILD = "scripts/project/build.sh"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path, pin):
    raw = path.read_bytes()
    require(path.resolve(strict=True) == path and sha256(raw).hexdigest() == pin, "source drift")
    return raw


def recipe():
    checked(GEN, RECIPE)
    return runpy.run_path(str(GEN))


def control():
    # A separate public composition. No compatibility claim with the private pilot binary.
    g = recipe()
    raw = g["inventory"](ROOT)
    require(len(raw) == 44 and g["tree"](raw) == PUBLIC, "canonical inventory")
    f = g["transform"]
    transplant = FunctionType(f.__code__, dict(f.__globals__, BASE=PUBLIC))
    parent = transplant(raw)
    require(g["tree"](parent) == REFERENCE, "canonical generation-interrupt overlay")
    return parent


def transform(parent):
    g = recipe()
    require(g["tree"](parent) == REFERENCE, "incorrect baseline")
    files = dict(parent)
    def change(name, a, b):
        src = files[name].decode()
        require(src.count(a) == 1, name+" anchor")
        files[name] = src.replace(a,b).encode()
    def after(name, a, b):
        change(name,a,a+"\n"+b)

    change(BUILD, '== interrupt &&', '== heap-observer &&')
    after(BUILD, 'swiftflags=(-swift-version 5 -DOS_PROJECT_PROBE)',
          'swiftflags+=(-DOS_WARM_HEAP -Xcc -DOS_WARM_HEAP)')
    files[H+"ArchiveIO.h"] += checked(HERE/"Heap.h.in",C_HEADER)
    after(H+"Probe.swift","        _ = try VetoArm.selected.get()","        _ = try WarmHeap.selection()")
    after(K, "    private let tokenizer: any Tokenizers.Tokenizer", "    let warmHeap: WarmHeap")
    before = "        let native = try NativeHandle(directory)"
    change(K,before,"        let observeHeap = try WarmHeap()\n        warmHeap = observeHeap\n"+before)
    tok = "        tokenizer = try await AutoTokenizer.from(modelFolder: directory)"
    change(K,tok,"        try observeHeap.take(1)\n"+tok+"\n        try observeHeap.intervention()")
    after(K,"        model = try await native.promptModel(directory)","        try observeHeap.take(4)")
    warm = H+"WarmControl.swift"
    after(warm, "    let preload: Evidence", "    private let startup: WarmHeap")
    after(warm, "        self.mode = mode", "        startup = reader.warmHeap")
    change(warm, '        proof["reset_ns"] = now()', '        try reader.warmHeap.take(5)\n        proof["reset_ns"] = now()')
    after(warm,'        measured["arm"] = try VetoArm.selected.get().rawValue',
          '        measured["heap"] = try startup.proof()')
    files[warm] += b"\n"+checked(HERE/"Heap.swift.in", S_FRAGMENT)
    return files


def render():
    g = recipe()
    files = transform(control())
    require(g["tree"](files) == RESULT, "unapproved composition")
    return files


if __name__ == "__main__":
    print(json.dumps(dict(source=recipe()["tree"](render()),parent=REFERENCE,
                          materialized=False,authorized=False),sort_keys=True))

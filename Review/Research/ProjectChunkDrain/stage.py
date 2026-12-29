"""Single tight G64 32K slot. Only graph evaluation sites and observations change."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectTightCache"
PREVIOUS = "a2643247d991a672a83d31d7d263d972d800da7e2292ef47512f5109dcb69cf6"
TEMPLATE = "3de3d39b677c69b4844f5273f27ccfea415d3b307e6e77945e8ed14945edae3c"
NAMES = {"m5attnl": "cd32"}
SOURCE_PIN = "5c4d25bbe5744683d3c24ef2f17907292c3954de0a1515da852b4d927cbca6b1"
STAGE_PIN = "0c372642578597cebfc62e2289de923c2ee18c74d51b44bbc25dc892d0441e7a"
path = PARENT/"stage.py"
if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != PREVIOUS:
    raise ValueError("Unexpected stage parent")
S = runpy.run_path(str(path))
T, A, AC, check, digest, enc, hashes, read, once, bind = (S[k] for k in
    ("T", "A", "AC", "check", "digest", "enc", "hashes", "read", "once", "bind"))


def reader(text):
    label = "    let tightCache = TightCache()"
    text = once(text, label, label + "\n    let chunkDrain = ChunkDrain()")
    claim = "        let tight = tightCache.claim(prompt, limit, kvBits, c, reused, capacity, cache.isEmpty)"
    text = once(text, claim, claim + "\n        try chunkDrain.arm(prompt.count, tight: tight)")
    call = "input, promptCache, prefill, reused: reused, kvBits: kvBits, limit: limit"
    text = once(text, call, call + ", drain: chunkDrain")
    return once(text, "        eval(tensors)\n        guard cache.allSatisfy",
                "        eval(tensors)\n        chunkDrain.point(16, 42)\n        guard cache.allSatisfy")


def unified(text):
    text = once(text, "_ tail: Bool, _ counts: inout Counts) {",
                "_ tail: Bool, _ counts: inout Counts, _ drain: ChunkDrain, _ chunk: Int) {")
    # New iteration, so previous locals are out of scope. A slice of existing
    # layer objects, not a slice, cast or readback of any tensor.
    text = once(text, "            let cache = layers[index]", """            if chunk > 8, index > 0, index.isMultiple(of: 2) {
                drain.point(chunk, index, drain.cadence == 2) {
                    autoreleasepool {
                        let states = layers[(index - 2)..<index].flatMap { $0.innerState() }
                        eval([hidden] + states)
                        MLX.Stream.gpu.synchronize()
                    }
                }
            }
            let cache = layers[index]""")
    text = once(text, "reused: Int, kvBits: Int, limit: Int) throws -> LMInput.Text? {",
                "reused: Int, kvBits: Int, limit: Int, drain: ChunkDrain) throws -> LMInput.Text? {")
    text = once(text, """                forward(input.text[.newAxis, span].tokens, layers, modes, span.count < width, &counts)
                asyncEval(cache)""", """                let chunk = span.lowerBound / width + 1
                drain.point(chunk, 0)
                forward(input.text[.newAxis, span].tokens, layers, modes, span.count < width, &counts, drain, chunk)
                asyncEval(cache)
                drain.point(chunk, 40, chunk >= 8 && drain.cadence > 0) {
                    eval(cache)
                    MLX.Stream.gpu.synchronize()
                }""")
    return once(text, "            eval(cache)\n            return rows",
                "            eval(cache)\n            drain.point(16, 41)\n            return rows")


def generate(files):
    check(digest(enc(hashes(files))) == S["SOURCE_PIN"], "tight source inventory")
    src, dst = "sourcetc32/", "sourcecd32/"
    new = {T["CMD"]: files[T["CMD"]], dst+"ChunkDrain.swift": read(HERE/"ChunkDrain.swift.in", TEMPLATE)}
    for path, raw in files.items():
        if not path.startswith(src):
            continue
        name = path[len(src):]
        if name == "PromptReader.swift":
            raw = reader(raw.decode()).encode()
        if name == "M5Unified.swift":
            raw = unified(raw.decode()).encode()
        if name == "TimedState.swift":
            key = '            "tight_request": reader.tightCache.request,'
            raw = once(raw.decode(), key, """            "chunk_cadence": reader.chunkDrain.cadence,
            "chunk_points": try reader.chunkDrain.receipt(start),
""" + key).encode()
        new[dst+name] = raw
    return new


def sources(root):
    return generate(S["sources"](root))


def prepare(root):
    copied, old, manifest = S["prepare"](root)
    check(digest(manifest) == S["STAGE_PIN"], "tight inventory")
    new = generate({k:b for k,b in old.items() if k.endswith(".swift")})
    check(digest(enc(hashes(new))) == SOURCE_PIN, "chunk source inventory")
    pins = {k:v for k,v in json.loads(manifest)["files"].items() if k in copied}
    pins.update(hashes(new))
    recipe = read(root/"buildm5attnl.sh", T["BUILD"]["m5attnl"]).decode()
    new["buildcd32.sh"] = T["build"]("m5attnl", "cd32", recipe, pins)
    pins["buildcd32.sh"] = digest(new["buildcd32.sh"])
    return copied, new, enc(dict(schema=1, ac=AC, parent=S["STAGE_PIN"], sources=SOURCE_PIN,
                                 inputs=A["INPUTS"], template=TEMPLATE, files=pins))


def validate(build):
    check(type(build) is dict and type(build.get("binaries")) is dict, "build")
    binaries = build["binaries"]
    old = {v["binary"] for vs in T["controls"]()[0]["variants"].values() for v in vs.values()}
    old.add("acc8810c75698a458738a667ccde1cde6fa6f1139e21814edd160ec7af50a303")
    check(enc(build)==enc(dict(schema=1, stage=STAGE_PIN, sources=SOURCE_PIN, inputs=A["INPUTS"],
                                binaries=binaries)) and set(binaries)==set(NAMES)
          and all(type(h) is str and len(h)==64 and set(h)<=set("0123456789abcdef") and h!="0"*64
                  and h not in old for h in binaries.values()), "wrong chunk build")
    return build


inventory = bind(T["inventory"], NAMES=NAMES, prepare=prepare, validate=validate,
                 STAGE_PIN=STAGE_PIN, SOURCE_PIN=SOURCE_PIN)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pbench", type=Path)
    parser.add_argument("slot", type=Path, nargs="?")
    group = parser.add_mutually_exclusive_group()
    for key in ("check", "dry", "sources"):
        group.add_argument("--" + key, action="store_true")
    a = parser.parse_args()
    root = a.pbench.resolve(strict=True)
    if a.sources or a.dry:
        check(a.slot is None, "unexpected destination")
        result = digest(enc(hashes(sources(root)))) if a.sources else digest(prepare(root)[2])
        check(result==(SOURCE_PIN if a.sources else STAGE_PIN), "stage drift")
        print(result)
    else:
        check(a.slot is not None, "supply a new absolute slot")
        result = inventory(root, a.slot, not a.check)
        print(enc(result).decode().strip() if a.check else result)

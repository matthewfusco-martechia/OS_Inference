"""Disposable K32/V64 source overlay for the three already scored order-01 prompts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ORDER = "c29426ccddd7825cbc66c423bcb952186aef35d82c49963d2c9d4b5c64e0e449"
PINS = {
    "ProjectListOrder/stage.py": "7e86c40670bb5095bab0576985112c3b4073053b10c70ff0ee8a9683891b2fce",
    "ProjectActiveKV/stage.py": "3275f56aa4448b873abdd338f2ac11b0abfba39e74add1f5d9f1db19c06889a5",
    "ProjectActiveKV/ActiveKV.swift": "bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6",
}
BASE = "Sources/OscillaEngine/"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
ABI = "OscBuffer earlyKeys, OscBuffer visits, bool applyKeys"


def digest(raw):
    return sha256(raw).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def once(text, anchor, new):
    require(text.count(anchor) == 1, "changed source anchor " + anchor[:40])
    return text.replace(anchor, new)


def shader(text):
    # Preserve the stock pipeline verbatim. Only GQA5 is permitted on this fixed profile.
    start = text.index("kernel void osc_cache_attention4_gqa5(")
    close = ')metal";'
    kernel = text[start:text.index(close)]
    alternate = once(kernel, "osc_cache_attention4_gqa5", "osc_cache_attention4_tail")
    anchor = "    uint3 grid [[threadgroups_per_grid]]"
    alternate = once(alternate, anchor, """    device const ushort *tailKeys [[buffer(13)]],
    device uint *visits [[buffer(14)]], constant uint& applyKeys [[buffer(15)]],
""" + anchor)
    lookup = "        float4 key = osc_unpack_narrow(kc, ks, kb, index, lane);"
    alternate = once(alternate, lookup, lookup + """
        if (t >= 32640u && t < 32704u) {
            const uint row = group.x * 64u + (t - 32640u);
            const uint step = length - 32705u;
            const uint off = row * 128u + lane * 4u;
            if (applyKeys) {
                for (uint j = 0; j < 4; ++j)
                    key[j] = as_type<float>(uint(tailKeys[off+j]) << 16u);
            }
            if (lane == step % 32u) {
                const uint j = step / 32u;
                const uint sampleWord = applyKeys ? (as_type<uint>(key[j]) >> 16u)
                                                  : uint(tailKeys[off+j]);
                visits[step * 512u + row] = (applyKeys ? 0xa5110000u : 0xa5100000u) | sampleWord;
            }
        }""")
    return once(text, close, alternate + close)


def metal(text):
    text = once(text, "    bool packedCache = false;", """    bool packedCache = false;
    Pipeline tailAttention;
    Buffer exactKeys = nil, keyVisits = nil;
    bool selectKeys = false;""")
    a = '        attention4 = pipeline(relaxed, @"osc_cache_attention4");'
    text = once(text, a, a+'\n        tailAttention = pipeline(relaxed, @"osc_cache_attention4_tail");')
    text = once(text, "bool packed) override {", "bool packed, " + ABI + ") override {")
    text = once(text, "        packedCache = packed;", """        require(c.layers == 40 && c.kv_heads == 8 && c.heads == 40 && packed &&
                capacity == 33792 && cache.empty(), "Early key shape");
        require(earlyKeys.data ? (visits.data && earlyKeys.bytes == 5242880 && visits.bytes == 5160960)
                               : (!applyKeys && !visits.data && !earlyKeys.bytes && !visits.bytes),
                "Early key extent");
        if (earlyKeys.data) {
            exactKeys = wrap(earlyKeys.data, earlyKeys.bytes);
            keyVisits = wrap(visits.data, visits.bytes);
        }
        selectKeys = applyKeys;
        packedCache = packed;""")
    text = once(text, "        cache.clear();",
                "        exactKeys = nil; keyVisits = nil; selectKeys = false;\n        cache.clear();")
    text = once(text, "        p->position = position;", """        require(step < 63 && position == 32704 + step && packedCache, "Early key position");
        p->position = position;""")
    old = text[text.index("                dispatch(share ? attention4GQA5"):text.index("            } else if (!p->blocks)")]
    dispatch = once(old, "share ? attention4GQA5 : attention4", "tailAttention")
    dispatch = once(dispatch, "PARAM(scale)}", """PARAM(scale),
                     Ref(exactKeys, i * 131072u), Ref(keyVisits, i * 129024u),
                     (selectKeys ? PARAM(one) : PARAM(zero))}""")
    return once(text, old, """                require(share && p->blocks > 0 && p->count == position + 1, "Expected grouped decode");
                if (exactKeys) {
""" + dispatch + "                } else {\n" + old + "                }\n")


def reader(text, active, helper):
    a = "final class PromptReader {"
    text = once(text, a, a + active["HEADER"] + "    private(set) var earlyProof: [String: Any]?\n")
    text = once(text, "    init(_ packed: QuantizedKVCache) {", """    private let tail: EarlyKeys
    private let layer: Int
    init(_ packed: QuantizedKVCache, tail: EarlyKeys, layer: Int) {
        self.tail = tail
        self.layer = layer""")
    a = "        write(keys, 0, 32)"
    text = once(text, a, "        tail.capture(layer: layer, start: start, input: keys)\n" + a)
    a = "        let promptCache: [BaseKVCache]"
    text = once(text, a, """        guard prompt.count == 32704, limit == 64, width == 2044, freshKVAudit == nil
        else { throw EngineError("Expected fresh 32K reader") }
        let early = try EarlyKeys()
""" + a)
    text = once(text, "packed.map { ChunkKVCache($0) }",
                "packed.enumerated().map { ChunkKVCache($0.element, tail: early, layer: $0.offset) }")
    # Station prompt files use compact JSON without LF. Hash precisely these bytes.
    before = once(active["BEFORE"], "        encoded.append(10)\n", "").replace("@PROFILE@", "k32")
    before = once(before, "var encoded", "let encoded")
    a = "        // Cache arrays own the borrowed pointers."
    text = once(text, a, "        try early.ready()\n" + before + a)
    text = once(text, "withExtendedLifetime((tensors, sink))", "withExtendedLifetime((tensors, sink, early))")
    a = "                         first, UInt32(limit),"
    text = once(text, a, '                         early.keys, early.witness, early.mode == "bf16",\n' + a)
    a = "        guard ok else { throw EngineError() }\n"
    text = once(text, a + "        priorChunks = nil", a + active["AFTER"] +
                "        earlyProof = try early.proof(prompt: audit.promptSHA)\n        priorChunks = nil")
    return "import CryptoKit\nimport Darwin\n" + text + "\n" + helper


def overlay(files, command, active, helper):
    def edit(name, f):
        files[name] = f(files[name].decode()).encode()

    for name in ("include/OscillaEngine.h", "Engine.cpp"):
        edit(BASE + name, lambda s: once(s, "uint32_t first, uint32_t limit, OscEmit",
                                      ABI + ", uint32_t first, uint32_t limit, OscEmit"))
    edit(BASE + "Engine.cpp", lambda s: once(s, "gpu.begin(kv, capacity, first, packed);",
         """require(count == 32704 && limit == 64 && packed, "Early key request");
        gpu.begin(kv, capacity, first, packed, earlyKeys, visits, applyKeys);"""))
    edit(BASE + "Backend.hpp", lambda s: once(s, "bool packed) = 0;", "bool packed, " + ABI + ") = 0;"))
    edit(BASE + "Metal/LongContext.hpp", shader)
    edit(BASE + "Metal/MetalBackend.mm", metal)
    edit(KIT + "PromptReader.swift", lambda s: reader(s, active, helper))
    def session(s):
        a = "    package var kvAllocatedBytes: Int"
        s = once(s, a, """    package var freshKVAudit: [String: Any]? { reader.freshKVAudit }
    package var earlyProof: [String: Any]? { reader.earlyProof }
""" + a)
        a = "        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
        return once(s, a, """        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
""" + a)
    edit(KIT + "Oscilla.swift", session)
    def cli(s):
        a = '        guard env["OS_CORE_QUEUE"]'
        s = once(s, a, """        guard let mode = env["OS_EARLY_KEYS"], ["reference", "shadow", "bf16"].contains(mode)
        else { throw EngineError("Explicit key mode required") }
""" + a)
        output = active["OUTPUT"].replace("@PROFILE@", "k32").rstrip()
        return once(s, "        let output = try runTurn { ids }", output + """
        guard let marker = session.earlyProof, marker["mode"] as? String == mode,
              marker["prompt_sha256"] as? String == sha256(data)
        else { throw ActiveKV.Failure.history }
        output["early_keys"] = marker""")
    edit(command, cli)


def render(parent):
    for name, pin in PINS.items():
        path = HERE.parent/name
        require(path.resolve() == path and digest(path.read_bytes()) == pin, "helper drift")
    order = runpy.run_path(str(HERE.parent/"ProjectListOrder/stage.py"))
    active = runpy.run_path(str(HERE.parent/"ProjectActiveKV/stage.py"))
    files, prior = order["render"]("k32", Path(parent))
    require(digest(prior) == ORDER, "wrong list-order source")
    base = json.loads(prior)
    tail = HERE/"Tail.swift.in"
    require(tail.resolve() == tail, "unsafe sidecar")
    side = tail.read_bytes()
    helper = (HERE.parent/"ProjectActiveKV/ActiveKV.swift").read_bytes() + b"\n" + side
    overlay(files, order["COMMAND"], active, helper.decode())
    hashes = {k:digest(v) for k,v in files.items()}
    expected = {BASE + k for k in ("include/OscillaEngine.h", "Engine.cpp", "Backend.hpp",
                                  "Metal/MetalBackend.mm", "Metal/LongContext.hpp")}
    expected.update((KIT+"PromptReader.swift", KIT+"Oscilla.swift", order["COMMAND"]))
    require({k for k in hashes if hashes[k] != base["output"][k]} == expected, "source extent")
    manifest = dict(base, output=hashes, profile="early-k32", order_stage=ORDER,
                    generator={**base["generator"], **PINS, "ProjectEarlyRetrieval/Tail.swift.in":digest(side),
                               "ProjectEarlyRetrieval/stage.py":digest(Path(__file__).read_bytes())},
                    modes=["reference","shadow","bf16"], key_interval=[32640,32704],
                    decode_interval=[32704,32767], audit_format="oscilla-kv-v1")
    return files, (json.dumps(manifest, sort_keys=True, separators=(",", ":"))+"\n").encode()


def check(parent, slot):
    files, raw = render(parent)
    root = Path(slot).absolute()
    for name, data in {**files, "stage.json":raw}.items():
        path = root/name
        require(path.resolve() == path and path.is_file() and path.read_bytes() == data, "stage drift")
    return json.loads(raw)


def stage(parent, out=None):
    files, raw = render(parent)
    if out is not None:
        root = Path(out).absolute()
        require(root.resolve() == root and ".build" in root.parent.parts and ".." not in root.parts
                and Path(parent).resolve() not in root.parents, "new private stage required")
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in {**files,"stage.json":raw}.items():
            path = root/name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name == "build.sh" else 0o600)
                f.write(data)
    return digest(raw)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None, "--check needs --out")
        check(args.parent,args.out)
        print(digest((args.out/"stage.json").read_bytes()))
    else:
        print(stage(args.parent,args.out))

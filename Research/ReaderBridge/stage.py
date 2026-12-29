"""In-memory 8K control only. Print source fingerprints, never stage a binary."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy
from textwrap import indent

HERE = Path(__file__).resolve().parent
WAVE = HERE.parent / "ReaderWave"
ROOT = HERE.parents[1]
FROZEN = {"source.py":"ac394d87ea3a42593f2e73cb494d99ba5b9146ad014ef8b0916ba19fa5c5f29a",
          "Layer.swift.in":"0a44d84ce9e3f723e4831e97e6c277bda292dd53eebb15a51bce8781cc08efc6",
          "budget.py":"7c85bfe8284c4b06c421589d2b30175e3f2d2b076618b92878711e90188d143c"}
SHORT = "9163acb2bc7e8436d65c73c7c74300dd36fe7a626c32bc92a6f53fb799efb142"
TRANSFORMED = "0c2d371d985f25da9f67689f49475e876b1271bbbc719e6cb8811447d494381f"
CSV = "naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64"
PUBLIC = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
TIMED = "Research/ProjectTimedState/stage.py"
SWIFT = "scripts/first_read/M5Unified.swift"
EXT = "scripts/first_read/m5_extended.py"
PREREQ = {
    "Research/MixedBands/Exchange.swift.in":"ebc7070fcffede1f93894d4c948d0638cecc4a616e75dccfa75a97133bf26506",
    "Research/ShortAttentionGate/Probe.swift.in":"4576d1c38ecaee5727d6d842b93ea76a0b095a6d9f3ed8d1202ec1d63b2a0672",
    "Review/Research/ProjectTimedState/TimedState.swift.in":
        "954b923522d041e9b479628a37b0bd1bab5fcde05bf5eb1c4a665397a211942a",
}


def sha(data):
    return sha256(data).hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(f, digest):
    need(f.resolve() == f and f.is_file(), "missing or redirected source")
    data = f.read_bytes()
    need(sha(data) == digest, "source identity")
    return data.decode()


for file, digest in FROZEN.items():
    pinned(WAVE/file, digest)
W = runpy.run_path(str(WAVE/"source.py"))
once, section = W["once"], W["section"]


def literal(src, name):
    value, = (node.value for node in ast.parse(src).body if isinstance(node,ast.Assign)
              and isinstance(node.targets[0],ast.Name) and node.targets[0].id == name)
    return ast.literal_eval(value)


def literals(src, name):
    method, = (node for node in ast.parse(src).body
               if isinstance(node,ast.FunctionDef) and node.name == name)
    return [node.value for node in ast.walk(method)
            if isinstance(node,ast.Constant) and isinstance(node.value,str)]


def inputs(repo):
    for name, digest in PREREQ.items():
        pinned(repo/name, digest)
    src = {k:pinned(repo/"Review"/k, W["PINS"][k]) for k in (PUBLIC, EXT, SWIFT, TIMED)}
    need(literal(src[TIMED],"SHORT") == SHORT, "historical pin")
    graph = W["graph"](8192)
    need('dense.count == 2' in graph and '[1,8,end,128]' in graph and
         'i == 0 ? "nax64"' not in graph and 'let p = w[i], mode = "naxlocal64"' in graph
         and 'pitch == 9728' in graph and 'scale.bitPattern == 0x3db504f3' in graph,
         "8K seam drift")
    return src


def bridge(source):
    # Use the model-owned RMSNorm, YaRN, embedding and QuantizedLinear leaves.
    # TimedState authenticates the session separately. Drop the 32K unified
    # mode/config loader and use the already selected short schedule.
    need('private static let short = "'+CSV+'"' in source, "wrong role modes")
    block = section(source,"    private enum Role","    private struct Counts")
    block = once(block,", _ directory: URL)",")")
    block = once(block,'guard Self.request == "on" || Self.request == "ffn",\n              ','guard ')
    block = once(block,section(block,",\n              let data = try? Data"," else { return nil }"),"")
    block = once(block,"handle.promptYarn","handle.bridgeYarn")
    text = (HERE/"Bridge.swift.in").read_text()
    for key,value in (
        ("CSV",CSV), ("BLOCKS",block),
        ("QKV",section(source,"            let query = index", "            guard let query")),
        ("Q",section(source,"            let q = rope(", "            let attention =")),
        ("FFN",section(source,"            let context = attention.", "            let active: MLXArray"))):
        text = once(text, "@"+key+"@", value.rstrip())
    need("@" not in text and text.count("cache.update(")==1 and
         text.count("MLXFast.scaledDotProductAttention(")==1 and
         text.count("block.products[role.rawValue](input)")==1 and
         all(text.count("project(."+name+",")==1 for name in
             ("query","key","value","output","gate","up","down")) and
         not any(v in text for v in ("M5Packed.run(", "ReaderWave", ".metalKernel", "M5Unified")),
         "unexpected alternate path")
    return text


def timed(text, source):
    # Apply only the three pure literal substitutions from TimedState.reader.
    # No import of the runner, registry, approved documents or original kit.
    args = literals(source,"reader")
    need(len(args)==6, "unexpected state guards")
    for i in (0,2,4):
        text = once(text,args[i],args[i+1])
    return text


RESERVE = "        reserve(prompt.count + limit, keep: reused)"
REMAIN = "        let rem: LMInput.Text"
REGULAR = "        guard case .tokens(let rem) = try model.prepare("
INLINE = REGULAR+"""
            LMInput(tokens: suffix), cache: promptCache, state: nil,
            prefill: PrefillParameters(stepSize: prefillStep, chunking: .balanced))
        else { throw EngineError("Expected Qwen3 prompt tokens") }
"""
FINISH = "        if active { try schedule.finish(rem.tokens.size) }"
LOGITS = "        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {"


def shadow(src):
    """Structural test on the reviewed public host. Never a substitute parent."""
    text = src[PUBLIC]
    ext = literals(src[EXT],"stage")
    def unique(start):
        x, = (v for v in ext if v.startswith(start))
        return x
    anchor = "/// Keeps both the C++ session"
    text = once(text,anchor,literal(src[EXT],"PROJECTIONS")+anchor)
    text = once(text,"final class NativeHandle {", unique("final class NativeHandle {\n"))
    text = once(text,"        try model.prepare()\n",unique("        if CommandLine.arguments"))
    schedule = unique("        let schedule = handle.extended")
    text = once(text,REMAIN,schedule.replace("suffix.size","input.text.tokens.size")+REMAIN)
    return once(text,LOGITS,FINISH+"\n"+LOGITS)


def _compose(src, parent, historical):
    need(literal(src[EXT],"PROJECTIONS") in parent and
         parent.count("try M5ExtendedProjection.install(")==1 and
         parent.count("schedule.begin(")==1 and parent.count(FINISH)==1 and
         "private let packed: QuantizedKVCache" in parent and
         "packed.updateQuantized(keys: keys, values: values)" in parent and
         "offset = packed.offset" in parent and "if start == 0" in parent and
         "dense[.ellipsis," in parent and " = current" in parent and
         "promptCache = packed.map { ChunkKVCache($0) }" in parent, "host anchors")
    t = timed(parent,src[TIMED])
    post = t[t.index(FINISH):]
    t = once(t,"final class NativeHandle {","""final class NativeHandle {
    fileprivate var bridgeYarn: YarnRoPE?""")
    anchor = "            guard let table = rope.innerState()"
    t = once(t,anchor,'            if Bridge8.mode != "off" { bridgeYarn = rope }\n'+anchor)
    t = once(t,"    private var timedDrain: TimedDrain?",
             "    private var bridgeProof: String?\n    private var timedDrain: TimedDrain?")
    t = once(t,RESERVE,"""        try Bridge8.checkRequest(handle.extended,prompt.count)
"""+RESERVE)
    # Emit the compact marker only after the cursor, extents and hashes pass.
    end = "        return (d, prefix, full)"
    t = once(t,end,"""        if Bridge8.mode != "off" {
            guard let proof = bridgeProof else { throw EngineError("Missing bridge proof") }
            try FileHandle.standardError.write(contentsOf: Data(proof.utf8))
        }
"""+end)
    a = section(t,REGULAR if historical else REMAIN,FINISH)
    checks = ""
    bindings = ""
    if historical:
        need(a.rstrip()==INLINE.rstrip() and
             t.count("let suffix = MLXArray(prompt.dropFirst(reused).map(Int32.init))")==1 and
             t.count("let prefillStep = 2048")==1,"expected ordinary prompt prepare")
        need("private var capacity = 0" in parent and
             "capacity = ((min(Int(c.context), total + 1024) + step - 1) / step) * step" in parent
             and "model = try await native.promptModel(directory)" in parent and
             "model.nextTokenLogits(rem[text: .newAxis], cache: promptCache, state: nil)" in parent,
             "capacity backing and singleton")
        bindings = """            let input = LMInput(tokens: suffix)
            let prefill = PrefillParameters(stepSize: prefillStep, chunking: .balanced)
"""
        original = once(a,".tokens(let rem)",".tokens(let originalRem)")+"        rem = originalRem\n"
    else:
        original = once(a,REMAIN+"\n","")
        checks = "splitCount == nil, !independent, matching == 0, "
    branch = REMAIN+"""
        if Bridge8.mode != "off" {
            guard active, capacity == 9728, """+checks+"""bridgeProof == nil,
                  let bridge = Bridge8(model,handle)
            else { throw EngineError("Unsupported full-width bridge") }
"""+bindings+"""            rem = try bridge.prepare(input,promptCache,prefill,schedule)
            bridgeProof = bridge.proof
        } else {
"""+indent(original,"    ")+"        }\n"
    t = once(t,a,branch)
    need(t.endswith(post) and t.count("model.nextTokenLogits(")==1 and
         t.count("osc_generate(")==1 and t.count("try bridge.prepare(")==1,
         "singleton or decode changed")
    return (t+"\n"+bridge(src[SWIFT])).encode()


def historical(repo, reader):
    """Future review only. Takes pre-TimedState bytes in memory, with no path API."""
    need(type(reader) is bytes and sha(reader)==SHORT,"m5extended parent required")
    result = _compose(inputs(repo),reader.decode(),True)
    need(len(result)==31937 and sha(result)==TRANSFORMED, "historical output identity")
    return result


def dry(repo):
    src = inputs(repo)
    output = _compose(src,shadow(src),False)
    return dict(public_shadow=sha(output), bridge=sha(bridge(src[SWIFT]).encode()),
                unchanged_wrappers=sha(literal(src[EXT],"PROJECTIONS").encode()),
                required_parent=SHORT, required_output=TRANSFORMED,
                checked_historical=False, tested_numerically=False,
                mode="offline", dispatch=False, mixed=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=ROOT)
    print(json.dumps(dry(parser.parse_args().repo.resolve(strict=True)),indent=2,sort_keys=True))

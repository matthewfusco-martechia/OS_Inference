"""Diagonal-only value-phase source composition. No command execution."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if HERE.parent.name == "Research" else HERE.parents[1]/"Intelligence"
R = ROOT/"Review"
N = runpy.run_path(str(HERE/"native.py"))
once,cut,common = (N[k] for k in ("once","cut","common"))
HOST = "Research/MixedProbeHost/host.py"
TAIL = "Research/MixedTailOwnership/stage.py"
PHASE = "Research/ValuePhases/"
LAYER = "Review/Research/ProjectLayerHistory/"
MARGIN = "Review/Research/ProjectChoiceMargin/"
G32 = "Review/Research/ProjectG32Metal/stage.py"
INPUTS = {
    HOST:"41ea04384df23736cdc7bf095398f63fc126f3bd8a8b4dd1d3c8bf0ffa2889ef",
    TAIL:"088bd323657fa2354b9186c211fa2a6c682e05cf3890bc39e13315764c94fe0c",
    LAYER+"stage.py":"aa5d658768c2809e3659be129d6898aec27bde21f95206381cf83b1658e18a8c",
    LAYER+"Layer.swift.in":"9bc4bf6715932781286ab54c1ffc6507732327976cbae4fbbf8477fa12b6bc32",
    MARGIN+"review.py":"bf0453872920da44ba0827971cab425e5a28ffd8d920454a6d419131df912c68",
    MARGIN+"stage.py":"617d15e40b55919be5a9020afb260f394c2a2e3dd8b5648ced3f23c3938cc84e",
    MARGIN+"Margin.swift.in":"09c455651d01e64f35af91715f391313c68ca6b0c3cfc3d9e499948ce969b16e",
    G32:"8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64",
    "Review/scripts/first_read/M5Unified.swift":"db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    "Review/Sources/OscillaEngine/Metal/LongContext.hpp":"7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    PHASE+"diagnostic.py":"b0605779223f21fc93245ebb2368f9e8773b48fe7acba513ee04aa22cfb4275b",
    PHASE+"contrast.py":"7ea20454a93b7f2bd456605ef736fc357b36466ca8397c0757c1de61c66b99b5",
}
PARENT = "5de6dfd451a20b2acbabf89bf96a40a372bd900d033c0e20e4d8075c7ed6deed"
RELEASE = "f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6"
PROMPT = "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
SCHEDULE = [(64,64,False),(64,64,True),(32,32,False),(32,32,True)]
ROLES = ("KC","KS","KB","VC","VS","VB")


def digest(b):
    return sha256(b).hexdigest()


def canonical(doc):
    return (json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def read(name):
    path = ROOT/name
    if path.resolve(strict=True)!=path or not path.is_file():
        raise ValueError("source path")
    b = path.read_bytes()
    if digest(b)!=INPUTS[name]:
        raise ValueError("source pin "+name)
    return b.decode()


def module(name):
    read(name)
    return runpy.run_path(str(ROOT/name))


def parent():
    h = module(HOST)
    if h["pin"](h["manifest"]()) != PARENT or h["PROMPTS"]["original"]!=PROMPT:
        raise ValueError("mixed host changed")
    return h


def widths(w):
    if type(w)!=int or w not in (32,64):
        raise ValueError("unsupported group")
    return (64,8,8,64,256//w,256//w)


def mapping(w):
    sizes = widths(w)
    return digest("".join(f"{i}|{i}|{i//6}|{ROLES[i%6]}|{sizes[i%6]}|"
                          f"{'u32' if i%3==0 else 'bf16'}\n" for i in range(240)).encode())


def layer():
    prior = read(LAYER+"Layer.swift.in")
    blocks = module(LAYER+"stage.py")["blocks"](R)
    blocks = once(blocks,"    private let embedding:", """    private let norm: RMSNorm
    private let head: QuantizedLinear
    private let embedding:""")
    blocks = once(blocks,"        embedding = embed", """        guard !c.tied, c.vocab == 151936,
              let last = modules["model.norm"] as? RMSNorm, last.weight.shape == [5120],
              last.weight.dtype == .bfloat16, let out = modules["lm_head"] as? QuantizedLinear,
              out.bits == 4, out.groupSize == 64, out.mode == .affine, out.bias == nil,
              out.globalScale == nil, out.weight.dtype == .uint32, out.weight.shape == [151936,640],
              out.scales.dtype == .bfloat16, out.scales.shape == [151936,80],
              let bias = out.biases, bias.dtype == .bfloat16, bias.shape == out.scales.shape else { return nil }
        norm = last
        head = out
        embedding = embed""")
    t = once((HERE/"Layer.swift.in").read_text(),"@BLOCKS@",blocks)
    for tag,begin,end in (("PROJECT","func project","let (rk,rv)"),
                          ("QUERY","let query =","maxQuery = max"),
                          ("FFN","let context =","// Do not keep")):
        i = prior.index("                "+begin)
        j = prior.index("                "+end,i)
        t = once(t,"@"+tag+"@",prior[i:j].rstrip())
    return t


def command(t):
    t = common(t).replace("MixedCommand","ValueCommand").replace("Mixed probe","Value control")
    t = cut(t,'        "baseline":','    ]','        "original": "'+PROMPT+'",\n')
    t = once(t, "        var callbacks = 0", """        let start = DispatchTime.now().uptimeNanoseconds
        var callbacks = [UInt64]()""")
    t = once(t,"callbacks += 1","callbacks.append(DispatchTime.now().uptimeNanoseconds - start)")
    t = once(t,"callbacks == 64","callbacks.count == 64")
    t = once(t,"48640 : 54528","48640 : 51200")
    t = once(t,"let writes = session.writeCounts","let layer = session.phaseProof")
    return once(t,'"writes": writes,','"layer": layer, "callback_ns": callbacks,')


def tail(t):
    t = t[:t.index("// Diagnostic beside the returned prediction path.")]
    t = cut(t, "    static let committedPrompts:", "    static func sha(",
            '    static let committedPrompts: Set<String> = ["'+PROMPT+'"]\n\n')
    t = once(t,"mixed ? 54528","mixed ? 51200")
    t = once(t,"    var row: Int", """    // Separate routing decisions with no crossed registration.
    var promptWidth: Int { mixed ? 32 : 64 }
    var decoderWidth: Int { mixed ? 32 : 64 }
    var row: Int""")
    t = cut(t, "            let dense = mixed", "            let size =", """            let roles = ["KC","KS","KB","VC","VS","VB"]
            let sizes = mixed ? [64,8,8,64,8,8] : [64,8,8,64,4,4]
""")
    t = once(t,"(mixed ? 232 : 240)","240")
    t = once(t,"3bed1387fecc7738273d3c9c4171788c431b938dd9c898957bceab797c9f8304",mapping(32))
    if mapping(64) not in t:
        raise ValueError("expected original descriptor inventory")
    t = once(t,"    func snapshot(_ data:",r'''    func header(_ rows: Int) -> String {
        "oscilla-kv-v1|\(Self.checkpoint)|\(promptHash)|32704|\(rows)|40|8|4|32|\(mixed ? 32 : 64)\n"
    }
    func snapshot(_ data:''')
    t = cut(t,"        let v1 =", "            var hash = SHA256()",r'''        let domain = header(rows)
        var hashes = [String]()
        for slot in real {
            let frame = domain + "\(slot.layer)|\(slot.role)|\(slot.width)\n"
''')
    t = t.replace("262144","(1048576 + (observe ? 311296 : 0))")
    t = cut(t,'                        if z.role == "VD" {',"                    } else if b[lo..<hi]",'')
    t = once(t,'        guard dense == (mixed ? 2016 : 0) else { throw Failure.write }\n        return dense',
             '        return 40*63*8')
    t = t.replace('        var dense = 0\n','        var touched = 0\n').replace('                        var magnitude = false\n','')
    t = t.replace('                            if bits & 0x7fff != 0 { magnitude = true }\n','')
    t = once(t,"                    let hi = lo+z.width", """                    let hi = lo+z.width
                    if z.role == "VC" { touched += 1 }""")
    t = once(t,"        return 40*63*8","""        guard touched == 40*63*8 else { throw Failure.write }
        return touched""")
    t = once(t, "func verify(_ source: [OscProjectView]) throws -> Int",
             "func verify(_ source: [OscProjectView]) throws -> (Int,Int)")
    t = once(t,"        var count = 0\n        for layer in [5,15,25,35]",
             "        var count = 0, writeWords = 0\n        for layer in [5,15,25,35]")
    t = cut(t,"        for layer in [5,15,25,35]", "            for step in 0..<63 {", """        guard bytes[(40*24576)..<1048576].allSatisfy({ $0 == 255 }) else { throw F.write }
        for layer in 0..<40 {
            let start = layer*24576
            let used = observe ? 24192+63*4 : 0
            guard bytes[(start+used)..<(start+24576)].allSatisfy({ $0 == 255 }) else { throw F.write }
            if !observe { continue }
""")
    t = once(t, "            for step in 0..<63 {", """            for step in 0..<63 {
                let seal = bytes.loadUnaligned(fromByteOffset:start+24192+4*step,as:UInt32.self)
                guard seal == 0x04000000 else { throw F.write }
                writeWords += Int(seal >> 16)""")
    t = once(t, "+which)*40", "+which)*16")
    t = once(t, "                        guard logWord(8)==UInt32(t),logWord(9)==UInt32(lane) else { throw F.cursor }",
             """                        if step == 0 && which == 1 {
                            guard (0..<4).allSatisfy({ logWord($0)==UInt32.max }) else { throw F.write }
                            continue
                        }""")
    t = cut(t,"                        for j in 0..<8 {", "                                let index = pos*",
            """                        for j in 0..<4 {
                                let base = layer*6+3
                                let c = lane*4+j
                                let group = mixed ? 32 : 64
""")
    t = once(t, "expected = Float(code)*bf(base+1,index)+bf(base+2,index)\n                            }",
             "let expected = Float(code)*bf(base+1,index)+bf(base+2,index)")
    t = once(t,"observe ? 6048 : 0","observe ? 40*8*(63*3-1) : 0")
    t = once(t,"        return count\n    }\n}\n\nprivate extension MixedState",
             "        return (count,writeWords)\n    }\n}\n\nprivate extension MixedState")
    t = once(t,"let samples = try tail.verify(descriptors)", "let (samples,writes) = try tail.verify(descriptors)")
    t = once(t,'        let proof: [String:Any] = [','        var proof: [String:Any] = [')
    t = once(t,'"dense_written_heads"','"native_write_words":writes,"tail_heads"')
    t = once(t,'        return (proof,samples)',"""        if observe {
            guard let ptr = tail.taps.data else { throw Failure.owner }
            let snap = try ChoiceMargin.read(UnsafeRawPointer(ptr).advanced(by:1048576),43)
            guard let words = snap["witness"] as? [Int],
                  words[4] == Int(ids[43]), words[5] == Int(ids[42]) else { throw Failure.cursor }
            proof["observer"] = snap
        }
        return (proof,samples)""")
    margin = read(MARGIN+"Margin.swift.in")
    margin = cut(margin,"    let mode:", "    private static func read(", "")
    return t+margin.replace("private static func read(","static func read(").replace(
        "ActiveKV.Failure.history","MixedState.Failure.write").replace(
        "ActiveKV.Failure.extent","MixedState.Failure.finite").replace("ActiveKV.hex","MixedState.hex")


def reader(t):
    t = common(t)
    t = once(t, "final class NativeHandle {", "final class NativeHandle {\n    private(set) var promptYarn: YarnRoPE?")
    t = once(t, "            guard let table = rope.innerState()", "            promptYarn = rope\n            guard let table = rope.innerState()")
    t = once(t, "final class PromptReader {", "final class PromptReader {\n    private(set) var phaseProof: [String:Any]?")
    t = once(t, "return narrow + row", "return narrow + (exactValues ? narrow : row)")
    t = once(t, "    init(_ packed: QuantizedKVCache) {", """    private let valueWidth: Int
    init(_ packed: QuantizedKVCache, _ width: Int) {
        valueWidth = width""")
    t = once(t,"write(values, 3, 64)","write(values, 3, valueWidth)")
    t = once(t,"attentionInput(v, values, 64)","attentionInput(v, values, valueWidth)")
    t = cut(t, "                    if exactValues &&", "                    if kvBits == 4", "")
    t = once(t,"QuantizedKVCache(groupSize: 64, bits: 4)", "QuantizedKVCache(groupSize: exactValues ? 32 : 64, bits: 4)")
    t = once(t,"for layer in cache where !(layer is DenseValueLayer)", "for layer in cache")
    t = cut(t,"        if extended && input.text.tokens.size", "        let tensors = cache.flatMap", """        promptCache = try cache.map { layer -> BaseKVCache in
            guard let q = layer as? QuantizedKVCache else { throw MixedState.Failure.shape }
            return ChunkKVCache(q,exactValues ? 32 : 64)
        }
        guard let layers = ValueLayer(model,handle) else { throw MixedState.Failure.request }
        let first = try layers.first(input,promptCache,audit,observing)
        phaseProof = layers.receipt(audit)
""")
    t = cut(t,"            let typed = layer", "            let arrays = layer.innerState()", "            let spec = layout\n")
    t = once(t,", typed == nil || typed?.writes == 17","")
    t = once(t,"            if typed != nil { buffers += [OscProjectView(),OscProjectView()] }\n","")
    t = once(t,"exactValues ? 54528", "exactValues ? 51200")
    t = cut(t,"        var replayed = 0,", "        mixedState = snapshot", """        tailCounts = ["observe":observing ? 1 : 0,"pitch":512,"consumed":63,
                      "tail_bytes":512*audit.row, "tap_bytes":1048576+(observing ? 311296 : 0),
                      "decode_samples":taps]
""")
    t = cut(t,"// Research component for a fresh reader.", "private struct MixedState {","")
    return (tail(t).replace("exactValues","narrowValues") + "\n" + layer()).replace(
        "mixed: Bool","narrow: Bool").replace("mixed: narrow","narrow: narrow").replace(
        "self.mixed = mixed","self.narrow = narrow").replace("mixed = layout.mixed","narrow = layout.narrow").replace(
        "mixed ?","narrow ?")


def commands():
    return [[{"MixedProbeHost":"ValueDiagonal","mixed-probe":"value-diagonal"}.get(x,x) for x in row]
            for row in parent()["commands"]()]


def sources():
    for name in INPUTS:
        read(name)
    h = parent()
    files = h["sources"]()
    files.update(module(TAIL)["sources"]())
    g = module(G32)
    gmetal = g["_metal"](read("Review/"+g["KERNEL"]))
    if digest(gmetal.encode())!=g["OUTPUTS"][g["KERNEL"]]:
        raise ValueError("G32 pack")
    def change(name,render):
        p, = [k for k in files if k.endswith("/"+name)]
        files[p] = render(files[p].decode()).encode()
    change("Engine.cpp", N["engine"])
    change("LongContext.hpp",lambda k:N["metal"](k,gmetal,(HERE/"Verify.metal.in").read_text()))
    change("MetalBackend.mm",lambda m:N["backend"](m,read(MARGIN+"stage.py")))
    change("Command.swift", command)
    change("Oscilla.swift",lambda s:once(s,"    package var tailCounts:",
                "    package var phaseProof: [String:Any]? { reader.phaseProof }\n    package var tailCounts:"))
    change("PromptReader.swift",reader)
    if len(files)!=13:
        raise ValueError("source set")
    return files


def manifest():
    d = module(PHASE+"diagnostic.py")
    _,anchors = d["baseline"]()
    if d["CELLS"][:2] != ((64,64),(32,32)):
        raise ValueError("control order")
    controls = {str(w):dict(ids=d["digest_ids"](a["token_ids"]),state=d["roots"](a),
                             logits=a["decision"]["payload_sha256"],budget=d["budget"](w))
                for w,a in anchors.items()}
    return dict(schema=1,study="value-diagonal-01",parent=PARENT,release=RELEASE,
                inputs=INPUTS,checkpoint=CHECKPOINT,prompt=PROMPT,schedule=SCHEDULE,commands=commands(),
                output={k:digest(v) for k,v in sources().items()},reports=d["PINS"],controls=controls,
                generators={n:digest((HERE/n).read_bytes()) for n in
                            ("stage.py","native.py","Layer.swift.in","Verify.metal.in","readback.py")},
                cross_authorized=False, performance_eligible=False)


if __name__=="__main__":
    print(canonical(manifest()).decode().rstrip())

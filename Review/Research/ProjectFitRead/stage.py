"""Reproduce a single-turn K32 writer from pinned files, with fixed operand taps."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy

HERE=Path(__file__).resolve().parent
PINS={
    "ProjectLayerHistory/stage.py":"aa5d658768c2809e3659be129d6898aec27bde21f95206381cf83b1658e18a8c",
    "ProjectFitOperand/Fit.metal":"d06c4a2f49121c10d65495c6fd4d332d81a641303ee78a3e5dfe10f17b122cdf",
    "ProjectFitOperand/Probe.swift.in":"5a5cbcd1207440b22420242ce1d8cb3163a2b6eb01efd434a1353864a3817ad6",
}
OPERAND="0df9b4e8acfdce5732954097950fcc3e9904f5bb43045581136da3b87a25bcb8"
BASE="Sources/OscillaEngine/"
KIT="Apps/BaselineBench/Sources/OscillaSessionKit/"
MODES=["off","shadow","fit"]


def load(k):
    f=HERE.parent/k
    if f.resolve()!=f or sha256(f.read_bytes()).hexdigest()!=PINS[k]:
        raise ValueError("unregistered source component")
    return f


L=runpy.run_path(str(load("ProjectLayerHistory/stage.py")))
check,read,digest,once,order,active=(L[k] for k in ("check","read","digest","once","order","active"))


def helper(template):
    # Reuse the synthetic probe's exact seven-buffer guards and coefficient function.
    p=load("ProjectFitOperand/Probe.swift.in").read_text()
    b=p[p.index("private final class Buffer {"):p.index("private struct Machine {")]
    b=once(b,"class Buffer {","class FitBuffer {").replace("Failure.invalid","FitError.invalid")
    b=b.replace("try check(","try fitRequire(")
    t=once(template,"@CHECKED_BUFFER@",b)
    metal=load("ProjectFitOperand/Fit.metal").read_text()
    return once(t,"@FITTER@",metal)


def msl(s):
    arg="constant float& scale [[buffer(12)]],"
    tap="float4 key = osc_unpack_narrow(kc, ks, kb, index, lane);"
    check(s.count(arg)==s.count(tap)==2,"reader signature")
    s=s.replace(arg,arg+" device float4 *observed [[buffer(13)]],")
    first,middle,last=s.split(tap)
    # First generation step, first KV head, first historical row. No input-dependent decisions.
    store="observed[lane] = key;"
    return (first+tap+"\n        if (length == 32705 && index == 0 && tid.y == 0) "+store+
            middle+tap+"\n        if (length == 32705 && index == 0) "+store+last)


def backend(s):
    s=once(s,"    bool packedCache = false;","    Buffer observed = nil;\n    bool packedCache = false;")
    s=once(s,"bool packed) override {","bool packed, OscBuffer proof) override {")
    s=once(s,"        packedCache = packed;",r"""        require(packed && capacity == 33792 && cache.empty() && c.layers == 40 &&
                c.heads == 40 && c.kv_heads == 8 && proof.data && proof.bytes == 32768,
                "Expected the registered K32 witness");
        observed = wrap(proof.data,proof.bytes);
        packedCache = packed;""")
    s=once(s,"        cache.clear();","        observed = nil;\n        cache.clear();")
    s=once(s,"        p->position = position;",r"""        require(position == 32704 + step && step < 63 && p->forced == -1,"Expected free feedback");
        p->position = position;""")
    return once(s,"partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale)},",
                  "partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),Ref(observed,256+512*i)},")


def reader(s):
    a="final class PromptReader {"
    s=once(s,a,a+active["HEADER"]+"    private(set) var fitProof: [String:Any]?\n")
    a="    init(_ packed: QuantizedKVCache) {"
    s=once(s,a,"""    private let trace: FitLane
    private let layerID: Int
    init(_ packed: QuantizedKVCache, _ trace: FitLane, _ layerID: Int) {
        self.trace = trace
        self.layerID = layerID""")
    a="        let promptCache: [BaseKVCache]"
    s=once(s,a,"""        guard prompt.count == 32704, limit == 64, width == 2044, capacity == 33792,
              freshKVAudit == nil, fitProof == nil else { throw FitError.invalid }
        let trace = try FitLane()
"""+a)
    s=once(s,"packed.map { ChunkKVCache($0) }",
           "packed.enumerated().map { ChunkKVCache($0.element,trace,$0.offset) }")
    a="            planes[base][.ellipsis, start ..< end, 0...] = part.wq"
    s=once(s,a,"""            let (scales,offsets) = base == 0
                ? trace.fields(layerID,start,x,part.wq,part.scales,biases)
                : (part.scales,biases)
"""+a)
    s=once(s,"planes[base+1][.ellipsis, start ..< end, 0...] = part.scales",
             "planes[base+1][.ellipsis, start ..< end, 0...] = scales")
    s=once(s,"planes[base+2][.ellipsis, start ..< end, 0...] = biases",
             "planes[base+2][.ellipsis, start ..< end, 0...] = offsets")
    a="            dense[.ellipsis, start ..< offset, 0...] = current"
    s=once(s,a,a+"\n            if width == 32 { trace.checkHistory(layerID,start,dense) }")
    a="        // Cache arrays own the borrowed pointers."
    before=once(active["BEFORE"],"        encoded.append(10)\n","").replace("@PROFILE@","k32")
    s=once(s,a,"        try trace.validate()\n"+once(before,"var encoded","let encoded")+a)
    s=once(s,"withExtendedLifetime((tensors, sink))","withExtendedLifetime((tensors, sink, trace))")
    s=once(s,"first, UInt32(limit),","trace.pages, first, UInt32(limit),")
    a="        guard ok else { throw EngineError() }\n"
    return once(s,a+"        priorChunks = nil",a+active["AFTER"]+"""
        fitProof = try trace.finish(audit.promptSHA)
        priorChunks = nil""")


def render(source):
    files,base=L["original"](Path(source).resolve(strict=True))
    template=read(HERE/"Fit.swift.in")
    cli=order["COMMAND"]
    layer=KIT+"PromptReader.swift"
    session=KIT+"Oscilla.swift"
    def edit(path,fn):
        files[path]=fn(files[path].decode()).encode()
    for p in ("Engine.cpp","include/OscillaEngine.h"):
        a="uint32_t first, uint32_t limit, OscEmit"
        edit(BASE+p,lambda s:once(s,a,"OscBuffer proof, "+a))
    edit(BASE+"Backend.hpp",lambda s:once(s,"bool packed) = 0;","bool packed, OscBuffer proof) = 0;"))
    edit(BASE+"Engine.cpp",lambda s:once(s,"gpu.begin(kv, capacity, first, packed);",
              """require(count == 32704 && limit == 64 && packed,"K32 fit scope");
        gpu.begin(kv, capacity, first, packed, proof);"""))
    edit(BASE+"Metal/LongContext.hpp",msl)
    edit(BASE+"Metal/MetalBackend.mm",backend)
    edit(layer,reader)
    files[layer]+=b"\n"+read(HERE.parent/"ProjectActiveKV/ActiveKV.swift")+b"\n"+helper(template.decode()).encode()
    a="    package var kvAllocatedBytes: Int"
    s=once(files[session].decode(),a,"""    package var freshKVAudit: [String:Any]? { reader.freshKVAudit }
    package var fitProof: [String:Any]? { reader.fitProof }
"""+a)
    a="        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
    files[session]=once(s,a,"""        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
"""+a).encode()
    d="32704/"+L["DICT"]
    prompts={d:base["prompts"][d],**{"32704/"+k:v for k,v in order["INPUTS"].items()}}
    table=order["table"]
    s=once(files[cli].decode(),table(base["prompts"]).decode(),table(prompts).decode())
    a='        guard env["OS_CORE_QUEUE"]'
    s=once(s,a,"""        guard env["OS_REQUIRE_POWER"] == "1", let mode=env["OS_FIT_MODE"],
              ["off","shadow","fit"].contains(mode) else { throw ActiveKV.Failure.history }
"""+a)
    a="            let result = try session.generate("
    s=once(s,a,"            var callbacks = [UInt64]()\n"+a)
    s=once(s,"                last = elapsed()","""                let tick = DispatchTime.now().uptimeNanoseconds - start
                callbacks.append(tick)
                last = Double(tick) / 1e9""")
    a='                "ttft_s": first as Any,'
    s=once(s,a,'                "callback_ns": callbacks,\n'+a)
    output=active["OUTPUT"].replace("@PROFILE@","k32")
    files[cli]=once(s,"        let output = try runTurn { ids }",output+"""        guard let mark = session.fitProof, mark["mode"] as? String == mode,
              mark["prompt_sha256"] as? String == sha256(data)
        else { throw ActiveKV.Failure.history }
        output["fit_probe"] = mark""").encode()
    hashes={k:digest(v) for k,v in files.items()}
    names={BASE+k for k in ("Backend.hpp","Engine.cpp","include/OscillaEngine.h",
                             "Metal/LongContext.hpp","Metal/MetalBackend.mm")}
    check({k for k in hashes if hashes[k]!=base["output"][k]}==names|{cli,layer,session},"source scope")
    receipt=dict(base,profile="fit-read",k32_parent=L["BASE"],modes=MODES,prompts=prompts,
                 witness_bytes=32768,operand_stage=OPERAND,audit_format="oscilla-kv-v1",output=hashes,
                 generator={**base["generator"],**L["PINS"],**PINS,
                  "ProjectFitRead/Fit.swift.in":digest(template),
                  "ProjectFitRead/stage.py":digest(read(HERE/"stage.py"))})
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


stage=L["bind"](L["stage"],render=render)
if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    os.umask(0o077)
    print(stage(a.source,a.out,a.check))

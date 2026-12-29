"""In-memory component derivation. No file staging, builds, prompts or launches."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[1]/"Review"
PROMPT = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
CORE = "Sources/OscillaEngine/"
ENGINE,KERNEL,BACKEND = (CORE+s for s in ("Engine.cpp","Metal/LongContext.hpp","Metal/MetalBackend.mm"))
SELECTIVE = "Research/ProjectSelective/stage.py"
METAL = "Research/ProjectG32Metal/stage.py"
PINS = {
    PROMPT:"0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
    ENGINE:"855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    KERNEL:"7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    BACKEND:"ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    SELECTIVE:"43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883",
    METAL:"8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64",
}
LOCAL = {"layout.py":"c42c97ace76ba9e6117a62945a37e52dc1fc48db01fb9ffa0989c642e68532ea",
         "DenseValue.swift.in":"e98c75b390bba1e2320b11daec030e5c632cede4c18c33ff692ed81f42277a17"}


def load(p,pin):
    if p.resolve()!=p or not p.is_file():
        raise ValueError("source path")
    data = p.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError("changed source")
    return data.decode()


def helper(p,pin):
    load(p,pin)
    return runpy.run_path(str(p))


L = helper(HERE/"layout.py",LOCAL["layout.py"])
P = helper(REVIEW/SELECTIVE,PINS[SELECTIVE])
G = helper(REVIEW/METAL,PINS[METAL])
once = P["once"]
layers = L["SELECTED"]


def reader(src):
    src = P["prefill"](src,32,64)
    src = once(src,"    private var capacity = 0","""    private var capacity = 0
    private let exactValues: Bool""")
    src = once(src,"        let native = try NativeHandle(directory)","""        guard let policy = ProcessInfo.processInfo.environment["OS_RESEARCH_VALUE"],
              ["k32", "k32-vbf4"].contains(policy), kvBits == 4, !densePrefill, splitPrefill == .off
        else { throw EngineError("Unregistered reader configuration") }
        exactValues = policy == "k32-vbf4"
        let native = try NativeHandle(directory)""")
    src = once(src,"        reserve(prompt.count + limit, keep: reused)","""        let flags = ProcessInfo.processInfo.environment
        guard flags["OS_RESEARCH_VALUE"] == (exactValues ? "k32-vbf4" : "k32"),
              flags["OS_CORE_QUEUE"] == "1", flags["OS_LOCAL_M5_QUEUE"] == "1",
              flags["OS_REQUIRE_POWER"] == "1", width == 2044, c.yarn_factor == 4,
              c.kv_heads == 8, c.layers == 40, c.heads == 40, prompt.count == 32704,
              limit == 64, capacity == 0, cache.isEmpty, !independent, reused == 0
        else { throw EngineError("Fresh research request required") }
        reserve(prompt.count + limit, keep: reused)
        guard capacity == 33792 else { throw EngineError("Unexpected pitch") }""")
    src = once(src,"(0 ..< c.layers).map { _ -> BaseKVCache in",
               """(0 ..< c.layers).map { i -> BaseKVCache in
                    if exactValues && @LAYERS@.contains(Int(i)) { return DenseValueLayer(pitch: capacity) }"""
               .replace("@LAYERS@",str(list(layers))))
    src = once(src,"for layer in cache {\n                let next",
               "for layer in cache where !(layer is DenseValueLayer) {\n                let next")
    src = once(src,"""            guard let packed = cache as? [QuantizedKVCache] else { throw EngineError("Expected affine cache") }
            promptCache = packed.map { ChunkKVCache($0) }""","""            promptCache = try cache.map { layer -> BaseKVCache in
                if let typed = layer as? DenseValueLayer { return typed }
                guard let q = layer as? QuantizedKVCache else { throw EngineError("Expected affine layer") }
                return ChunkKVCache(q)
            }""")
    start = src.index("        let rows = layout")
    end = src.index("        // Cache arrays own",start)
    # Keep the original flat six-slot ABI. Void slots are never mapped or dispatched.
    src = once(src,src[start:end],"""        var buffers = [OscBuffer]()
        for layer in cache {
            let typed = layer as? DenseValueLayer
            let spec = typed == nil ? layout : DenseValueLayer.layout
            let arrays = layer.innerState()
            guard arrays.count == spec.count, typed == nil || typed?.writes == 17 else {
                throw EngineError("Wrong value layer or chunk count")
            }
            for (i,array) in arrays.enumerated() {
                let (width,dtype) = spec[i]
                let view = array.asData(access: .noCopy)
                guard array.dtype == dtype, view.shape == [1,8,capacity,width],
                      Array(view.strides.suffix(3)) == [capacity * width, width, 1]
                else { throw EngineError("Noncontiguous value layer") }
                buffers.append(view.data.withUnsafeBytes {
                    OscBuffer(data: UnsafeMutableRawPointer(mutating: $0.baseAddress), bytes: $0.count)
                })
            }
            if typed != nil { buffers += [OscBuffer(),OscBuffer()] }
        }
        guard allocatedBytes == capacity * (exactValues ? 54528 : 48640),
              buffers.count == 240 else { throw EngineError("Unexpected representation") }
""")
    return src+"\n"+load(HERE/"DenseValue.swift.in",LOCAL["DenseValue.swift.in"])


def engine(src):
    src = once(src,"#include <cstring>","#include <cstring>\n#include <cstdlib>")
    start = src.index("        const size_t rows = size_t(c.kv_heads) * capacity;")
    end = src.index("        require(first < c.vocab",start)
    return once(src,src[start:end],"""        const char *policy = std::getenv("OS_RESEARCH_VALUE");
        const bool mixed = policy && std::strcmp(policy,"k32-vbf4")==0;
        require(policy && (mixed || std::strcmp(policy,"k32")==0) && !project && packed &&
                c.layers==40 && c.heads==40 && c.kv_heads==8 && c.yarn_factor==4 &&
                count==32704 && limit==64 && capacity==33792 && m->prefix.empty(),
                "Fresh typed reader required");
        const size_t rows = size_t(c.kv_heads) * capacity;
        for (size_t i=0; i<kvCount; ++i) {
            const size_t layer = i/6;
            const bool wide = mixed && (@SELECT@);
            constexpr unsigned normal[] = {64,8,8,64,4,4}, exact[] = {64,8,8,256,0,0};
            const size_t bytes = rows*(wide ? exact : normal)[i%6];
            if (!bytes) {
                require(kv[i].data==nullptr && kv[i].bytes==0, "Unexpected V coefficients");
                continue;
            }
            const uintptr_t at = reinterpret_cast<uintptr_t>(kv[i].data);
            require(at && at%16384==0 && bytes==kv[i].bytes && at<=UINTPTR_MAX-bytes,
                    "Bad layer mapping");
            for (size_t j=0; j<i; ++j) if (kv[j].bytes) {
                const uintptr_t prior = reinterpret_cast<uintptr_t>(kv[j].data);
                require(prior+kv[j].bytes<=at || at+bytes<=prior, "Overlapping layers");
            }
        }
""".replace("@SELECT@"," || ".join("layer=="+str(i) for i in layers)))


def function(text,name):
    a = text.index("kernel void "+name+"(")
    return text[a:text.index("\n}",a)+2]


def compact(text,first):
    return re.sub(r"\[\[buffer\((\d+)\)\]\]",
                  lambda m:f"[[buffer({int(m[1])-2})]]" if int(m[1])>=first else m[0],text)


def kernels(src):
    # Use the reviewed transforms as pure string operations.
    narrow = G["_metal"](src)
    L["require"](sha256(narrow.encode()).hexdigest()==G["OUTPUTS"][KERNEL],"K32 packer drift")
    base = P["kernel"](src,narrow,32)
    a = function(base,"osc_cache_append4")
    a = once(a,"osc_cache_append4(","osc_exact_value_append(")
    a = once(a,"device const bfloat *value [[buffer(1)]]","device const ushort *value [[buffer(1)]]")
    a = once(a,"device uchar *vc [[buffer(5)]], device bfloat *vs [[buffer(6)]], device bfloat *vb [[buffer(7)]]",
             "device ushort *vc [[buffer(5)]]")
    a = once(a,"    const bool isValue = group.y == 2u;\n","")
    a = a[:a.index("    } else {")]+"""    } else {
        const uint src = group.x * 64u + 2u * lane;
        const uint dst = ((group.x / 2u) * capacity + position) * 128u + src % 128u;
        vc[dst] = value[src];
        vc[dst+1u] = value[src+1u];
    }
}"""
    for x,y in (("value","key"),("vs","ks"),("vb","kb"),("vc","kc")):
        a = once(a,"(isValue ? "+x+" : "+y+")",y)
    q = function(base,"osc_cache_attention4_gqa5")
    q = once(q,"osc_cache_attention4_gqa5(","osc_exact_value_gqa5(")
    q = once(q,"device const ushort *vc [[buffer(4)]],\n    device const bfloat *vs [[buffer(5)]], device const bfloat *vb [[buffer(6)]],",
             "device const bfloat *vc [[buffer(4)]],")
    q = once(q,"float4 val = osc_unpack4(vc, vs, vb, index, lane);",
             "float4 val;\n        for (uint d=0; d<4; ++d) val[d] = float(vc[index*128u + 4u*lane + d]);")
    return once(base,')metal";',compact(a,8)+"\n\n"+compact(q,7)+'\n)metal";')


def backend(src):
    src = once(src,"    Pipeline yarn,","    Pipeline exactAppend, exactRead;\n    Pipeline yarn,")
    src = once(src,'        append4 = pipeline(relaxed, @"osc_cache_append4");',
               """        exactAppend = pipeline(relaxed, @"osc_exact_value_append");
        exactRead = pipeline(relaxed, @"osc_exact_value_gqa5");
        require(exactAppend.threadExecutionWidth==32 && exactRead.threadExecutionWidth==32,
                "Expected a 32-lane SIMD group");
        append4 = pipeline(relaxed, @"osc_cache_append4");""")
    src = once(src,"            cache.push_back(wrap(kv[i].data, kv[i].bytes));",
               "            cache.push_back(kv[i].bytes ? wrap(kv[i].data, kv[i].bytes) : nil);")
    src = once(src,"size(c.kv_heads*2,2),size(32)","size(c.kv_heads*2,3),size(32)")
    return once(src,"            if (packedCache) {\n                dispatch(append4,",
                """            if (packedCache && cache[j+4] == nil) {
                require(!p->prefix && p->gqa==5 && p->blocks && position==32704u+step &&
                        step<63 && cache[j+3] && !cache[j+5], "Unsupported exact route");
                dispatch(exactAppend, {keys,values,cache[j],cache[j+1],cache[j+2],cache[j+3],
                         PARAM(capacity),PARAM(position)},size(c.kv_heads*2,3),size(32));
                dispatch(exactRead, {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],
                         partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale)},
                         size(c.kv_heads,1,p->blocks),size(32));
            } else if (packedCache) {
                dispatch(append4,""")


def render():
    """Pure function over four reviewed source files. No executable or dispatch permission."""
    return {path:transform(load(REVIEW/path,PINS[path])).encode()
            for path,transform in ((PROMPT,reader),(ENGINE,engine),(KERNEL,kernels),(BACKEND,backend))}


def receipt():
    return dict(inputs=PINS,local=LOCAL,outputs={p:sha256(v).hexdigest() for p,v in render().items()},
                layers=layers,compiled=False,model_run=False,launch_allowed=False)


if __name__=="__main__":
    print(json.dumps(receipt(),sort_keys=True,indent=2))

"""Derive the disabled write observer from a verified tail reader. In-memory only."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"MixedTailOwnership"
REVIEW = HERE.parents[1]/"Review"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
SESSION = READER.replace("PromptReader","Oscilla")
CORE = "Sources/OscillaEngine/"
KERNEL = CORE+"Metal/LongContext.hpp"
BACKEND = CORE+"Metal/MetalBackend.mm"
PARENT_SHA = "088bd323657fa2354b9186c211fa2a6c682e05cf3890bc39e13315764c94fe0c"
BASE = "b5dac743ef21c4af2d8d9cdf7bc3cf937e25730d3c8b8cb466c0f26cc8bac097"
SWIFT = "5d54855376b3dec6b97c0798ea841871d21d6e2c034c35bc0a38490386f563c7"
SUPPORT = {
    "Checkpoint.mm":"3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    "PromptProjection.cpp":"6ed805f41d51ae6fc69fac40be93b1b3efc3cf365e310f22d2402cbe5087f301",
    "include/OscillaProjectBudget.h":"d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
    "Metal/WideNorm.hpp":"c68543bba023b3fe4868ce2acd2e1b65cbc02c5f1b294c3b439b20c8cf05b4c6",
    "Metal/ProjectAttention.hpp":"851df1facb2bb055c9e5e81a77a36446a63e67850c100e2e9288cb600378395f",
}

# Read the live output of the projection, independently index the just-written
# suffix by absolute position, and reduce integer comparisons in one SIMD group.
PROBE = """
kernel void osc_check_dense_value_write(
    device const ushort *projected [[buffer(0)]],
    device const ushort *stored [[buffer(1)]],
    device uint *record [[buffer(2)]],
    constant uint& absolute [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (absolute < 32704u || absolute >= 32767u || group.x >= 8u) return;
    const uint step = absolute - 32704u;
    const uint first = group.x * 128u + lane;
    const uint dest = (group.x * 512u + step) * 128u + lane;
    uint validWords = 0u, differences = 0u;
    for (uint c = 0u; c < 128u; c += 32u) {
        const uint inputWord = projected[first+c], storedWord = stored[dest+c];
        validWords += uint((inputWord & 0x7f80u) != 0x7f80u && (storedWord & 0x7f80u) != 0x7f80u);
        differences += uint(inputWord != storedWord);
    }
    const uint complete = simd_sum(validWords), bad = simd_sum(differences);
    if (lane == 0u) {
        const uint pos = 15120u + 2u*(step*8u + group.x);
        record[pos] = complete;
        record[pos+1u] = bad;
    }
}
"""
CALL = """                if (watch) {
                    dispatch(checkDenseWrite, {valueRow,cache[j+3],Ref(taps,(i/10)*65536),
                             PARAM(position)},size(8),size(32));
                }
"""
SEALS = """        var sealedWrites = [SelectedWriteProof.Seal]()
        for (index,item) in cache.enumerated() {
            guard let layer = item as? DenseValueLayer else { continue }
            guard exactValues, [5,15,25,35].contains(index),
                  (layer.writeProof != nil) == observing else { throw MixedState.Failure.mapping }
            if let proof = layer.writeProof {
                sealedWrites.append(try proof.seal(layer.innerState()[3]))
            }
        }
        guard sealedWrites.count == (observing && exactValues ? 4 : 0)
        else { throw MixedState.Failure.write }
        let (snapshot,taps,writes) = try audit.runSplit(sealedWrites:sealedWrites, tensors:tensors,"""


def digest(raw):
    return sha256(raw).hexdigest()


def read(path,pin):
    if path.resolve()!=path or not path.is_file():
        raise ValueError("missing or redirected dependency")
    raw=path.read_bytes()
    if digest(raw)!=pin:
        raise ValueError("source drift")
    return raw


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("changed source anchor")
    return text.replace(old,new)


def reader(text):
    decl="    private(set) var tailCounts:"
    text=once(text,decl,"    private(set) var writeCounts: [String:Int]?\n"+decl)
    text=once(text,"    var sample: Singleton?",'''    var sample: Singleton?
    let writeProof = ProcessInfo.processInfo.environment["OS_TAIL_OBSERVE"] == "1"
        ? SelectedWriteProof() : nil''')
    store="planes[3][.ellipsis, start..<end, 0...] = values"
    text=once(text,"        "+store,"""        if let proof = writeProof {
            autoreleasepool {
                proof.checkedStore(values,planes[3],start) {
                    self."""+store+"""
                }
            }
        } else {
            """+store+"""
        }""")
    text=once(text,"        let (snapshot,taps) = try audit.runSplit(tensors:tensors,",SEALS)
    text=once(text,"        mixedState = snapshot","        writeCounts = writes\n        mixedState = snapshot")
    text=once(text,"    func runSplit(tensors:","    func runSplit(sealedWrites: [SelectedWriteProof.Seal], tensors:")
    text=once(text,"throws -> ([String:Any],Int) {","throws -> ([String:Any],Int,[String:Int]) {")
    text=once(text,"        let ids = try withExtendedLifetime((tensors,tail))",
              "        try tail.prepareWrites(sealedWrites)\n        let ids = try withExtendedLifetime((tensors,tail))")
    text=once(text,"let used = observe ? 63*8*3*40 : 0",
              "let used = observe ? (mixed ? 64648 : 60480) : 0")
    text=once(text,"        return (proof,samples)",
              "        return (proof,samples,try tail.checkedWrites(sealedWrites))")
    return text+"\n"+read(HERE/"Writes.swift.in",SWIFT).decode()


def backend(text):
    text=once(text,"    Buffer taps = nil;","    Pipeline checkDenseWrite;\n    Buffer taps = nil;")
    text=once(text,"        require(watchDense.threadExecutionWidth",
              """        checkDenseWrite = pipeline(relaxed, @"osc_check_dense_value_write");
        require(checkDenseWrite.threadExecutionWidth == 32, "Need one SIMD group per KV head");
        require(watchDense.threadExecutionWidth""")
    marker="                dispatch(watch ? watchDense : exactRead,"
    return once(text,marker,CALL+marker)


def parent():
    path=PARENT/"stage.py"
    read(path,PARENT_SHA)
    src=runpy.run_path(str(path))
    receipt=src["receipt"]()
    if digest(encode(receipt))!=BASE:
        raise ValueError("parent receipt")
    raw=src["sources"]()
    if {k:digest(v) for k,v in raw.items()}!=receipt["outputs"]:
        raise ValueError("parent translation unit")
    return raw


def sources():
    units=parent()
    decl="    package var tailCounts:"
    units[SESSION]=once(units[SESSION].decode(),decl,
        "    package var writeCounts: [String:Int]? { reader.writeCounts }\n"+decl).encode()
    units[READER]=reader(units[READER].decode()).encode()
    units[BACKEND]=backend(units[BACKEND].decode()).encode()
    units[KERNEL]=once(units[KERNEL].decode(),')metal";',PROBE+')metal";').encode()
    for name,pin in SUPPORT.items():
        units[CORE+name]=read(REVIEW/CORE/name,pin)
    return units


def receipt():
    return dict(schema=1,parent=BASE,generator=digest((HERE/"stage.py").read_bytes()),swift=SWIFT,
                support=SUPPORT,outputs={k:digest(v) for k,v in sources().items()},
                writes="k32-vbf4/observe=1",compiled=False,launch_allowed=False)


if __name__=="__main__":
    print(encode(receipt()).decode(),end="")

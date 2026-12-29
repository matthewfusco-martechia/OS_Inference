"""Pure source composition for a new four-process correctness registration."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "ValueDiagonals"
PUBLIC = HERE.parents[1]
PARENT = "fc5bbdeb33a8731672f81e5d728831e996500f086fa5bbb6dc5cd5fe622b9741"
OLD_PINS = {
    "Layer.swift.in":"92518e631a4e493f9c03d314557901c6b3a4bf27c7f3b16a71a7e4fb59037ebe",
    "Verify.metal.in":"1d100e1d8a26ffada9f0ca9c14b838ce0bda735a70cbc5565cd74a7a5e27787e",
    "native.py":"48f8c9f664e41a4f5cd239f3774a232940a761cdc191ad601856b7b922c97f4a",
    "readback.py":"f8c18c3b1cf705b23071102e6236502667daf701232a2afa180f20af87e1147a",
    "stage.py":"bdea39bbd0fe85d6dd925088f9fdbbb4d97024b06e9bca5ba8e8f82509d0e83a",
}
ORDER = ((64,64,False),(64,64,True),(32,32,False),(32,32,True))
EXE = "value-backing"
STUDY = "value-backing-01"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(b):
    return sha256(b).hexdigest()


def encode(v):
    return (json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def pin(v):
    return sha(encode(v))


def once(t,old,new):
    require(t.count(old)==1,"source anchor "+old[:32])
    return t.replace(old,new)


def parent(root=PUBLIC):
    root=Path(root)
    require(root == PUBLIC and root.resolve(strict=True)==root,"unreviewed source root")
    for name,digest in OLD_PINS.items():
        path = OLD/name
        require(path.resolve(strict=True)==path and sha(path.read_bytes())==digest,"diagonal source")
    s=runpy.run_path(str(OLD/"stage.py"))
    require(s["ROOT"]==root and s["R"]==root/"Review","wrong parent root")
    source=s["manifest"]()
    require(pin(source)==PARENT and tuple(s["SCHEDULE"])==ORDER,"parent receipt")
    return s,source


def prior_review(s):
    src=(OLD/"readback.py").read_bytes()
    require(sha(src)==OLD_PINS["readback.py"],"review drift")
    scope=runpy.run_path(str(OLD/"readback.py"))
    require(scope["S"]["ROOT"]==s["ROOT"]==PUBLIC,"review root")
    return scope


def native(t):
    t=once(t,"    Buffer allocate(size_t bytes) {",'''    uint64_t ownCount = 0, ownRequested = 0, ownRounded = 0;
    uint64_t wraps = 0, wrapExtra = 0;
    static uint64_t roundedCharge(uint64_t bytes) {
        require(bytes < (1ULL<<34), "Invalid native allocation");
        return (bytes + 16383u) & ~uint64_t(16383u);
    }
    Buffer allocate(size_t bytes) {''')
    t=once(t,'        require(b != nil, "Metal scratch allocation failed");','''        require(b != nil && b.length==bytes && b.allocatedSize>=bytes,
                "Unverified Metal scratch allocation");
        ownCount++;
        ownRequested += bytes;
        ownRounded += roundedCharge(b.allocatedSize);''')
    t=once(t,'        require(b != nil, "Metal refused zero-copy memory");','''        require(b != nil && b.contents==data && b.length==bytes,
                "Unverified Metal mapping");
        wraps++;
        const auto actual = roundedCharge(b.allocatedSize);
        if (actual>bytes) wrapExtra += actual-bytes;''')
    # No shader/parameter edits. Host writes after all commands complete.
    return once(t,"        taps = nil;\n        cache.clear();",'''        if (taps && failure.empty()) {
            require(taps.length >= 1048576 && taps.contents, "Missing counters");
            const uint64_t proof[5]={ownCount,ownRequested,ownRounded,wraps,wrapExtra};
            memcpy(static_cast<unsigned char *>(taps.contents)+1048576-sizeof(proof),proof,sizeof(proof));
        }
        taps = nil;
        cache.clear();''')


def swift(t):
    # Independently retain and measure the immutable allocations. Keep all
    # backing samples scoped to the same process as the staged reader.
    t=once(t, "densePrefill: Bool, split: SplitCount?) async throws",
            "densePrefill: Bool, split: SplitCount?, accounting: VPBacking) async throws")
    t=once(t, "        var views: [String: MLXArray] = [:]",
           "        try accounting.bind(files,value)\n        var views: [String: MLXArray] = [:]")
    t=once(t,"final class PromptReader {","final class PromptReader {\n    private let backing: VPBacking")
    t=once(t, "        model = try await native.promptModel(directory, densePrefill: densePrefill, split: splitCount)",
           """        let accounting = VPBacking()
        backing = accounting
        model = try await native.promptModel(directory, densePrefill:densePrefill,
                                             split:splitCount, accounting:accounting)""")
    t=once(t,"        reserve(prompt.count + limit, keep: reused)", """        defer { backing.restore() }
        try backing.begin()
        reserve(prompt.count + limit, keep: reused)""")
    t=once(t,"ValueLayer(model,handle)", "ValueLayer(model,handle,backing)")
    t=once(t,"        phaseProof = layers.receipt(audit)\n","")
    t=once(t,"        let (snapshot,taps) = try audit.runSplit", """        try backing.decoder(tensors,allocatedBytes)
        let (snapshot,taps,nativeShape) = try audit.runSplit""")
    t=once(t,"        mixedState = snapshot", """        let receipt = try backing.finish(tensors,nativeShape)
        var detail = layers.receipt(audit)
        detail["mlx_peak"] = backing.high
        detail["backing"] = receipt
        phaseProof = detail
        mixedState = snapshot""")
    t=once(t,"        guard bytes[(40*24576)..<1048576].allSatisfy",
             "        guard bytes[(40*24576)..<(1048576-40)].allSatisfy")
    t=once(t, "cursor: ([UInt32]) -> Int) throws -> ([String:Any],Int)",
             "cursor: ([UInt32]) -> Int) throws -> ([String:Any],Int,[Int])")
    t=once(t, "        return (proof,samples)", """        guard let base = tail.taps.data else { throw Failure.owner }
        let nativeShape: [Int] = try withExtendedLifetime(tail) {
            try (0..<5).map { j -> Int in
                guard let count = Int(exactly:base.loadUnaligned(fromByteOffset:1048576-40+j*8,as:UInt64.self))
                else { throw Failure.write }
                return count
            }
        }
        return (proof,samples,nativeShape)""")
    t=once(t,"    init?(_ model: any LanguageModel, _ handle: NativeHandle) {", """    private let accounting: VPBacking
    init?(_ model: any LanguageModel, _ handle: NativeHandle, _ ledger: VPBacking) {
        accounting = ledger""")
    # Avoid untracked Foundation allocations of each copied V operand. The
    # observed comparison uses a separately copied uint16 source, bitwise.
    t=once(t,"    private func bytes(_ a: MLXArray) throws -> Data {\n        let data = a.asData(access:.copy).data",
           "    private func bytes(_ a: MLXArray) throws -> VPOperand {\n        let data = try VPOperand(a)")
    t=once(t,"              data.withUnsafeBytes({ (b: UnsafeRawBufferPointer) in",
           "              data.read({ (b: UnsafeRawBufferPointer) in")
    t=once(t,"func verifyAppend(_ data: Data,", "func verifyAppend(_ data: VPOperand,")
    t=once(t,"        let raw = MLXArray(data,[1,8,range.count,128],dtype:.bfloat16)",
           """        let raw = data.read {
            MLXArray($0,[1,8,range.count,128],type:UInt16.self).view(dtype:.bfloat16)
        }
        eval(raw)
        let checkRaw = try VPOperand(raw)
        guard checkRaw.same(data), Memory.bufferSize([raw,data.array]) ==
              Memory.bufferSize([raw]) + Memory.bufferSize([data.array]) else { throw Failure.write }""")
    t=once(t,"let check = expected.asData(access:.copy).data", "let check = try VPOperand(expected)")
    t=once(t,"slice.asData(access:.copy).data == check", "try VPOperand(slice).same(check)")
    t=once(t,"guard a.count == 64, a == b", "guard a.count == 64, a.same(b)")
    t=once(t,"                source.update(data:raw)", "                raw.read { source.update(bufferPointer:$0) }")
    t=once(t,"try bytes(sv[.ellipsis,start..<end,0...]) == raw", "try bytes(sv[.ellipsis,start..<end,0...]).same(raw)")
    t=once(t,"if one { outputs.update(data:try bytes(out)) }",
           "if one { try bytes(out).read { outputs.update(bufferPointer:$0) } }")
    # Epoch boundaries enclose the entire ownership interval. The only
    # deductions are shard allocations and a guaranteed floor for immutable H.
    t=once(t,"            let h = hidden[j]", """            let held = hidden.enumerated().compactMap { pair in
                pair.offset == j ? nil : pair.element
            }
            try accounting.protect(held,j,index)
            defer { withExtendedLifetime(held) {} }
            let h = hidden[j]""")
    t=once(t,"        withExtendedLifetime(all) {}", """        try accounting.layer(index,state,tape)
        withExtendedLifetime(all) {}""")
    t=once(t,"            eval(hidden)\n            for i in blocks.indices", """            eval(hidden)
            try accounting.boundary(1)
            for i in blocks.indices""")
    t=once(t,"            return argMax(logits[0,-1],axis:-1).item(UInt32.self)", """            let result = argMax(logits[0,-1],axis:-1).item(UInt32.self)
            try withExtendedLifetime(hidden) { try accounting.boundary(2) }
            return result""")
    return t+"\n"+(HERE/"Backing.swift.in").read_text()


def compose(root=PUBLIC):
    s,old=parent(root)
    files=s["sources"]()
    require({k:sha(v) for k,v in files.items()}==old["output"],"diagonal bytes")
    for name,render in (("PromptReader.swift",swift),("MetalBackend.mm",native)):
        k, = [k for k in files if k.endswith("/"+name)]
        files[k]=render(files[k].decode()).encode()
    commands=[["ValueBacking" if v=="ValueDiagonal" else EXE if v=="value-diagonal" else v for v in cmd]
              for cmd in s["commands"]()]
    require(commands[-1][-1]==EXE,"recipe")
    host=s["parent"]()
    receipt = dict(schema=1,study=STUDY,parent=PARENT,role="diagonal-backing",
        prompt=old["prompt"],checkpoint=old["checkpoint"],controls=old["controls"],
        reports=old["reports"],order=ORDER,files={k:sha(v) for k,v in files.items()},
        release=old["release"],modulemap=sha(host["MAP"]),commands=commands,exe=EXE,
        generators={k:sha((HERE/k).read_bytes()) for k in ("overlay.py","Backing.swift.in","review.py")},
        package=host["PACKAGE"],objects=host["OBJECTS"],inputs=host["INPUTS"],stdout_limit=host["CAP"],
        outer_limit=12<<30,kv_cap=2560<<20,launch_allowed=False,cross_authorized=False)
    return files,receipt


if __name__=="__main__":
    print(encode(compose()[1]).decode().rstrip())

"""One source-only neutral-vs-active read, with no change to the answer supplier."""
import hashlib
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
FOLDER=HERE.parent/"FreeRepair"
PARENT="b6268b8d76deb7a22f4cc535b197457184a60caa7a0ed0587d6f201d3abefd7d"
INPUT={
 "source.py":"788182e76cdfd70eb749605e0393106fbb5a1a35eafc356e00dbfa9b171daddf",
 "native.py":"ade1ce20f2c05daa34db0bb3125b4602e388a656625d82f1c7b37c96886b802b",
 "stage.py":"a62c468ceec7b19bc1e18b51562d144f19625d093e6a42180ede662eb672de35",
 "verify.py":"d6e54bae760053a02e3f20497f5aceda50225c8b8b64d36d5e5b1c12e7750f1e",
 "Inject.metal.in":"0821b7779bef52526d4a7a151767aac5a79964c63970b5fc785999e9f10a9d6b",
 "Select.cpp.in":"5fae4291ca729fca00b6cf817f599067aacc04c31e99a8b030b2a0a9a6a5aba9",
 "Side.swift.in":"8de1da0691ebff57eee1b0c68269e087d1c19eab3e663d644234642e7dafe422",
}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def checked(p,want):
    require(p.resolve(strict=True)==p and p.is_file(),"expected source")
    raw=p.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==want,"changed source "+p.name)
    return raw


for k,h in INPUT.items():
    checked(FOLDER/k,h)
X=runpy.run_path(str(FOLDER/"verify.py"))
S,T,F,P,V=(X[k] for k in ("S","T","F","P","V"))
sha,pin,encode,once=(T[k] for k in ("sha","pin","encode","once"))
PROMPT=S["PROMPTS"]["sham"]
PROFILE="k32-v64-sensitivity41-v1"
ROLES=T["ROLES"]
GATE="OS_DECISION_PROBE"
OLD=T["PROFILE"]
COMMAND=S["COMMAND"]
READER=S["PACKED"]
CORE=S["CORE"]


def command(t):
    t=once(t,S["table"](S["PROMPTS"]),S["table"]({"sham":PROMPT}))
    t=once(t,'              let name = env["OS_VALUE_CASE"],','''              env["OS_DECISION_PROBE"] == "41-only",
              let name = env["OS_VALUE_CASE"], name == "sham",''')
    return once(t,OLD,PROFILE)


def engine(t):
    t=once(t,'    const char *role = std::getenv("OS_FREE_REPAIR");',
            '''    const char *only = std::getenv("OS_DECISION_PROBE");
    if (!only || std::strcmp(only,"41-only")) return false;
    const char *role = std::getenv("OS_FREE_REPAIR");''')
    return t


def backend(t):
    t=once(t,"        applyV = split.apply;",'''        applyV = split.apply;
        if (corrections) {
            require(taps.length>=1048576 && taps.contents,"Missing read gate");
            uint32_t flags[2]={};
            memcpy(flags, static_cast<const uint8_t *>(taps.contents)+1023360u, sizeof(flags));
            const uint32_t mode = 0x56460000u+uint32_t(applyV)+4u*uint32_t(observe);
            require(flags[0]==mode && flags[1]==mode+2u, "Stale gate");
        }''')
    t=once(t,"            if (applyV) {","            if (corrections && step==41u) {")
    t=once(t,"Ref(taps,983040u+(i*63u+step)*16u)}","Ref(taps,983040u+(i*63u+step)*16u), Ref(taps,1023360u+(i==0u ? 4u:0u)), Ref(taps,1023488u)}")
    return once(t,"if (observe && step == 42)","if (observe && step == 41)")


def metal(t):
    # Identical code path on the two instrumented arms. V changes only
    # when the *runtime* gate enables it. No expected answer enters the GPU.
    for name in ("repair_osc_cache_attention4_gqa5","repair_osc_watch_packed"):
        old=T["N"]["kernel"](t,name)
        a=once(old,"    device atomic_uint *counters [[buffer(21)]],",
               """    device atomic_uint *counters [[buffer(21)]],
    device const uint *gate [[buffer(22)]],
    device ushort *firstQuery [[buffer(23)]],""")
        a=once(a,"    const uint block = group.z;",'''    const uint flag = gate[0];
    const bool applyValue = (flag & 1u) != 0u;
    if (length != 32746u || (flag & ~7u) != 0x56460000u) badWords += 1u;
    const uint block = group.z;''')
        a=once(a,"        for (uint j = 0; j < 4; ++j) q[i][j] = scale * float(query[128*(head+i) + 4*lane + j]);",
               """        for (uint j = 0; j < 4; ++j) {
            const uint offset = 128u*(head+i)+4u*lane+j;
            const bfloat operand = query[offset];
            q[i][j] = scale * float(operand);
            if (block == 0u && (flag & 6u) == 6u)
                firstQuery[offset] = as_type<ushort>(operand);
        }""")
        a=once(a,"                val[component] = as_type<float>(word << 16u);",
               """                const uint bits = word << 16u;
                badWords += uint(as_type<uint>(raw) == bits);
                val[component] = applyValue ? as_type<float>(bits) : raw;""")
        a=once(a,"as_type<uint>(val[component]) != (word << 16u)",
               "as_type<uint>(val[component]) != (applyValue ? bits : as_type<uint>(raw))")
        t=once(t,old,a)
    return t


def reader(t):
    import json
    t=once(t,json.dumps(list(S["PROMPTS"].values())),json.dumps([PROMPT]))
    t=once(t,OLD,PROFILE)
    t=once(t,"if prompt { expected = try repair.expected(stock,layer,pos,c) }",
           "if prompt && step == 41 { expected = try repair.expected(stock,layer,pos,c) }")
    t=once(t,"        let idHash = Self.sha(","""        // Read back only the generated prefix and layer zero's new append.
        // All 240 prompt planes already have a separate immutable root.
        let preceding = tail.boundary(self,prefix.root,includeCurrent:false)
        let first = tail.boundary(self,prefix.root,includeCurrent:true)
        let idHash = Self.sha(""")
    t=once(t,'"prefix_after_decode":prefix.root, "final":final.record]',
           '''"prefix_after_decode":prefix.root, "final":final.record,
            "probe":["prompt":prefix.root, "prior":preceding, "layer0":first,
                     "step":41,"index":42,"input_position":32745,
                     "prior_bytes":41*48640, "layer0_bytes":1216]]''')
    t=once(t,".advanced(by:1048576),43)",".advanced(by:1048576),42)")
    t=once(t,"words[4] == Int(ids[43]), words[5] == Int(ids[42])",
           "words[4] == Int(ids[42]), words[5] == Int(ids[41])")
    k="    func inspect(_ layout: MixedState) throws -> Int {"
    t=once(t,k,(HERE/"Prefix.swift.in").read_text()+"\n"+k)
    t=once(t,"    static let proofBytes = 40*63*16","""    static let proofBytes = 40*63*16
    private var queryHash = ""
    var gate: UInt32 { 0x56460000 + (apply ? 1 : 0) + (audit ? 4 : 0) }""")
    t=once(t,"        if apply { memset(p.advanced(by:Self.proofStart),0,Self.proofBytes) }",
           """        if base != nil {
            memset(p.advanced(by:Self.proofStart),0,Self.proofBytes)
            p.storeBytes(of:gate,toByteOffset:Self.proofStart+Self.proofBytes,as:UInt32.self)
            p.storeBytes(of:gate+2,toByteOffset:Self.proofStart+Self.proofBytes+4,as:UInt32.self)
        }""")
    t=once(t,"let end = Self.proofStart + (apply ? Self.proofBytes : 0)",
           "let end = base == nil ? Self.proofStart : 1023488 + (audit ? 10240 : 0)")
    t=once(t,"        if apply {\n            for layer in 0..<40 {",
           """        if base != nil {
            let pos = Self.proofStart+Self.proofBytes
            guard bytes.loadUnaligned(fromByteOffset:pos,as:UInt32.self)==gate,
                  bytes.loadUnaligned(fromByteOffset:pos+4,as:UInt32.self)==gate+2,
                  bytes[(pos+8)..<1023488].allSatisfy({ $0 == 255 }) else { throw F.write }
            if audit {
                let q = UnsafeRawBufferPointer(rebasing:bytes[1023488..<end])
                for j in 0..<5120 {
                    let word = q.loadUnaligned(fromByteOffset:2*j,as:UInt16.self)
                    guard word & 0x7f80 != 0x7f80 else { throw F.write }
                }
                var digest = SHA256()
                digest.update(bufferPointer:q)
                queryHash = MixedState.hex(digest.finalize())
            }
            for layer in 0..<40 {""")
    t=once(t,"                    guard total(0) == 8*32704*2, total(1) == changed[layer],",
           """                    if step != 41 {
                        guard (0..<4).allSatisfy({ total($0)==0 }) else { throw F.write }
                        continue
                    }
                    guard total(0) == 8*32704*2, total(1) == changed[layer],""")
    t=once(t,"total(2) == changed[layer],","total(2) == (apply ? changed[layer] : 0),")
    t=once(t,"guard apply, let p = base else { return stock }","guard let p = base else { return stock }")
    t=once(t,"        sampled += 1\n        return result","        sampled += 1\n        return apply ? result : stock")
    t=once(t,'"visited":visits,"applied":applied', '"input_query":queryHash,"visited":visits,"applied":applied')
    t=once(t,"(sampled > 0) == (audit && apply)","(sampled > 0) == audit")
    return t


def compose():
    files,ancestor=T["compose"]()
    require(pin(ancestor)==PARENT,"prior candidate")
    edits={COMMAND:command,READER:reader,CORE+"Engine.cpp":engine,
           CORE+"Metal/MetalBackend.mm":backend,CORE+"Metal/LongContext.hpp":metal}
    for name,fn in edits.items():
        files[name]=fn(files[name].decode()).encode()
    result={k:sha(v) for k,v in files.items()}
    require({k for k in result if result[k]!=ancestor["files"][k]}==set(edits),"changed units")
    plan=dict(ancestor,study="decision-sensitivity-01",profile=PROFILE,parent=PARENT,workload="sham only",
              parent_files=pin(ancestor["files"]),files=result,observer_index=42,
              pulse_step=41,history=42,position=32745,attended=32746,
              prompt_hashes={"sham":PROMPT},sequence=[("sham",mode) for mode in ROLES],
              conditions=[dict(T["environment"](12+j),OS_DECISION_PROBE="41-only") for j in range(4)],
              owner_required=True,history_supplied=False,full_path_qualified=False,diagnostic_only=True,
              source={k:sha((HERE/k).read_bytes()) for k in
                      ("Prefix.swift.in","stage.py","review.py","parents.py")})
    plan["exe"]="decision-41"
    plan["commands"][-1]=[{"FreeRepair":"DecisionRead",T["EXE"]:plan["exe"]}.get(v,v)
                          for v in plan["commands"][-1]]
    return files,plan


if __name__=="__main__":
    print(encode(compose()[1]).decode().rstrip())

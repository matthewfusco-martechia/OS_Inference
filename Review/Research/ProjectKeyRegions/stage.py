"""Build a source-only overlay of the sealed K32 synthetic service probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
GEN = "5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26"
base = HERE.parent/"ProjectSharedKeys/stage.py"
if base.resolve()!=base or sha256(base.read_bytes()).hexdigest()!=GEN:
    raise ValueError("unknown K32 stager")
K = runpy.run_path(str(base))
G,M,encode,digest,require,once = (K[k] for k in ("G","M","encode","digest","require","once"))
MODES = ("GG","KK","KG","GK")
NAMES = ("agent_a","agent_b")
PROFILE = K["PROFILE"].replace("k32v64-shared","keyregions")


def commands():
    return [["combined",f"32704-regions-{i:03}-{MODES[i//2]}","forced","0","0","alone",NAMES[i%2]]
            for i in range(8)]


def reader(s):
    s = once(s,"private final class ProjectLayer:", G["read"](HERE/"Regions.swift.in").decode()+
             "\nprivate final class ProjectLayer:")
    s = once(s,"        func write(_ input: MLXArray, _ base: Int, _ width: Int) {",
        """        let rows = keys.dim(2)
        precondition(shared == 0 && ((start % 2044 == 0 && start < regionCut && rows == 2044)
            || (start == regionCut && rows == 2043) || (start == regionN - 1 && rows == 1)))
        let wide = start < regionCut ? regionPublicG : regionPrivateG
        func write(_ input: MLXArray, _ base: Int, _ width: Int) {
            func expand(_ x: MLXArray) -> MLXArray {
                if base != 0 || width != 64 { return x }
                let col = x.reshaped(-1, 1)
                return concatenated([col, col], axis: 1).reshaped(1, 8, rows, 4)
            }""")
    s = once(s," = part.scales\n", " = expand(part.scales)\n")
    s = once(s," = biases\n"," = expand(biases)\n")
    s = once(s,"write(keys, 0, 32)","write(keys, 0, wide ? 64 : 32)")
    s = once(s,"    private var project: ProjectMapping?", """    private var regionAudit: [String: Any]?
    func regions(_ scope: String, slot: Int) throws -> [String: Any] {
        try enter(scope)
        defer { lane.unlock() }
        try authorization?.requireActive(owner: owner)
        guard let report = regionAudit, branches[slot] != nil, branches.count == 1 else {
            throw EngineError("No active region proof")
        }
        return report
    }
    private var project: ProjectMapping?""")
    s = once(s, "        let buffers = try tail.buffers(tensors)", """        let buffers = try tail.buffers(tensors)
        guard prompt.count == regionN, limit == 64, shared == 0, spec.width == 2044, !reuse,
              audit, mapping == nil, tail.capacity == 32768, regionAudit == nil else {
            throw EngineError("Expected a fresh key-region probe")
        }
        let regionPrefix = try regionSnapshot(tensors, buffers, regionCut)
        let regionBefore = try regionSnapshot(tensors, buffers, regionN)""")
    s = once(s, "        let digest = audit ? try branch.digest(mapping) : nil", """        let digest = audit ? try branch.digest(mapping) : nil
        guard generated.count == 64 else { throw EngineError("Incomplete forced response") }
        let regionAfter = try regionSnapshot(tensors, buffers, regionN)
        let stop = generated.firstIndex { $0 == 151643 || $0 == 151645 }
        let regionAtStop = try stop.map { try regionSnapshot(tensors, buffers, regionN + $0) }
        let regionEnd = try regionSnapshot(tensors, buffers, regionN + 63)
        regionAudit = ["mode": regionMode, "public": regionPrefix, "prompt": regionBefore,
                       "prompt_after": regionAfter, "stop": regionAtStop as Any, "full": regionEnd]""")
    return s


def kernel(s):
    # y=2 remains the exact value writer. G64 keys use y=0 only with the
    # original 64-channel reduction and unchanged code packing.
    s = once(s,"kernel void osc_cache_append4(", """#ifndef OSC_REGION_PRIVATE_G64
#error Missing key region width
#endif
kernel void osc_cache_append4(""")
    s = once(s,"    if (group.y < 2u) {", """    if (group.y == 1u && OSC_REGION_PRIVATE_G64) return;
    if (group.y < 2u && !OSC_REGION_PRIVATE_G64) {""")
    i = s.index("device const bfloat *row = (isValue ? value : key)")
    return s[:i]+once(s[i:],"""            (isValue ? vs : ks)[dest] = bfloat(delta);
            (isValue ? vb : kb)[dest] = bfloat(origin);""","""            if (isValue) {
                vs[dest] = bfloat(delta);
                vb[dest] = bfloat(origin);
            } else {
                ks[2*dest] = ks[2*dest + 1] = bfloat(delta);
                kb[2*dest] = kb[2*dest + 1] = bfloat(origin);
            }""")


def backend(s):
    # Both libraries compile LongContext.hpp, even though only one dispatches append4.
    dc = 'class MetalBackend final : public Backend {'
    s = once(s,dc,'''NSNumber *regionPrivate64() {
    NSArray<NSString *> *args = NSProcessInfo.processInfo.arguments;
    require(args.count == 10 && ([args[4] hasSuffix:@"G"] || [args[4] hasSuffix:@"K"]),
            "Unregistered key-region mode");
    return [args[4] hasSuffix:@"G"] ? @1 : @0;
}

'''+dc)
    s = once(s,'@{@"OSCILLA_SDPA_TK4": @1};',
               '@{@"OSCILLA_SDPA_TK4": @1, @"OSC_REGION_PRIVATE_G64": regionPrivate64()};')
    return once(s,'            NSString *prelude =', '''            opts.preprocessorMacros = @{@"OSC_REGION_PRIVATE_G64": regionPrivate64()};
            NSString *prelude =''')


def contract(s):
    old = ",\n        ".join(map(json.dumps,K["commands"]()))
    new = ",\n        ".join(map(json.dumps,commands()))
    s = once(once(s,old,new),K["PROFILE"],PROFILE)
    s = once(s,"    let receipt = env",'''    let execution = profile + "-" + String(args[4].suffix(2))
    let receipt = env''')
    require(s.count("execution: profile")==2,"lease scope source")
    s = s.replace("execution: profile","execution: execution")
    s = once(s,"// The exact Willow chat fixture is always authorized only as private.",
             "// Deny a foreign owner before any generation using the selected agent's own synthetic input.")
    s = once(s,"foreign: foreign.scope, chat: standard[2]","foreign: foreign.scope, chat: cases[0]")
    return once(s,'                "schema": 1, "route": "combined",',
        '''                "regions": try reader.regions(scope, slot: f.slot),
                "schema": 1, "route": "combined",''')


def compose(combined):
    files,parent = K["compose"](combined)
    require(digest(encode(parent))==PARENT,"wrong shared parent")
    def apply(name,fn):
        files[name] = fn(files[name].decode()).encode()
    apply(G["READER"],reader)
    apply(G["CONTRACT"],contract)
    apply(G["ENTRY"],lambda s:once(s,K["PROFILE"],PROFILE))
    apply(G["HOST"]+"/StopContract.swift",lambda s:once(s,"in order.enumerated() {",
                                                             "in order.prefix(2).enumerated() {"))
    apply(M["KERNEL"],kernel)
    apply(M["BACKEND"],backend)
    apply("build.sh",lambda s:once(s,'sharedkeys combined','keyregions combined'))
    return files,dict(schema=1,parent_stage=PARENT,execution=PROFILE,commands=commands(),
        helpers={n:digest(G["read"](HERE/n)) for n in ("stage.py","Regions.swift.in")},
        cut=30660,n=32704,physical_row=48640,key_groups={"G":64,"K":32},value_group=64,
        files=G["hashes"](files))


stage,check = (K[key] for key in ("stage","check"))
# Rebind in an isolated namespace. Preserve the original exclusive file and inventory checks.
check = FunctionType(check.__code__,dict(check.__globals__,compose=compose))
stage = FunctionType(stage.__code__,dict(stage.__globals__,compose=compose,check=check))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--combined",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None,"output directory required")
        obj=check(args.combined,args.out)
    else:
        obj=stage(args.combined,args.out) if args.out else compose(args.combined)[1]
    print(digest(encode(obj)))

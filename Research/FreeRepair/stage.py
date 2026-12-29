"""Emit a source manifest only. No compiler, model, process or queue access."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"source.py"))
N=runpy.run_path(str(HERE/"native.py"))
once=N["once"]
need,sha,pin,encode=(S[k] for k in ("need","sha","pin","encode"))
OLD_FILES="8c7397c924a25b5f0084ebf2a62d3c4c3cad6966829dfc2965b03eefa82b8bcb"
ROLES=("reference","shadow","change","observed")
SCHEDULE=tuple((name,arm) for name in S["PROMPTS"] for arm in ROLES)
EXE="free-vfix"
PITCH,NROWS=33792,32704
PROFILE=S["CONTROL"]


def commands():
    # Read only the build recipe declarations in the pinned host. The original
    # verifies the actual objects separately, under supervised ownership.
    raw=S["D"]["read"](S["D"]["HOST"])
    ctx=dict(Path=Path,V={"S":S["W"]})
    keys={"MAP","RELEASE","PACKAGE","COMMAND","DEPS","NATIVE","NATIVE_OBJ","EXE","CAP"}
    selected=[node for node in ast.parse(raw).body if
              isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and
              node.targets[0].id in keys or isinstance(node,ast.FunctionDef) and node.name=="commands"]
    need(len(selected)==len(keys)+1,"command declarations")
    exec(compile(ast.Module(body=selected,type_ignores=[]),"approved recipe","exec"),ctx)
    ctx["OBJECTS"]=[n+".o" for n in ctx["DEPS"]]
    recipe=ctx["commands"]()
    recipe[-1]=[{"MixedProbeHost":"FreeRepair","mixed-probe":EXE}.get(k,k) for k in recipe[-1]]
    need(len(recipe)==5 and len(ctx["OBJECTS"])==20 and recipe[-1][-1]==EXE and
         ctx["RELEASE"]==S["D"]["RELEASE"],"Release role")
    return dict(commands=recipe,objects=ctx["OBJECTS"],modulemap=sha(ctx["MAP"]),stdout_limit=ctx["CAP"],
                release=ctx["RELEASE"],package=ctx["PACKAGE"],exe=EXE)


def environment(i):
    need(type(i) is int and 0<=i<len(SCHEDULE),"no extra jobs")
    case,mode=SCHEDULE[i]
    return dict(OS_VALUE_CASE=case,OS_VALUE_PHASE="64-64",OS_VALUE_CHECKPOINT=S["D"]["CHECKPOINT"],
                OS_FREE_REPAIR=mode,OS_VALUE_OBSERVE=str(int(mode in ("shadow","observed"))))


def command(t):
    t=once(t,S["table"]({"original":S["D"]["PROMPT"]}),S["table"](S["PROMPTS"]))
    t=once(t,'["64-64", "32-32"].contains(mode)','mode == "64-64"')
    t=once(t,'              let root = env["OSCILLA_MODEL_DIR"],','''              let correction = env["OS_FREE_REPAIR"],
              ["reference","shadow","change","observed"].contains(correction),
              (watch == "1") == (correction == "shadow" || correction == "observed"),
              let root = env["OSCILLA_MODEL_DIR"],''')
    return once(t,'              state["profile"] as? String == mode,','''              let repair = layer["repair"] as? [String:Any],
              repair["profile"] as? String == "k32-v64-prompt-vfix1",
              repair["role"] as? String == correction,
              state["profile"] as? String == mode,''')


def reader(t):
    t=once(t,'["64-64", "32-32"].contains(policy)','policy == "64-64"')
    t=once(t,'static let committedPrompts: Set<String> = ["'+S["D"]["PROMPT"]+'"]',
           'static let committedPrompts: Set<String> = '+json.dumps(list(S["PROMPTS"].values())))
    t=once(t,"        guard let layers = ValueLayer(model,handle,backing)",
           """        let repair = try PromptVFix(observing)
        guard let layers = ValueLayer(model,handle,backing,repair)""")
    t=once(t,"    init?(_ model: any LanguageModel, _ handle: NativeHandle, _ ledger: VPBacking) {",
           """    private let fixes: PromptVFix
    init?(_ model: any LanguageModel, _ handle: NativeHandle, _ ledger: VPBacking, _ repair: PromptVFix) {
        fixes = repair""")
    t=once(t,"                raw.read { source.update(bufferPointer:$0) }",
           """                raw.read { source.update(bufferPointer:$0) }
                try fixes.append(raw,index,j,start,m,cache.innerState(),tape)""")
    t=once(t,"        let (snapshot,taps,nativeShape) = try audit.runSplit(tensors:tensors,",
           """        let split = try repair.views(buffers)
        let (snapshot,taps,nativeShape) = try audit.runSplit(repair:repair,tensors:tensors,""")
    t=once(t,"let ok = withExtendedLifetime((tensors, observed)) {",
           "let ok = withExtendedLifetime((tensors, observed, repair)) {")
    t=once(t,"osc_generate_tail(native, prompt, prompt.count, buffers, buffers.count,",
           "osc_generate_tail(native, prompt, prompt.count, split, split.count,")
    t=once(t,'        detail["backing"] = receipt','''        detail["backing"] = receipt
        detail["repair"] = try repair.receipt()''')
    t=once(t,"    func runSplit(tensors:","    func runSplit(repair: PromptVFix, tensors:")
    t=once(t,"        let ids = try withExtendedLifetime((tensors,tail))",
           """        try repair.prepare(tail.taps)
        let ids = try withExtendedLifetime((tensors,tail))""")
    t=once(t,"try tail.verify(descriptors)","try tail.verify(descriptors,repair)")
    t=once(t,"    func verify(_ source: [OscProjectView])","    func verify(_ source: [OscProjectView], _ repair: PromptVFix)")
    t=once(t,"        guard bytes[(40*24576)..<(1048576-40)].allSatisfy({ $0 == 255 }) else { throw F.write }",
           "        try repair.inspect(bytes)")
    t=once(t,"let expected = Float(code)*bf(base+1,index)+bf(base+2,index)",
             """let stock = Float(code)*bf(base+1,index)+bf(base+2,index)
                                let expected: Float
                                if prompt { expected = try repair.expected(stock,layer,pos,c) }
                                else { expected = stock }""")
    # Earlier stops can leave an arbitrary forced token at 43. Include its ID
    # only in the post-drain rank check, without restricting greedy generation.
    t=once(t,"        var winner = 0, outside: Int?", """        let candidates = Set(Self.candidates + [words[4]]).sorted()
        var winner = 0, outside: Int?""")
    return t+(HERE/"Side.swift.in").read_text()


def compose():
    f=S["parent"]()
    before={k:sha(v) for k,v in f.items()}
    need(pin(before)==OLD_FILES,"unrecognized backing sources")
    N["adapt"](f,S["CORE"])
    for name,fn in ((S["COMMAND"],command),(S["PACKED"],reader)):
        f[name]=fn(f[name].decode()).encode()
    out={k:sha(v) for k,v in f.items()}
    changed={k for k in before if before[k]!=out[k]}
    need(changed=={S["COMMAND"],S["PACKED"]}|{S["CORE"]+k for k in
        ("Backend.hpp","include/OscillaEngine.h","Engine.cpp","Metal/LongContext.hpp","Metal/MetalBackend.mm")},
        "unexpected edit")
    info=dict(schema=1,study="free-repair-01",profile=PROFILE,parent=S["BASE"],parent_files=OLD_FILES,
              source={n:sha((HERE/n).read_bytes()) for n in (
                 "source.py","native.py","stage.py","Select.cpp.in","Side.swift.in","Inject.metal.in","verify.py")},
              input_sources={str(k.relative_to(S["ROOT"])):v for k,v in S["PINS"].items()},files=out,
              checkpoint=S["D"]["CHECKPOINT"],inputs=S["BACK"]["MODEL"],prompt_hashes=S["PROMPTS"],
              sequence=SCHEDULE,conditions=[environment(i) for i in range(len(SCHEDULE))],**commands(),
              rows=NROWS,pitch=PITCH,k=32,v=64,tail=512,reserve=2560,side_bytes=40*8*PITCH*8,
              kv_limit=2560<<20,process_limit=12<<30,workload="seen first five",unassisted=True,
              launch_allowed=False,release_eligible=False,timing_eligible=False)
    return f,info


if __name__=="__main__":
    print(encode(compose()[1]).decode().rstrip())

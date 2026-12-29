"""Read-only, in-memory source composition. No build or worker entry point."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HOST="Research/MixedProbeHost/host.py"
PROOF="Research/ValueBacking/overlay.py"
R="Review/"
RULE=R+"Research/ProjectChoiceMargin/Margin.swift.in"
PASS=R+"Sources/OscillaKernels/Metal/Attention.metal.swift"
ARGMAX=R+"Sources/OscillaKernels/Metal/Argmax.metal.swift"
HOST_PIN="5de6dfd451a20b2acbabf89bf96a40a372bd900d033c0e20e4d8075c7ed6deed"
RELEASE="f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6"
DIAG="f7cdcd26381505683c26602ce114723067bb501c705b5bab5ec3a7d32c7d4f48"
PINS={
    HOST:"41ea04384df23736cdc7bf095398f63fc126f3bd8a8b4dd1d3c8bf0ffa2889ef",
    PROOF:"6478eb5d8463cd67469a12649a79f83de6c9a94ba7d7526d528675274b05d6ef",
    RULE:"09c455651d01e64f35af91715f391313c68ca6b0c3cfc3d9e499948ce969b16e",
    PASS:"56f53d0fb929f1ae1baf9907d0cd883ce99ddac33b951232697eebe5b59182d0",
    ARGMAX:"33221b25d34c8395ede120f9d2e9576f9c6533f33008407029b967e167320ea2",
}
ORDERS=("sham","original","exchange")
JOBS=[(n,enabled) for enabled in (False,True) for n in ORDERS]
EXE="cast-observer"
TAPS=[262144,5750784]


def digest(b):
    return sha256(b).hexdigest()


def canonical(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def pin(x):
    return digest(canonical(x))


def read(p,h=None):
    if p.resolve(strict=True)!=p or not p.is_file():
        raise ValueError("source alias")
    b=p.read_bytes()
    if h is not None and digest(b)!=h:
        raise ValueError("source pin "+p.name)
    return b


def module(p,h):
    read(p,h)
    return runpy.run_path(str(p))


N=module(HERE/"native.py",None)
once,between,require=(N[k] for k in ("once","between","require"))


def baseline():
    d=module(HERE.parent/"NumeratorCast/check.py",DIAG)
    for f,h in d["SOURCES"].items():
        read(d["REVIEW"]/f,h)
    b={n:d["load"](n) for n in d["INDEX"]}
    cat,decisions,totals,_=d["controls"](b)
    require(totals=={"g64":[12,0],"k32":[21,1]} and set(cat)==set(ORDERS),"published scores")
    _,doc,rows=b["choice-01"]
    anchors={}
    for i,n in enumerate(ORDERS):
        x=doc["cases"][2*i+1]
        ids=cat[n][1]
        require(x["name"]==n and x["mode"]=="on" and x["token_ids"]==ids and
                d["D"]["stop"](ids)==(55 if n=="exchange" else 48),"choice order")
        anchors[n]=dict(ids=ids,requested=cat[n][0],prompt=x["state"]["prompt_sha256"],
                        active=rows[2*i+1]["active_kv"],records=rows[2*i+1]["choice"]["records"],
                        decisions=decisions[n],correct=x["correct_positions"],strict=x["exact"])
    return d,anchors


def reader(s,removed):
    # The mixed observer stays off. Its existing immutable prompt and writable
    # tail are retained, with a separate post-drain receipt in the same arena.
    for h in removed:
        s=once(s,'        "'+h+'",\n',"")
    s=once(s,'guard prompt.count == Self.n,','guard !mixed, prompt.count == Self.n,')
    s=once(s,'"tap_bytes":262144','"tap_bytes":NativeTail.castBytes')
    require(s.count('262144')==4,"original taps")
    s=s.replace('262144','NativeTail.castBytes')
    s=once(s,'        let views = try inspect(tensors,descriptors)',"""        let views = try inspect(tensors,descriptors)
        let backing = Memory.bufferSize(tensors)
        guard !mixed, !observe, backing >= Self.pitch*row else { throw Failure.mapping }""")
    s=once(s,'        let proof: [String:Any] = [','        var proof: [String:Any] = [')
    s=once(s,'        return (proof,samples,try tail.checkedWrites(sealedWrites))',"""        guard Memory.bufferSize(tensors)==backing else { throw Failure.owner }
        proof["cast"] = try tail.castReport(ids,backing)
        return (proof,samples,try tail.checkedWrites(sealedWrites))""")
    # Remove the disabled mixed-only records verifier. It would inspect legacy
    # poison in the last 40 bytes now occupied by allocation counters.
    old=between(s,'    func verify(_ source: [OscProjectView]) throws -> Int {','\n}\n\nprivate extension MixedState')
    s=once(s,old,"""    func verify(_ source: [OscProjectView]) throws -> Int {
        guard !observe, !mixed, source.count==240 else { throw Failure.write }
        return 0
    }""")
    margin=read(ROOT/RULE,PINS[RULE]).decode()
    margin=once(margin,between(margin,"    let mode:","    private static func read("),"")
    margin=once(margin,"private static func read(","static func read(")
    for a,b in (("ActiveKV.Failure.history","MixedState.Failure.write"),
                ("ActiveKV.Failure.extent","MixedState.Failure.finite"),("ActiveKV.hex","MixedState.hex")):
        margin=margin.replace(a,b)
    return s+"\n"+margin+read(HERE/"Observer.swift.in").decode()


def command(s,removed):
    for h in removed:
        line,=[l for l in s.splitlines(True) if h in l]
        s=once(s,line,"")
    s=once(s,'["k32", "k32-vbf4"].contains(mode)','mode == "k32"')
    s=once(s,'["0", "1"].contains(watch),','''watch == "0",
              let scope = env["OS_CAST_OBSERVER"], ["0","1"].contains(scope),''')
    s=once(s,'var callbacks = 0','''let start = DispatchTime.now().uptimeNanoseconds
        var callbacks = [UInt64]()''')
    s=once(s,'callbacks += 1','callbacks.append(DispatchTime.now().uptimeNanoseconds - start)')
    s=once(s,'callbacks == 64','callbacks.count == 64')
    s=once(s,'["state": state,','["callback_ns":callbacks,"state": state,')
    return s.replace("MixedCommand","CastCommand").replace("Mixed probe","Cast probe")


def engine(e):
    e=once(e,'policy && (mixed || std::strcmp(policy,"k32")==0)','policy && !mixed && std::strcmp(policy,"k32")==0')
    return once(e,'        claim(split->taps.data,split->taps.bytes,262144);','''        const char *flag = std::getenv("OS_CAST_OBSERVER");
        require(flag && (!std::strcmp(flag,"0") || !std::strcmp(flag,"1")) && !split->observe,
                "Missing observer condition");
        claim(split->taps.data,split->taps.bytes,flag[0]=='1' ? 5750784 : 262144);''')


def environment(i):
    require(type(i) is int and 0<=i<len(JOBS),"fixed slot")
    n,on=JOBS[i]
    return dict(OS_MIXED_CASE=n,OS_CAST_OBSERVER=str(int(on)),OS_RESEARCH_VALUE="k32",
                OS_TAIL_OBSERVE="0",OS_MIXED_CHECKPOINT="19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754")


def compose():
    for k,v in PINS.items():
        read(ROOT/k,v)
    h=module(ROOT/HOST,PINS[HOST])
    b=module(ROOT/PROOF,PINS[PROOF])
    old=h["manifest"]()
    require(pin(old)==HOST_PIN and old["release"]==RELEASE,"parent role")
    files=h["sources"]()
    require({k:digest(v) for k,v in files.items()}==old["files"],"parent overlay")
    d,a=baseline()
    omit=[h["PROMPTS"][n] for n in h["PROMPTS"] if n not in ORDERS]
    require(all(h["PROMPTS"][n]==a[n]["prompt"] for n in ORDERS),"order aliases")

    def patch(s):
        t=b["native"](s)
        t=once(t,"taps.length >= 1048576","taps.length >= 262144")
        t=once(t,"+1048576-sizeof(proof)","+262144-sizeof(proof)")
        return N["backend"](t)
    edits={"MetalBackend.mm":patch,"Engine.cpp":engine,"Command.swift":lambda s:command(s,omit),
           "PromptReader.swift":lambda s:reader(s,omit),
           "LongContext.hpp":lambda s:N["metal"](s,read(ROOT/PASS,PINS[PASS]).decode(),
                                                 read(HERE/"Check.metal.in").decode())}
    for name,fn in edits.items():
        key,=[k for k in files if Path(k).name==name]
        files[key]=fn(files[key].decode()).encode()
    changed={Path(k).name for k,v in files.items() if digest(v)!=old["files"][k]}
    require(changed==set(edits) and not any(v.encode() in source for source in files.values() for v in omit),
            "overlay extent")
    commands=h["commands"]()
    require(commands[-1][-1]==h["EXE"],"link role")
    commands[-1][-1]=EXE
    controls={n:dict(prompt=v["prompt"],predictions=d["D"]["digest_ids"](v["ids"]),
                     prefill=v["active"]["prefill"]["sha256"],final=v["active"]["final"]["sha256"],
                     snapshot=[r["payload_sha256"] for r in v["records"]]) for n,v in a.items()}
    return files,dict(schema=1,study="cast-observer-01",parent=HOST_PIN,release=RELEASE,
                      diagnosis=DIAG,indexes=d["INDEX"],public=PINS,
                      local={f:digest(read(HERE/f)) for f in ("stage.py","native.py","Check.metal.in",
                                                              "Observer.swift.in","review.py")},
                      files={k:digest(v) for k,v in files.items()},commands=commands,controls=controls,
                      exe=EXE,role="cast-observer",checkpoint=old["checkpoint"],inputs=old["inputs"],
                      objects=old["objects"],modulemap=old["modulemap"],package=old["package"],
                      prompts={n:a[n]["prompt"] for n in ORDERS},stdout_limit=old["stdout_limit"],
                      schedule=[environment(i) for i in range(6)],native_steps=[41,47],
                      jobs=6,predictions=[42,48],taps=TAPS,blocks=256,vocab=151936,
                      performance_eligible=False,release_eligible=False,launch_authorized=False)


if __name__=="__main__":
    print(pin(compose()[1]))

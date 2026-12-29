"""Generate a dedicated warm K32/V64 probe. No collection, execution or model access."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = "5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26"
PARENT = "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
G64 = "8901db4f5e1448c775d6dc962e2a3c2371134186dbc74909f46aa6cc05d26f4f"
SHARED_PLAN = "fa760845b26f0cd2973295c24fe7affea58c45d1d073fe5d5b90bcf7ebfca847"
SHARED_STAMP = "595af0d00b5552ede24b4db76009ccb64a4af13a060f9d3a611d44ab698433e7"
CONTROL = "ceabec2bc7cead9eedf0d074de5464fcc4773c2e6daa647ff13e5b68470aa544"
CHAT = "9d8c718b41e69afb542cf80ea75bf5234a974244cb8c301daae635e318de179a"
BANK = ROOT/"docs/prefill/project-cycle2/evidence"
CANCEL = ["combined","32704-receiver-003","natural","1","1","contract","agent_a","agent_b","chat_short"]
GEN = HERE.parent/"ProjectSharedKeys/stage.py"
if GEN.resolve()!=GEN or sha256(GEN.read_bytes()).hexdigest()!=SHARED:
    raise ValueError("changed K32 transform")
K = runpy.run_path(str(GEN))
G = K["G"]
PROFILE = K["PROFILE"]
digest, read, require, once, encode = (K[k] for k in ("digest","read","require","once","encode"))
WARM = json.loads(K["trusted"](BANK/"w-screen-32704-01/data/plan.json",G64).read_bytes())
SRC, BUILD, READER = G["HOST"], G["BUILD"], G["READER"]


def allowlist():
    # Use exact labels AND ring settings from the published screen. The sole
    # non-interactive command is the earlier forward cancellation contract.
    rows = [CANCEL+["contract"]]+[c+[v] for c,v in zip(WARM["commands"],WARM["arms"],strict=True)]
    return ",\n            ".join(json.dumps(c) for c in rows)


def compose(base, combined):
    files = G["inventory"](base)
    build = read(base/BUILD)
    origin = digest(encode(G["hashes"]({**files,BUILD:build})))
    require(origin==WARM["sources"] and WARM["n"]==32704 and WARM["profile"]=="screen",
            "changed warm parent")
    shared, manifest = K["compose"](combined)
    require(digest(encode(manifest))==PARENT and manifest["execution"]==PROFILE,
            "changed shared-key parent")
    original = G["inventory"](combined)
    for path in (K["M"]["KERNEL"], K["M"]["BACKEND"], K["CORE"]+"Metal/ProjectAttention.hpp",
                 K["CORE"]+"ProjectBudget.cpp", SRC+"/StopContract.swift", SRC+"/AdmissionContract.swift"):
        require(files[path]==original[path] and original[path]!=shared[path],"foreign shared source")
        files[path]=shared[path]

    def patch(name, before, after):
        files[name]=once(files[name].decode(),before,after).encode()

    prefix = K["CORE"]+"ProjectPrefix.cpp"
    patch(prefix,"2 * (64 + 4 + 4)","(64 + 8 + 8 + 64 + 4 + 4)")
    patch(prefix,"i % 3 == 0 ? 64 : 4","i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)")
    # Warm has independent extent checks in generate AND dynamicDecode.
    engine = K["M"]["ENGINE"]
    narrow = b"i % 3 == 0 ? 64 : 4"
    require(files[engine].count(narrow)==2,"unreviewed dynamic extents")
    files[engine]=files[engine].replace(narrow,b"i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)")
    files[READER] = K["reader"](files[READER].decode()).encode()
    patch(SRC+"/WarmControl.swift", "049039a092fcd537f86216f54b6f00ed57cb2a644f33a7dc1b1ae784f85549da",CHAT)
    patch(G["ENTRY"],K["ORIGINAL"],PROFILE)
    patch(G["ENTRY"],"        _ = try WarmMode.selection.get()",'''        let keysEnv = ProcessInfo.processInfo.environment
        let keysArgs = CommandLine.arguments
        let keysAllowed: [[String]] = [
            '''+allowlist()+'''
        ]
        let selected = try WarmMode.selection.get()
        guard keysEnv["OS_PROJECT_WARM_KEYS"] == "1", keysEnv["OS_REQUIRE_POWER"] == "1",
              keysEnv["OS_PROJECT_COMBINED_ACK"] == "1",
              keysArgs.count >= 4, keysArgs[2] == "32704",
              keysAllowed.contains(Array(keysArgs.dropFirst(3)) + [selected?.rawValue ?? "contract"])
        else { throw EngineError("Unregistered warm K32 command") }''')
    builder = once(G["builder"](build).decode(), "-DOS_PROJECT_BACKGROUND_RELEASE ", "")
    builder = once(builder,'set -- "$xroot" background combined','set -- "$xroot" warmkeys warm')
    files["build.sh"] = builder.encode()
    return files, dict(schema=1, source_sha256=origin, revision=WARM["revision"], source_plan=G64,
                       execution=PROFILE,parent_stage=PARENT,parent_generator=SHARED,
                       generator=digest(read(HERE/"stage.py")),cache=manifest["cache"],
                       commands=WARM["commands"],arms=WARM["arms"],contract=CANCEL,
                       controls_sha256=CONTROL,files=G["hashes"](files))


def check(base,combined,out):
    out=Path(out).absolute()
    files,receipt=compose(base,combined)
    require(out.resolve()==out and read(out/"stage.json")==encode(receipt) and
            read(out/"build.sh")==files.pop("build.sh") and G["inventory"](out)==files,"stale stage")
    return receipt


def stage(base,combined,out):
    out=Path(out).absolute()
    require(out.resolve()==out and ".build" in out.parent.parts,"new private build directory required")
    files,receipt=compose(base,combined)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,raw in {**files,"stage.json":encode(receipt)}.items():
        dest=out/name
        dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(raw)
    return check(base,combined,out)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=ROOT.parent/"project-warm-interactive")
    parser.add_argument("--combined",type=Path,default=ROOT.parent/"project-combined")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None,"missing output")
        value=check(args.base,args.combined,args.out)
    elif args.out:
        value=stage(args.base,args.combined,args.out)
    else:
        value=compose(args.base,args.combined)[1]
    print(digest(encode(value)))

"""Source-only K32/V64 controls 00..04. No saved prefix, native launch or archive authority."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
CAP = HERE.parent/"ProjectRestoreCap/stage.py"
KEYS = HERE.parent/"ProjectSharedKeys/stage.py"
CAP_GENERATOR = "d03fa1390829bd87c9656d8845c54a41f07b864aca4a2c3420de61d301468b5e"
CAP_STAGE = "2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8"
CAP_TREE = "5ef151889194d43ed328a1002b77c819ea3dd5ddb5027b8066ff25bf281e8d8a"
CAP_PIN = "dd3ff30752c55c6cfa1bd6b0347f5146a3a009fb99eb4805762fa5fd9a4cb8c6"
SHARED_GENERATOR = "5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26"
SHARED_STAGE = "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
SHARED_PIN = "fa760845b26f0cd2973295c24fe7affea58c45d1d073fe5d5b90bcf7ebfca847"
RELEASE = "322c7186e8e97793b08a15c0334066ad659a7c46b63793a18cc44d05f6fbe6d0"
SOURCE = "cc8318f7d9ac781040506f08f4edbf2a1625cd6dd3d955415831441bf362a591"
BASE = "parent-cap"
FLAG = "OS_PROJECT_RESTORE_KEYS"
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-k32v64-fresh-controls-v1"
JOBS = ("fresh-a","fresh-b","fresh-edited-a","fresh-edited-b","fresh-chat")
ROW = 48640
RESERVE = 2560*ROW
UNCHANGED = ("ArchiveIO.cpp.o","Checkpoint.mm.o")
CHANGED = ("Engine.cpp.o","MetalBackend.mm.o","ProjectBudget.cpp.o","ProjectPrefix.cpp.o")


def pinned(path,pin):
    if path.resolve()!=path or not path.is_file() or path.stat().st_size>2**21:
        raise ValueError("invalid source or plan")
    data=path.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError("changed source or plan")
    return data


pinned(CAP,CAP_GENERATOR)
pinned(KEYS,SHARED_GENERATOR)
C=runpy.run_path(str(CAP))
K=runpy.run_path(str(KEYS))
R,F,BIN,HOST,BUILD,LIMIT=(C[k] for k in ("R","F","BIN","HOST","BUILD","LIMIT"))
require,read,tree,digest,encode=(C[k] for k in ("require","read","tree","digest","encode"))
READER=F["READER"]
CORE=K["CORE"]
MATCHED={
    CORE+"Metal/LongContext.hpp":"4435d7d6ad0c4e540e502d295e4173dcaa62f9e7bed2ef7f162791aafe54f4be",
    CORE+"Metal/MetalBackend.mm":"b76e3f70bfe962502650f6fbd15fe4f90058875dcc0d1b0b794916d8b59d1dea",
    CORE+"Metal/ProjectAttention.hpp":"634257d2d38dffed84ce529cfea31bb9cb515fa8307dfb5a5ea40ad0280c171d",
    CORE+"ProjectBudget.cpp":"fe0736d4becc397eaa6ad3015197029963ffc8136e5e502b7c48a431825fa490",
    F["SESSION"]+"AdmissionContract.swift":"08cb39b399c6e9e332596b68db37c4b1899d4d9140927e4f9a5d344eabddaf44",
}


def baseline():
    p=json.loads(pinned(BANK/"rc-32704-01/data/plan.json",CAP_PIN))
    build=R["validate"](p["build"],C["receipt"]())
    require(p["size"]==32704 and tuple(p["jobs"][:5])==JOBS and
            digest(encode(build["release"]))==RELEASE and
            set(build["objects"])==set(UNCHANGED+CHANGED),"wrong cap identity")
    return build


def proof():
    pinned(CAP,CAP_GENERATOR)
    pinned(KEYS,SHARED_GENERATOR)
    require(digest(encode(C["receipt"]()))==CAP_STAGE and C["SOURCE"]==CAP_TREE,"cap source drift")
    baseline()
    p=json.loads(pinned(BANK/"sharedk32-32704-01/data/plan.json",SHARED_PIN))
    require(p["stage"]==SHARED_STAGE and p["profile_label"]==K["PROFILE"]!=PROFILE
            and (p["key_group"],p["value_group"],p["kv_bits"],p["row_bytes"],p["reserve"])
            ==(32,64,4,ROW,RESERVE),"wrong key profile")
    for name,pin in K["GEN"].items():
        pinned(HERE.parent/name,pin)
    pinned(KEYS.parent/"Append.swift.in",K["APPEND"])


def host(text):
    """Keep the original input composition, service calls, clock and receipt, excise storage."""
    def section(start,end,replacement=""):
        nonlocal text
        require(text.count(start)==1,"ambiguous section")
        lo=text.index(start)
        text=text[:lo]+replacement+text[text.index(end,lo+len(start)):]
    def change(old,new):
        nonlocal text
        text=K["once"](text,old,new)
    change(K["ORIGINAL"],PROFILE)
    change("// benchmark driver supplies an ephemeral experiment key over stdin for restart.",
           "// fresh-control runner accepts no restart, storage path or key.")
    section("private struct ResearchKey: ArchiveKeys {","private typealias Record =")
    section("    static let actions = ","    static func main()",
            "    static let actions = "+json.dumps(JOBS)+"\n\n")
    change('["8192", "32704"].contains(argv[2])','argv[2] == "32704"')
    section("        let edit = [2,3,8,9].contains(index)","        let root = URL(",'''        guard n == 32704, (0..<5).contains(index), env["OS_PROJECT_RESTORE_KEYS"] == "1",
              env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROJECT_RESTORE_FIT"] == nil,
              env["OS_RESTORE_TILE"] == nil, env["OS_PROJECT_RESTORE_CHUNK_MARKS"] == nil,
              env["MLX_METAL_GPU_ARCH"] == nil
        else { throw ArchiveError.invalid }
        let edit = index == 2 || index == 3, fit = false
''')
    change("        let key = try folder == nil ? nil : ResearchKey()\n","")
    change("        try phases.start(loaded: loaded)","        try phases.start(loaded: false)")
    section("        let identity = try lease.identity()","        var turns = [Record]()",'''        _ = try lease.identity()
        try lease.requireActive(owner: scope)
        let disk = Record()
''')
    change("                let reused = loaded && slot != 2 ? hit : 0","                let reused = 0")
    change("u.prefixUsed == (saving ? cap : reused)","u.prefixUsed == 0, u.sharedTokens == 0")
    change("reuse: loaded || saving, audit: true","reuse: false, audit: true")
    section("            if saving, let folder, let key {","\n        }\n\n        try audit()")
    section("        case 5: try run(","\n        }\n        try lease.requireActive(owner: scope)",
            "        default: throw ArchiveError.invalid")
    require(all(word not in text for word in ("ResearchKey","FileHandle.standardInput","ProjectArchive(",
            "runner.exportPrefix","runner.restorePrefix","fitRestore:",'interrupt:true',"loaded || saving"))
            and text.count('env["'+FLAG+'"] == "1"')==1,"nonfresh path")
    return text


def overlay(base):
    proof()
    require(tree(base)==CAP_TREE,"wrong cap parent")
    files=dict(base)
    def patch(path,old,new):
        C["S"]["patch"](files,path,old.encode(),new.encode())
    m=K["M"]
    src=files[m["KERNEL"]].decode()
    files[m["KERNEL"]]=K["S"]["kernel"](src,m["_metal"](src),32).encode()
    patch(m["BACKEND"],"size(c.kv_heads*2,2),size(32)","size(c.kv_heads*2,3),size(32)")
    path=CORE+"Metal/ProjectAttention.hpp"
    needle=b"float4 key = osc_unpack4(project ? pkc : kc,"
    require(files[path].count(needle)==2,"generic and GQA5 keys required")
    files[path]=files[path].replace(needle,needle.replace(b"osc_unpack4",b"osc_unpack_narrow"))
    for path in (m["ENGINE"],CORE+"ProjectPrefix.cpp"):
        patch(path,"i % 3 == 0 ? 64 : 4","i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)")
    for path in (CORE+"ProjectPrefix.cpp",CORE+"ProjectBudget.cpp",F["SESSION"]+"AdmissionContract.swift"):
        patch(path,"2 * (64 + 4 + 4)","(64 + 8 + 8 + 64 + 4 + 4)")
    patch(CORE+"ProjectBudget.cpp","Every scale plane stores four bytes per head and row across eight heads.",
          "Value scales still need the largest alignment of 512 rows for 16 KiB pages.")
    require(all(digest(files[k])==v for k,v in MATCHED.items()),"K32 arithmetic drift")
    files[READER]=K["reader"](files[READER].decode()).encode()
    at="        return try generateLocked(prompt, scope: scope, agent: agent, shareable: shareable,"
    patch(READER,at,"""        guard authorization != nil, project == nil, branches.isEmpty, serviceAdmissions.isEmpty,
              !reuse, audit, serviceChat == nil,
              ((agent == 0 || agent == 1) && prompt.count == 32704 && limit == 64 && shareable == 30660)
                || (agent == 2 && prompt.count == 2048 && limit == 256 && shareable == 0)
        else { throw ProjectAccessError.mismatched }
"""+at)
    files[HOST]=host(files[HOST].decode()).encode()
    return files


def render(original):
    return overlay(C["render"](original))


def receipt():
    proof()
    return dict(schema=1,parent=F["REV"],source=SOURCE,cap_stage=CAP_STAGE,cap_source=CAP_TREE,
                cap_generator=CAP_GENERATOR,cap_pin=CAP_PIN,shared_stage=SHARED_STAGE,
                shared_generator=SHARED_GENERATOR,shared_pin=SHARED_PIN,append=K["APPEND"],
                generator=digest(read(HERE/"stage.py")),switch=FLAG,execution=PROFILE,
                jobs=list(JOBS),size=32704,row_bytes=ROW,reserve_bytes=RESERVE,
                loaded_cache_limit_bytes=LIMIT,loaded=False,release_sha256=RELEASE)


def validate_build(obj):
    item=R["validate"](obj,receipt())
    before=baseline()
    prior={before["binary"],*before["objects"].values(),*before["release"].values()}
    changes={item["binary"],*(item["objects"][k] for k in CHANGED)}
    require(item["release"]==before["release"] and len(changes)==1+len(CHANGED) and changes.isdisjoint(prior) and
            all(item["objects"][k]==before["objects"][k] for k in UNCHANGED) and
            set(item["objects"])==set(UNCHANGED+CHANGED),
            "unexpected Release, native object or executable identity")
    return item


def inherit(fn,**changes):
    return FunctionType(fn.__code__,dict(fn.__globals__,**changes),
                        fn.__name__,fn.__defaults__,fn.__closure__)


check=inherit(C["check"],S=C,BASE=BASE,SERVICE_STAGE=CAP_STAGE,overlay=overlay,
              SOURCE=SOURCE,receipt=receipt)
stage=inherit(C["stage"],S=C,BASE=BASE,SERVICE_STAGE=CAP_STAGE,render=render,
              SOURCE=SOURCE,receipt=receipt,check=check)
build_receipt=inherit(C["build_receipt"],check=check,validate_build=validate_build)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-build",action="store_true")
    args=cli.parse_args()
    if args.out is None:
        require(not (args.check or args.check_build) and tree(render(F["inventory"](args.parent)))==SOURCE,
                "changed source")
        result=receipt()
    else:
        fn=build_receipt if args.check_build else check if args.check else stage
        result=fn(args.parent,args.out)
    print(encode(result).decode(),end="")

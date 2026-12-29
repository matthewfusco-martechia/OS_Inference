"""Private isolated ordinal-23 bridge. Render is pure. Staging never compiles or executes."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = "Sources/OscillaEngine/"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
HOST = "Research/ProjectSession/"
BUILD = "scripts/project/build.sh"
RECEIPT = "scripts/project/PairedReceipt.py"
BIN = ".build/project/paired/project-probe"
PARENT = "56ae1bc75badede4575ef5487ce38b0550855a115dfc533cd0cc14ab76653334"
PARENT_STAGE = "a700cebc5c84f3c0f0753da645f408aa30e2de266cc071716c4c9542d449038d"
INPUTS = {
    BUILD:"9afce95bfae28f50a5661254064645bdb99d90df530b568f3574409056c7635f",
    CORE+"PromptProjection.cpp":"6ed805f41d51ae6fc69fac40be93b1b3efc3cf365e310f22d2402cbe5087f301",
    KIT+"Oscilla.swift":"2b4ae838c396c11148a3ccd0fad929b8ed07cd40fc7d7ba2199d917d0eb386ce",
    KIT+"ProjectReader.swift":"467c01c1d21e64d20379d68589c22b065f53fb9601737649eacc1890a5f9ac1c",
    KIT+"ProjectPlan.swift":"165aca61ebea18925d2a4f2d4d89b1d8ddce48f81b2dc8e1e2e9f7b7da132cf0",
    KIT+"ProjectStorage.swift":"5cbbaff2256979157d1de14d1c64fe93f4bff8cec9ed03dc179208c05dd2be4d",
    KIT+"PromptReader.swift":"0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
    HOST+"ActiveAudit.swift":"6bf6e36cebbe8fe325fae7386452c1fa80cd444e307bca5b508907791f189830",
    HOST+"CheckpointLease.swift":"eb8532b85ee07550be4da0dcb118185007c40d94b302d9235b5332b3b7fa3ca7",
    HOST+"AppleArchive.swift":"6e2b0d5e9c6779cef7a14a75bbd04bb7efeccc3592bc1688add18d081669fa2c",
}
PROOFS = {
    "project-cycle/evidence/stop-8192/03.json":"d6e43f4f8656d671834fa423e79df91fc748c39c74720a81cb3f076356094555",
    "project-cycle/evidence/stop-8192/04.json":"d98255e1648486c29917f6d2cc9f18c55e60c7a6523421aad2fc00f962d656d1",
    "project-cycle2/evidence/c-smoke-8192-01/data/00.json":"6bccc1973b2a4fca342502b688cfcd3403b84baeaec6cc245c40462b2f637dd2",
    "project-cycle2/evidence/c-smoke-8192-01/data/01.json":"bc49494dd3f357249c35d621fbbbfa84456ff4bf89fe8b3437fc4c59ccaa0720",
    "project-cycle2/evidence/c-smoke-8192-01/data/plan.json":"00413dc0cc4ed7deb2270a333a547b927ade98cdd8589f56d284423ec34aca58",
}
OBJECTS = ("Checkpoint.mm.o","Engine.cpp.o","Host.cpp.o","MetalBackend.mm.o",
           "ProjectBudget.cpp.o","ProjectPrefix.cpp.o","PromptProjection.cpp.o")
TEMPLATES = ("Probe.swift.in","Reader.swift.in","Host.h.in","Host.cpp.in","PairWatch.hpp.in")
DECODE_PIN = "27c256266246631f8fce5d9d9f9e95dd5347c11eea6fea82541efe6fd1cfbca3"
RECEIPT_PIN = "adcf528bec5de06e9896e6a6a740dde7a94fc7b360fbb65a0f7735bb966644c4"
CONTRACT_PIN = "75dba566e7d24e093a38982c1549a661ab1c5ef9ead26abf458c2114da2a4001"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, pin=None):
    need(path.resolve() == path and path.is_file() and path.stat().st_size < 4<<20, "source path")
    raw = path.read_bytes()
    need(not pin or hashlib.sha256(raw).hexdigest() == pin, "unreviewed source "+path.name)
    return raw


def helper(path, pin):
    read(path,pin)
    return runpy.run_path(str(path))


C = helper(HERE/"contract.py", CONTRACT_PIN)
P = helper(HERE.parent/"ProjectPairedDecode/stage.py", DECODE_PIN)
RECEIPT_SRC = HERE.parent/"ProjectRestoreFit/receipt.py"
R = helper(RECEIPT_SRC, RECEIPT_PIN)
commands, mock = C["commands"], C["mock"]
digest, encode = R["digest"], R["encode"]


def once(text, marker, replacement):
    need(text.count(marker)==1,"ambiguous source anchor "+marker[:60])
    return text.replace(marker,replacement)


def anchors(root):
    a,b,c,d,plan = [json.loads(read(root/"docs/prefill"/name,pin)) for name,pin in PROOFS.items()]
    for i,doc in enumerate((a,b,c,d)):
        e, = doc["events"]
        need(e["ids"][:23]==C["IDS"][i%2],"response drift")
    need(plan["checkpoint_sha256"]==C["CHECKPOINT"] and plan["profile_label"]==C["PROFILE"]
         and plan["fixture_hashes"]["manifest.json"]==C["MANIFEST"]
         and [plan["fixture_hashes"][f"8192/agent_{s}.json"] for s in "ab"]==C["PROMPTS"],
         "prompt or model drift")


def native(files):
    def patch(name,before,after):
        files[CORE+name] = once(files[CORE+name].decode(),before,after).encode()
    patch("include/OscillaEngine.h","#ifdef __cplusplus\n}",
          '#if defined(OS_PROJECT_PAIRED_HOST) && OS_PROJECT_PAIRED_HOST == 1\n'+
          read(HERE/"Host.h.in").decode()+'#endif\n#ifdef __cplusplus\n}')
    files[CORE+"Host.cpp"] = read(HERE/"Host.cpp.in")
    files[CORE+"PairWatch.hpp"] = read(HERE/"PairWatch.hpp.in")
    patch("Backend.hpp","#include <mutex>",'#include <mutex>\n#include "PairWatch.hpp"')
    patch("Backend.hpp","    virtual ~PairGuard() = default;","""    virtual ~PairGuard() = default;
    virtual bool separate() const noexcept = 0;
    virtual std::shared_ptr<PairWatch> views() noexcept = 0;
    virtual void willCommit() noexcept = 0;
    virtual void submitted() noexcept = 0;
    virtual void completed() noexcept = 0;""")
    m = P["METAL"]
    patch(m,"    Buffer allocate(size_t bytes) {","""    std::shared_ptr<PairWatch> pairViews;
    PairGuard *serialObserver = nullptr;
    Buffer allocate(size_t bytes) {""")
    patch(m,"        Buffer b = [device newBufferWithBytesNoCopy:data length:bytes","""        if (pairViews) {
            auto token = std::make_shared<PairWatch::Token>(pairViews,data,bytes);
            Buffer watched = [device newBufferWithBytesNoCopy:data length:bytes
                options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                    token->release(p,n);
                }];
            require(watched != nil, "Unobserved paired view");
            return watched;
        }
        Buffer b = [device newBufferWithBytesNoCopy:data length:bytes""")
    patch(m,"            const auto& wa = q0.writer[0];","""            a.pairViews = owner.views();
            b.pairViews = a.pairViews;
            require(bool(a.pairViews), "Missing paired view owner");
            const auto& wa = q0.writer[0];""")
    # Preserve the paired encoder and dispatches. The control invokes the original
    # complete single-lane submission once per writer on precisely the same bindings.
    patch(m,"            Command cb = [queue commandBuffer];\n            require(cb && cb.retainedReferences,",
          """            if (owner.separate()) {
                for (unsigned j=0;j<2;++j) {
                    const unsigned slot = q0.reverse ? 1-j : j;
                    auto *writer = lane[slot];
                    writer->serialObserver = &owner;
                    {
                        std::lock_guard<std::mutex> guard(owner.boundary());
                        require(owner.maySubmit(q0), "Withdrawn serial control");
                        writer->submit(6144 + q0.writer[slot].activePrivate, 0);
                    }
                    writer->wait(0);
                    writer->serialObserver = nullptr;
                }
            } else {
            Command cb = [queue commandBuffer];
            require(cb && cb.retainedReferences,""")
    patch(m,"                [cb commit];","""                owner.willCommit();
                [cb commit];
                owner.submitted();""")
    patch(m,"            a.checkFeedback(wa);","""            owner.completed();
            }
            a.checkFeedback(wa);""")
    patch(m,"        commands[s] = cb;\n        [cb commit];","""        commands[s] = cb;
        if (serialObserver) serialObserver->willCommit();
        [cb commit];
        if (serialObserver) serialObserver->submitted();""")
    patch(m,"            commands[s] = nil;","""            if (serialObserver) {
                require(cb.status == MTLCommandBufferStatusCompleted && !cb.error, "Serial fence failed");
                serialObserver->completed();
            }
            commands[s] = nil;""")
    # Per-slot canaries also distinguish stale unused control words.
    patch(m,"        t[1] = t[2] = r[0] = r[1] = r[2] = UINT32_MAX;",
          "        t[1] = t[2] = r[0] = r[1] = r[2] = UINT32_MAX-w.slot;")
    patch(m,"t[2] == UINT32_MAX && r[1] == UINT32_MAX && r[2] == UINT32_MAX",
          "t[2] == UINT32_MAX-w.slot && r[1] == UINT32_MAX-w.slot && r[2] == UINT32_MAX-w.slot")


def build_files(files):
    helper = read(RECEIPT_SRC,RECEIPT_PIN).decode()
    helper = once(helper,'Path(".build/project/fit")','Path(".build/project/paired")')
    helper = once(helper,helper[helper.index("OBJECTS ="):helper.index("BIN =")],f"OBJECTS = {OBJECTS!r}\n")
    helper = once(helper,'    before = root/BIN/"release-before.json"', '''    for name,pin in stage["files"].items():
        path = root/name
        require(path.resolve()==path and root in path.parents and file_hash(path)==pin, "source drift")
    before = root/BIN/"release-before.json"''')
    files[RECEIPT] = helper.encode()
    script = files[BUILD].decode()
    script = once(script,"umask 077", 'umask 077\n[[ "$#" == 3 && "$2" == paired && "$3" == serial ]] || exit 64')
    script = once(script,"swiftflags=(-swift-version 5)",
                  "swiftflags=(-swift-version 5 -DOS_PROJECT_PAIRED_HOST -Xcc -DOS_PROJECT_PAIRED_HOST=1)")
    script = once(script,"opts=(-fvisibility=hidden)",
                  "opts=(-fvisibility=hidden -DOS_PROJECT_PAIRED_DECODE=1 -DOS_PROJECT_PAIRED_HOST=1)")
    script = once(script,'mkdir -p "$out/headers"', 'mkdir -p "$out/headers"\npython3 -I -B -S scripts/project/PairedReceipt.py "$xcode" before')
    script = once(script,'shasum -a 256', 'python3 -I -B -S scripts/project/PairedReceipt.py "$xcode" after\nshasum -a 256')
    script = once(script,' "$src"/ArchiveIO.cpp','')
    script = once(script,'    -import-objc-header "$src/ArchiveIO.h" \\\n','')
    files[BUILD] = script.encode()


def compose(root=ROOT):
    root = Path(root).resolve(strict=True)
    anchors(root)
    summary = P["review"](root)
    need(summary["generated"]==PARENT and summary["stage"]==PARENT_STAGE, "paired parent identity")
    files = {key:read(root/key,pin) for key,pin in INPUTS.items()}
    files.update({CORE+k:read(root/CORE/k,pin) for k,pin in P["PINS"].items()})
    files.update(P["render"](root))
    native(files)
    # Keep the lease identity only. No archive implementation or key service.
    files[HOST+"AppleArchive.swift"] = files[HOST+"AppleArchive.swift"].split(b"protocol ArchiveKeys")[0]
    reader = files[KIT+"ProjectReader.swift"].decode()
    body = P["chunk"](reader,"        let tail = try ProjectTail(project: mapping,",
                      "        let digest = audit ? try branch.digest(mapping) : nil")
    extension = read(HERE/"Reader.swift.in").decode()
    extension = once(extension,"@PRIVATE_TAIL@",body.rstrip())
    extension = once(extension,"@EXPECTED@",json.dumps(C["IDS"]))
    extension = once(extension,"@PROMPTS@",json.dumps(C["PROMPTS"]))
    files[KIT+"ProjectReader.swift"] = (reader+extension).encode()
    entry = read(HERE/"Probe.swift.in").decode()
    for key in ("PROFILE","CHECKPOINT","MANIFEST","PROMPTS","COMMANDS"):
        value = commands() if key=="COMMANDS" else C[key]
        entry = once(entry,"@"+key+"@",value if isinstance(value,str) else json.dumps(value))
    files[HOST+"Probe.swift"] = entry.encode()
    build_files(files)
    manifest = dict(schema=1,stage=digest(read(HERE/"stage.py")),parent_stage=PARENT_STAGE,
                    parent=PARENT,proofs=PROOFS,source=INPUTS,checkpoint_sha256=C["CHECKPOINT"],
                    profile=C["PROFILE"],fixture=C["MANIFEST"],prompts=C["PROMPTS"],
                    commands=commands(),controls=22,candidate=23,production=False,
                    contract=CONTRACT_PIN,templates={k:digest(read(HERE/k)) for k in TEMPLATES},
                    generated=P["inventory"](files),files={k:digest(v) for k,v in files.items()})
    return files,manifest


def check(root,out):
    files,manifest = compose(root)
    out = Path(out).absolute()
    need(out.resolve()==out and read(out/"stage.json")==encode(manifest),"wrong source manifest")
    for name,raw in files.items():
        need(read(out/name)==raw,"stage changed: "+name)
    for folder in (CORE,KIT,HOST,"scripts/project/"):
        for path in (out/folder).rglob("*"):
            need(not path.is_symlink() and (path.is_dir() or str(path.relative_to(out)) in files),
                 "unexpected staged source")
    return manifest


def stage(root,out):
    files,manifest = compose(root)
    out = Path(out).absolute()
    need(out.resolve()==out and ".build" in out.parent.parts,"new private stage required")
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    for name,raw in {**files,"stage.json":encode(manifest)}.items():
        path = out/name
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with path.open("xb") as dst:
            dst.write(raw)
    return check(root,out)


def validate_build(doc,stage):
    need(set(doc)=={"schema","stage_sha256","binary","objects","release","release_rechecked"} and
         type(doc["schema"]) is int and doc["schema"]==1 and doc["release_rechecked"] is True and
         doc["stage_sha256"]==digest(encode(stage)) and R["valid"](doc["binary"]),"build receipt")
    for k,expected in (("objects",OBJECTS),("release",R["RELEASE"])):
        need(isinstance(doc[k],dict) and set(doc[k])==set(expected) and
             all(R["valid"](x) for x in doc[k].values()), "object receipt")
    return doc


def build_receipt(root,out,xcode):
    stage_doc = check(root,out)
    out = Path(out).absolute()
    raw = read(out/"build-inputs.json")
    doc = validate_build(json.loads(raw),stage_doc)
    binary = out/BIN
    need(encode(doc)==raw and R["release"](xcode)==doc["release"] and
         {p.name for p in binary.parent.glob("*.o")}==set(OBJECTS), "build drift")
    for path,pin in [(binary,doc["binary"])]+[(binary.parent/name,v) for name,v in doc["objects"].items()]:
        need(path.resolve()==path and R["file_hash"](path)==pin,"changed private output")
    return doc


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--xcode", type=Path)
    args = parser.parse_args()
    if args.xcode:
        need(args.out and args.check, "--xcode requires --check --out")
        result = build_receipt(args.root,args.out,args.xcode)
    elif args.check:
        need(args.out, "--check requires --out")
        result = check(args.root,args.out)
    else:
        result = stage(args.root,args.out) if args.out else compose(args.root)[1]
    print(encode(result).decode(),end="")

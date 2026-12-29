"""Compose the original sustained transactions with the original non-packed K32 arithmetic."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
INPUTS={
    "ProjectSustainedLong/stage.py":"510db3995d590180b223a6fac58a3a9ccb0e70258d90911c3ab286493a2c1046",
    "ProjectWarmKeys/stage.py":"017ce119813befd7c6cbe2859c9596279d80f8a2b14b645ea1999851ab19f0bc"}
WARM_STAGE="4f40e8779408ffa2787b10d296ef86727c58dae80c91f18bc9316bb09183be27"
WARM_SOURCE="0514e9686f606ebe41c4a3e3868efa1d782cce1557f2d7074963d4b343be1e5c"
BASE="915f8ddebb9c301f9eba09554828180755e318759b9ac8d08a0120e9c44f55fd"
ARMS=("cancel","idle","loaded")


def pinned(name,expected):
    file=HERE.parent/name
    if file.resolve()!=file or sha256(file.read_bytes()).hexdigest()!=expected:
        raise ValueError("different source "+name)
    return runpy.run_path(str(file))


S,W=(pinned(k,v) for k,v in INPUTS.items())
G,K=W["G"],W["K"]
once,read,check,encode,digest=(W[k] for k in ("once","read","require","encode","digest"))
SRC,ENTRY,READER,CORE=G["HOST"]+"/",G["ENTRY"],G["READER"],K["CORE"]
HOST=SRC+"InteractiveContract.swift"
METAL=K["M"]["BACKEND"]
CONTROL=SRC+"WarmControl.swift"
SAME=(CORE+"Engine.cpp",CORE+"ProjectBudget.cpp",CORE+"ProjectPrefix.cpp",CORE+"Metal/LongContext.hpp",
      CORE+"Metal/ProjectAttention.hpp",SRC+"AdmissionContract.swift",SRC+"StopContract.swift")
CHANGES=set(SAME)|{METAL,CONTROL,READER,HOST,ENTRY}


def overlay(before,stock,narrow):
    check(S["digest"](before)==BASE and S["digest"](narrow)==WARM_SOURCE,"unrecognized input")
    files=dict(before)
    copied={k for k in stock if stock[k]!=narrow[k]}
    check(copied==CHANGES-{HOST},"new warm modification")
    for path in SAME:
        check(stock[path]==before[path],"changed precondition "+path)
        files[path]=narrow[path]
    # The sustained reader adds only release and snapshot methods. Keep that
    # exact suffix, including the one-use receipt and the 166-row private guard.
    check(before[READER].startswith(stock[READER]),"changed live reader")
    suffix=before[READER][len(stock[READER]):]
    check(b"prior.privateRows == 166" in suffix and b"prior.capacity == 512" in suffix,"private layout")
    files[READER]=narrow[READER]+suffix
    check(files[READER]==K["reader"](before[READER].decode()).encode(),"different K32 reader")
    # Never copy the non-veto Metal backend over the late precommit gate.
    for path,a,b in ((METAL,"size(c.kv_heads*2,2),size(32)","size(c.kv_heads*2,3),size(32)"),
                     (CONTROL,"049039a092fcd537f86216f54b6f00ed57cb2a644f33a7dc1b1ae784f85549da",W["CHAT"])):
        check(once(stock[path].decode(),a,b).encode()==narrow[path],"mixed implementation")
        files[path]=once(before[path].decode(),a,b).encode()
    # The natural K32 references are both 28 IDs. Keep every other service
    # guard, inclusive stops, and the original chat cancellation ordinal.
    files[HOST]=once(before[HOST].decode(),"slot == 0 ? 21 : 28","28").encode()
    entry=once(before[ENTRY].decode(),K["ORIGINAL"],K["PROFILE"])
    guard='''        let handoff = ProcessInfo.processInfo.environment
        let request = CommandLine.arguments
        guard request.count == 7, request[2] == "32704", request[3] == "interactive",
              let trial = handoff["OS_PROJECT_SUSTAINED"],
              ["cancel", "idle", "loaded"].contains(trial),
              request[4] == "sustained-32704-" + trial,
              request[5] == (trial == "idle" ? "alone" : "decode"),
              request[6] == (trial == "idle" ? "0" : "8"),
              handoff["OS_PROJECT_LONG_HANDOFF"] == "1", handoff["OS_REQUIRE_POWER"] == "1",
              handoff["OS_PROJECT_COMBINED_ACK"] == "1", handoff["OS_SHARED_PACKED"] == nil,
              handoff["OS_PROJECT_WARM_KEYS"] == nil,
              try WarmMode.selection.get() == .one, try VetoArm.selected.get() == .recheck
        else { throw EngineError("Unregistered sustained K32 request") }'''
    files[ENTRY]=once(entry,"        _ = try WarmMode.selection.get()",guard).encode()
    check({path for path in before if before[path]!=files[path]}==CHANGES,"overlay scope")
    return files


def compose(base,warm,combined):
    before=S["generate"](base)
    narrow,proof=W["compose"](warm,combined)
    check(digest(encode(proof))==WARM_STAGE and proof["execution"]==K["PROFILE"],"changed predecessor")
    files=overlay(before,G["inventory"](warm),narrow)
    evidence=dict(schema=1,base=BASE,warm_stage=WARM_STAGE,warm_source=WARM_SOURCE,
                  source=S["digest"](files),revision=S["T"]["V"]["Veto"].revision,
                  profile=K["PROFILE"],arms=list(ARMS),code=INPUTS,
                  generator=digest(read(HERE/"stage.py")),files=G["hashes"](files))
    return files,evidence


def render(base,warm,combined,out=None,verify=False):
    files,proof=compose(base,warm,combined)
    if out is None:
        check(not verify,"missing target")
        return proof
    out=Path(out).absolute()
    check(out.resolve()==out and ".build" in out.parent.parts,"new private target required")
    if not verify:
        out.mkdir(mode=0o700,parents=True)
        for name,data in {**files,"stage.json":encode(proof)}.items():
            target=out/name
            target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o700 if name==G["BUILD"] else 0o600)
    check(S["T"]["inventory"](out)==files and read(out/"stage.json")==encode(proof),"stage drift")
    return proof


def arguments(parser):
    for arg,folder in (("base","project-before-commit"),("warm","project-warm-interactive"),("combined","project-combined")):
        parser.add_argument("--"+arg,type=Path,default=ROOT.parent/folder)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    os.umask(0o077)
    proof=render(a.base,a.warm,a.combined,a.out,a.check)
    print("source",proof["source"])
    print("stage",digest(encode(proof)))

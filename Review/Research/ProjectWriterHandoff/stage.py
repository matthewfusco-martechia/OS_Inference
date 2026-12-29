"""Print a dry source receipt. Materialization additionally requires full parent replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CUSTODY="597e634cf41241e5f7c40e6328ae42c24103bd67b846e1ac099c48e4a44ef518"
STAGE="1ce215988c6b8dbecf8de61e8d69b541f70ea12395019d71e4d9b43af9624ffb"
PILOT="40cee8618f80f251074d20adef63456e2692fc95c4cbb37a2553248a32b2d6be"
VERIFY="33ea6d67b078a31acaa7bda46ccf5e52f86d826b3f488a3fe060635cb49611f5"
TEMPLATES=("Bridge.cpp.in","Owner.cpp.in","Read.swift.in","Single.mm.in")


def dependency(name,pin):
    path=HERE.parent/name
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unreviewed "+name)
    return runpy.run_path(str(path))


A=dependency("ProjectPairedCustody/stage.py",CUSTODY)
H,C,P,R,BIN,digest,encode,once,need,read,bind=(
    A[k] for k in ("H","C","P","R","BIN","digest","encode","once","need","read","_bind"))
V=dependency("ProjectPairedPilot/verify.py",VERIFY)
BASE=H["CORE"]
OBJECTS=H["OBJECTS"]
release_reference=A["release_reference"]


def commands():
    return [
        ["handoff",f"handoff-8192-{i:02d}","copy" if i<2 else "move",("ab","ba")[i%2],fault]
        for i,fault in enumerate(("normal",)*4+("veto","cancel"))]


def references(root=ROOT):
    refs=[]
    files=list(H["PROOFS"].items())
    for s in (0,1):
        parent=[]
        for path,pin in (files[s],files[s+2]):
            event,=json.loads(read(root/"docs/prefill"/path,pin))["events"]
            parent.append(event["ids"][:24])
        need(parent[0]==parent[1] and parent[0][:23]==C["IDS"][s] and
             parent[0][23]==(24,20)[s],"wrong 24th control")
        refs.append(parent[0])
    return refs


def proof(report,pin,stamp):
    """Validate a complete signed-off replay result. Never substitutes for replay()."""
    need(R["valid"](pin) and R["valid"](stamp) and report["pin"]==pin and report["stamp"]==stamp
         and all(type(report[k]) is int for k in ("attempted","verified","matched_control_ids",
             "matched_replacement_ids","sampled_peak_bytes","max_lifetime_bytes"))
         and report["complete"] is True and report["attempted"]==report["verified"]==10 and
         report["pending"]==report["failures"]==[] and report["matched_control_ids"]==440 and
         report["matched_replacement_ids"]==452 and report["dispatch"] is report["release"] is False
         and report["timing_eligible"] is report["answer_quality_scored"] is False and
         0<report["sampled_peak_bytes"]<12<<30 and 0<report["max_lifetime_bytes"]<12<<30,
         "unqualified parent")
    rows=report["runs"]
    need(len(rows)==10,"incomplete rows")
    old,initial=rows[0]["control"],rows[0]["final"]
    need(len(old)==len(initial)==2 and len(set(old+initial))==4 and
         all(R["valid"](v) for v in old+initial),"wrong parent states")
    for i,(row,cmd) in enumerate(zip(rows,V["commands"](),strict=True)):
        _,name,arm,order,fault=cmd
        status,_,mask,_=V["STATUS"][fault]
        expected=[initial[s] if mask&(1<<s) else old[s] for s in (0,1)]
        need(all(type(row[k]) is int for k in ("index","received_mask","callbacks","command_count")) and
             (row["index"],row["run"],row["arm"],row["order"],row["fault"],row["status"])==
             (i,name,arm,order,fault,status) and row["control"]==old and row["final"]==expected
             and row["received_mask"]==mask and row["callbacks"]==44+mask.bit_count() and
             row["command_count"]==(2 if i<2 else int(fault!="veto")),"wrong parent command")
    return dict(pin=pin,stamp=stamp,complete=True,control=old,intermediate=initial)


def replay_parent(folder,pin,stamp,tokenizer):
    need(folder and pin and stamp and tokenizer,"full sealed parent required")
    pilot=dependency("ProjectPairedPilot/study.py",PILOT)
    need(pilot["HOST"]==CUSTODY and pilot["STAGE"]==STAGE and pilot["VERIFY"]==VERIFY,
         "wrong parent lineage")
    report=pilot["replay"](Path(folder).absolute(),pin,stamp,Path(tokenizer))
    return proof(report,pin,stamp)


def native(files,templates):
    def patch(name,before,after):
        p=BASE+name
        files[p]=once(files[p].decode(),before,after).encode()
    patch("include/OscillaEngine.h","uint32_t osc_pair_close(OscPairedHost *);",
          """bool osc_writer_run(OscPairedHost *);
bool osc_writer_finish(OscPairedHost *, OscHostReceipt *, OscHostReceipt *);
uint32_t osc_pair_close(OscPairedHost *);""")
    patch("PairWatch.hpp","    unsigned offered = 0","    unsigned goal = 720;\n    unsigned offered = 0")
    for prior,new in (("slot >= 720","slot >= book->goal || slot >= 720"),
                      ("offered == 720","offered == goal"),("returned == 720","returned == goal")):
        patch("PairWatch.hpp",prior,new)
    patch("Engine.cpp","owner->consume(q, pairScratch, pairKVFloor)",
          "owner->consume(q, q.serial==2 ? pairScratch/2 : pairScratch, pairKVFloor)")
    patch("ProjectPrefix.cpp","a.emitted == b.emitted,",
          "b.emitted == 22 && ((q.serial==1 && a.emitted==22) || (q.serial==2 && a.emitted==23)),")
    metal=P["METAL"]
    start="            MetalBackend a(LaneTag{}, *this), b(LaneTag{}, *this);"
    patch(metal,start,templates["Single.mm.in"]+start)
    s=files[A["CPP"]].decode()
    s=once(s,"bool funded(const OscProjectPrefix *p)","bool funded(const OscProjectPrefix *p, bool extra=false)")
    s=once(s,"r.in_flight_bytes = 3*bank;","r.in_flight_bytes = (extra?4:3)*bank;")
    s=once(s,"b.required_bytes == 1108869120 &&","b.required_bytes == 1108869120+(extra?bank:0) &&")
    s=once(s,"b.required_bytes == pairKVFloor + 2*bank","b.required_bytes == pairKVFloor + (extra?3:2)*bank")
    old=P["chunk"](s,"    bool accept() noexcept {","    uint32_t close() noexcept {")
    s=once(s,old,"""    bool accept() noexcept {
        std::lock_guard<std::mutex> guard(lock);
        if (!current() || receipt.denied || receipt.accepted || receipt.staged!=3 ||
            pending[0]!=predictions[0] || pending[1]!=predictions[1]) return false;
        const auto t=pending[0];
        pending[0]=UINT32_MAX;
        if (!receive(actor,0,t)) return false;
        receipt.accepted=1;  // B is deliberately pending, not revoked.
        return current();
    }
""")
    s=once(s,"} // namespace",templates["Owner.cpp.in"]+"} // namespace")
    s=once(s,"struct OscPairedHost {","""struct OscPairedHost {
    std::shared_ptr<Next> next;
    bool copy=false, burned=false;
    unsigned reads=0, fault=0;""")
    s=once(s,"bool serial, bool reverse, uint32_t fault","bool duplicate, bool reverse, uint32_t fault")
    s=once(s,"(serial && fault) || fault>3 || !funded(p)","(duplicate && fault) || fault>2 || !funded(p,duplicate)")
    s=once(s,"c.model=model; c.serial=serial; c.fault=fault;","""c.model=model; c.serial=false; c.fault=0;
        holder->copy=duplicate;
        holder->fault=fault;""")
    marker="OscProjectView osc_pair_plane("
    need(s.count(marker)==1,"bridge boundary")
    files[A["CPP"]]=(s.split(marker)[0]+templates["Bridge.cpp.in"]).encode()


def swift(files,templates,refs,parent):
    path=H["HOST"]+"Probe.swift"
    entry=files[path].decode()
    entry=once(entry,json.dumps(C["commands"]()),json.dumps(commands()))
    entry=once(entry,'"OS_PAIRED_HOST",','"OS_WRITER_HANDOFF","OS_PAIRED_HOST",')
    files[path]=entry.encode()
    s=files[A["READER"]].decode()
    s=once(s,"Pre-debit all four additional tails before preparing either.",
           "Pre-debit both preparations and all anonymous writers before allocating.")
    s=once(s,json.dumps(C["IDS"]),json.dumps([refs[0],refs[1][:23]]))
    s=once(s,"events[slot].count < 23,","events[slot].count < expected[slot].count,")
    s=once(s,"final == (events[slot].count == 22)","final == (events[slot].count >= 22)")
    s=once(s,"_ p: ProjectMapping) throws -> String {","_ p: ProjectMapping, rows: Int = 2070) throws -> String {")
    s=once(s,"count: 2070 * stride","count: rows * stride")
    s=once(s,"        for k in 0..<4 {",'        for k in 0..<(arm == "copy" ? 5 : 4) {')
    s=once(s,'arm == "serial", order == "ba"', 'arm == "copy", order == "ba"')
    s=once(s,"        let bank = UInt64(2560*tokenBytes)",
           "        try phCheck(hashes == "+json.dumps(parent["control"])+")\n        let bank = UInt64(2560*tokenBytes)")
    key="        try phCheck(osc_pair_run(h,&r) && actor.valid())"
    need(s.count(key)==1,"reader boundary")
    body=once(templates["Read.swift.in"],"@PROMPTS@",json.dumps(C["PROMPTS"]))
    body=once(body,"        let pendingAt = phNow()",
              "        try phCheck(intermediate == "+json.dumps(parent["intermediate"])+")\n        let pendingAt = phNow()")
    files[A["READER"]]=(s.split(key)[0]+body).encode()


def compose(root=ROOT,parent=None):
    root=Path(root).resolve(strict=True)
    files,meta=A["compose"](root)
    need(digest(encode(meta))==STAGE,"wrong custody inventory")
    templates={n:read(HERE/n) for n in TEMPLATES}
    text={n:value.decode() for n,value in templates.items()}
    native(files,text)
    swift(files,text,references(root),parent or dict(control=["",""],intermediate=["",""]))
    guard=files[A["RECEIPT"]].decode()
    guard=once(guard,'    if when=="before":','''    require(stage.get("sealed_parent") and stage["sealed_parent"]["complete"] is True,
            "sealed parent required")
    if when=="before":''')
    files[A["RECEIPT"]]=guard.encode()
    stage=dict(meta,stage=digest(read(HERE/"stage.py")),custody=STAGE,custody_source=CUSTODY,
               parent_runner=PILOT,parent_verify=VERIFY,sealed_parent=parent,commands=commands(),
               continuation=24,overlay={k:digest(v) for k,v in templates.items()},
               files={name:digest(v) for name,v in files.items()},generated=P["inventory"](files))
    return files,stage


def validate_build(doc,meta,parent,root=ROOT):
    """Use only a trusted replay_parent result. Require full source regeneration."""
    need(type(parent) is dict and parent.get("complete") is True and
         encode(meta)==encode(compose(root,parent)[1]),"wrong handoff stage")
    H["validate_build"](doc,meta)
    need(digest(encode(doc["release"]))==A["RELEASE"],"unreviewed Release objects")
    return doc


def registered(root,out,folder,pin,stamp,tokenizer,*,check=False,xcode=None):
    need(out is not None and (check or not xcode),"output or check required")
    parent=replay_parent(folder,pin,stamp,tokenizer)
    def render(source):
        return compose(source,parent)
    inspect=bind(H["check"],compose=render)
    if xcode:
        def validate(doc,meta):
            return validate_build(doc,meta,parent,root)
        return bind(H["build_receipt"],check=inspect,validate_build=validate)(root,out,xcode)
    if check:
        return inspect(root,out)
    return bind(H["stage"],compose=render,check=inspect)(root,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--xcode",type=Path)
    p.add_argument("--paired",type=Path)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--pin")
    p.add_argument("--stamp")
    a=p.parse_args()
    if a.out:
        doc=registered(a.root,a.out,a.paired,a.pin,a.stamp,a.tokenizer,check=a.check,xcode=a.xcode)
    else:
        need(not a.check and not a.xcode,"missing --out")
        parent=replay_parent(a.paired,a.pin,a.stamp,a.tokenizer) if any(
            (a.paired,a.pin,a.stamp,a.tokenizer)) else None
        doc=compose(a.root,parent)[1]
    print(encode(doc).decode(),end="")

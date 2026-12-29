"""Six supervised WriterHandoff attempts. Offline replay never opens a model or device."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import os
from pathlib import Path
import runpy
import signal
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STAGER="8704024663bc94ce3daf31d1b12b8507d53eaba079444c65e9a923ced8883e44"
VERIFY="677a8dccedb7a5878f8b3b476058867bd1ca9da3c0ffd5ffd5eef70f43f7a3a5"
DRY="0d4b0e882969f72a6b8a97bdd010b850f22caf998519d0be865d983fcb11b47a"
PANEL="a66ca9984738407f1572146f914b7107c9d390d514702cf3aa6a4fbd10223cc3"


def known(path,pin):
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("source identity")
    return path


HAND=HERE.parent/"ProjectWriterHandoff"
known(HAND/"stage.py",STAGER)
M=runpy.run_path(str(known(HAND/"verify.py",VERIFY)))
S,V=M["S"],M["V"]
paired=runpy.run_path(str(known(HERE.parent/"ProjectPairedPilot/panel.py",PANEL)))
pilot,reg=paired["M"],paired["reg"]
pilot["P"]["sources"](ROOT,pilot["P"]["DEPS"],pilot["P"]["LIB"])
check,same,read,encode,digest,persist,bind=(pilot[k] for k in
    ("check","same","read","encode","digest","persist","bind"))
CMD=M["commands"]()
READER=S["A"]["READER"]
check(CMD==S["commands"]() and len(CMD)==6 and paired["STUDY"]==S["PILOT"] and
      pilot["VERIFY"]==S["VERIFY"] and pilot["STAGE"]==S["STAGE"],"upstream identity")
FLAGS=dict(dispatch=False,release=False,timing_eligible=False,answer_quality_scored=False)
REASONS=pilot["REASONS"]|{"watermark","wrong count","command, custody or lifetime","branch schema",
    "visible callback or count","prior state or stalled bytes changed","B changed or denied extra row credited",
    "copy parity","callback count","launch","writer preflight","parent proof","missing or changed build"}
PHASES=("preflight","launch","capture","attestation","state")


def stamp(v):
    return bool(V["stamp"](v))


def portable_stage(parent,reader,stage_pin):
    """Only ProjectReader.swift changes with the parent. Require an outside pin for that render."""
    d=reg["parse"](read(HERE,"stage-dry.json",DRY))
    check(d["sealed_parent"] is None and d["stage"]==STAGER and len(d["files"])==25 and
          parent["complete"] is True and stamp(parent["pin"]) and stamp(parent["stamp"]) and
          len(parent["control"])==len(parent["intermediate"])==2 and
          len(set(parent["control"]+parent["intermediate"]))==4 and
          all(map(stamp,parent["control"]+parent["intermediate"])) and
          stamp(reader) and reader!=d["files"][READER] and stamp(stage_pin) and stage_pin!=DRY,
          "parent proof")
    for name in S["TEMPLATES"]:
        read(HAND,name,d["overlay"][name])
    d["sealed_parent"]=parent
    d["files"][READER]=reader
    d["generated"]=digest("".join(f"{k} {h}\n" for k,h in sorted(d["files"].items())).encode())
    check(digest(encode(d))==stage_pin,"untrusted generated stage")
    return d


def observation(plan,pin,i,x,first,prior,seen):
    # Reuse the original process, normalized clock, held final sample and duplicate gates.
    # Only the native event verifier and the six expected command vectors change.
    def review(i,event,first):
        return M["review"](i,event,plan["parent"],first)
    validator=bind(pilot["observation"],V=dict(V,review=review),CMD=CMD)
    row=validator(reg["classic"],plan,pin,i,x,first,prior,seen)
    e=x["events"][0]
    return dict(row,submitted=e["counts"]["submitted"],drained=e["counts"]["drained"],
                a_delivered=e["branches"][0]["ids"][22:],b_delivered=e["branches"][1]["ids"][22:],
                pending_samples=sum(e["pending_ns"]<=s["seconds"]*1e9<=e["audited_ns"]
                                    for s in x["trace"]["samples"]))


def failure(record,marker):
    reason,phase,exit_code=(record[k] for k in ("reason","phase","child_exit"))
    check(phase in PHASES and reason in REASONS,"failure class")
    spawned=phase in ("capture","attestation","state")
    check(exit_code is None or (spawned and type(exit_code) is int and -127<=exit_code<=255),
          "unexpected exit")
    check(phase not in ("attestation","state") or exit_code==0,"missing successful exit")
    check((reason=="native drain quarantined")== (exit_code==78),"quarantine status")
    same(record,dict(marker,reason=reason,phase=phase,child_exit=exit_code),"unbound failure")
    return dict(index=marker["index"],reason=reason,phase=phase,child_exit=exit_code)


class Trial:
    """Read-only reconstruction. The supervisor performs separate live checks before execution."""
    seal=pilot["Trial"].seal

    def __init__(self,parent,stage_pin,full=False):
        check(stamp(stage_pin) and stage_pin!=DRY,"dry or absent stage")
        self.parent,self.stage_pin,self.full=parent,stage_pin,full

    def plan(self,build,reader):
        stage=portable_stage(self.parent,reader,self.stage_pin)
        if self.full:
            S["validate_build"](build,stage,self.parent,ROOT)
        S["H"]["validate_build"](build,stage)
        same(build["release"],S["release_reference"](),"wrong Release objects")
        check(len(build["objects"])==7 and len(build["release"])==20,"missing or changed build")
        auth=reg["registration"](build["binary"])
        check((auth["checkpoint_sha256"],auth["execution"],auth["manifest_sha256"])==
              (V["MODEL"],V["PROFILE"],V["MANIFEST"]),"unrecognized lease")
        refs=S["references"]()
        return dict(schema=1,profile="handoff-8192-g64-22-23-24",n=8192,commands=CMD,device=reg["classic"]["HOST"],
                    parent=self.parent,parent_panel=PANEL,lease=auth,binary_sha256=build["binary"],build=build,
                    registration=paired["REG"],dependencies=pilot["P"]["LIB"],capture=pilot["P"]["HOST"],
                    stage=stage,stage_sha256=self.stage_pin,dry_sha256=DRY,stage_source=STAGER,
                    verifier=VERIFY,runner=digest(read(HERE,"study.py")),registry=V["REGISTRY"],combined=V["COMBINED"],
                    targets=[dict(slot=s,case=k,prompt_sha256=h,ids=refs[s][:24-s])
                             for s,(k,h,_) in enumerate(V["anchors"]())],
                    held_reader_ack=True,per_process_seconds=640,max_gap_s=1.5,exclusive_bytes=V["PROCESS_LIMIT"],
                    maximum_kv_bytes=V["KV_LIMIT"],budget={a:M["budget"](a) for a in ("copy","move")},
                    publication=False,**FLAGS)

    def inspect(self,root,pin):
        check(root.resolve(strict=True)==root and root.is_dir() and stamp(pin),"unsafe root")
        files={}
        def take(name):
            raw=read(root,name)
            v=reg["parse"](raw)
            check(raw==encode(v),"noncanonical receipt")
            files[name]=digest(raw)
            return v
        plan=take("plan.json")
        check(files["plan.json"]==pin,"plan pin")
        same(plan,self.plan(plan["build"],plan["stage"]["files"][READER]),"plan identity")
        names={p.name for p in root.iterdir()}
        chain,prior,seen=pin,0,set()
        rows,failures=[],[]
        for i,cmd in enumerate(CMD):
            start=f"{i:02}.started"
            if start not in names:
                break
            marker=dict(index=i,pin=pin,previous=chain,command=cmd)
            same(take(start),marker,"attempt order")
            name=f"{i:02}.json"
            if name not in names:
                failed=f"{i:02}.failure.json"
                failures.append(failure(take(failed),marker) if failed in names else
                                dict(index=i,reason="interrupted",phase="unknown",child_exit=None))
                break
            row=observation(plan,pin,i,take(name),rows[0] if rows else None,prior,seen)
            rows.append(row)
            prior,chain=row["finish_ns"],files[name]
        check(set(files)==names,"extra or missing evidence")
        n=len(rows)
        attempted=n+len(failures)
        controls=sum(v["controls"] for v in rows)
        callbacks=sum(v["callbacks"] for v in rows)
        submitted=sum(v["submitted"] for v in rows)
        drained=sum(v["drained"] for v in rows)
        check(submitted==drained and (n<6 or (controls,callbacks,drained)==(264,280,11)),"coverage")
        report=dict(pin=pin,stamp=digest(encode(files)),parent=self.parent,stage_sha256=self.stage_pin,
                    complete=n==6,verified=n,attempted=attempted,pending=list(range(attempted,6)),
                    failures=failures,matched_control_ids=controls,matched_replacement_ids=callbacks,
                    delivered_extensions=callbacks-controls,submitted=submitted,drained=drained,
                    sampled_peak_bytes=max((r["process"]["sampled_peak_bytes"] for r in rows),default=None),
                    max_lifetime_bytes=max((max(r[k] for k in V["PEAKS"][1:]) for r in rows),default=None),
                    pending_sampled_steps=sum(r["pending_samples"]>0 for r in rows),runs=rows,
                    published=False,**FLAGS)
        return plan,files,chain,report


def closed(trial,folder,pin,evidence):
    report=trial.inspect(Path(folder).absolute(),pin)[-1]
    check(stamp(evidence) and report["stamp"]==evidence and (report["complete"] or report["failures"]),
          "incomplete evidence")
    return report


def portable(paired_folder,parent_pin,parent_stamp,stage_pin):
    previous=paired["close"](Path(paired_folder),parent_pin,parent_stamp,False)
    return Trial(S["proof"](previous,parent_pin,parent_stamp),stage_pin)


def close(folder,pin,stamp,paired,parent_pin,parent_stamp,stage_pin,stopped):
    """Portable raw replay with external pins. No tokenizer, checkpoint or native source checkout."""
    result=closed(portable(paired,parent_pin,parent_stamp,stage_pin),folder,pin,stamp)
    check(type(stopped) is bool and result["complete"] is (not stopped),"wrong disposition")
    return result


def replay(folder,pin,stamp,tokenizer,paired,parent_pin,parent_stamp,stage_pin,*,full_source=False):
    """Also reconstruct the original authorized fixtures. Source regeneration is optional offline."""
    proof=S["replay_parent"](paired,parent_pin,parent_stamp,tokenizer)
    return closed(Trial(proof,stage_pin,full_source),folder,pin,stamp)


def attest(a):
    """Full supervised checks. This path never substitutes a portable or synthetic replay."""
    pilot["isolated"](a)
    check(not os.environ.get("OS_PROBE_TIMING_ONLY") and
          a.model.resolve(strict=True)==a.tokenizer.resolve(strict=True).parent and
          a.binary.resolve(strict=True)==a.binary==a.slot/S["BIN"],"writer preflight")
    pilot["P"]["sources"](ROOT,pilot["P"]["LIVE"],pilot["P"]["HOST"])
    ctx=pilot["S"]["context"](ROOT,a.tokenizer)
    pilot["Trial"](ctx)  # Original ACL, common public prefix, both private suffixes, manifest.
    build=S["registered"](ROOT,a.slot,a.paired,a.parent_pin,a.parent_stamp,a.tokenizer,
                           check=True,xcode=a.xcode)
    stage=reg["parse"](read(a.slot,"stage.json",a.stage))
    check(build["stage_sha256"]==a.stage and build["binary"]==pilot["P"]["inspect"](ctx,a),
          "changed input")
    return ctx,build,stage


def checked(a,plan):
    ctx,build,stage=attest(a)
    same([build,stage],[plan["build"],plan["stage"]],"changed input")
    return ctx


def step(a,trial):
    p,_,prev,before=trial.inspect(a.root,a.pin)
    i=a.index
    check(type(i) is int and i in range(6) and i==before["verified"] and not before["failures"],
          "spent or out of order")
    marker=dict(index=i,pin=a.pin,previous=prev,command=CMD[i])
    persist(a.root/f"{i:02}.started",encode(marker))
    phase="preflight"
    child=None

    def launch(cmd,**kwargs):
        nonlocal phase,child
        check(phase=="preflight" and child is None and
              cmd==[a.binary,a.fixtures.resolve(),"8192",*CMD[i]],"unrecognized output")
        phase="launch"
        kwargs["env"].update(OS_WRITER_HANDOFF="1")
        child=pilot["launch"](cmd,**kwargs)
        phase="capture"
        return child

    try:
        ctx=checked(a,p)
        with TemporaryDirectory(prefix="writer-step-") as temp:
            out=Namespace(**dict(vars(a),root=Path(temp)))
            row=bind(pilot["capture"],launch=launch)(ctx,out,p)
            check(child is not None and child.returncode==0,"unexpected exit")
            check((out.root/f"{i:02}.stderr").stat().st_size==0,"unexpected stderr")
        phase="attestation"
        checked(a,p)
        phase="state"
        # No unvalidated event or private output enters the export.
        with TemporaryDirectory(dir=a.root.parent) as temp:
            test=Path(temp)
            for path in a.root.iterdir():
                persist(test/path.name,read(a.root,path.name))
            persist(test/f"{i:02}.json",encode(row))
            check(trial.inspect(test,a.pin)[-1]["verified"]==i+1,"stale result")
    except BaseException as exc:
        # Handle only small, registered reasons. Never publish tool output or exception text.
        code=child.returncode if child is not None else None
        reason=str(exc) if str(exc) in REASONS else phase
        if isinstance(exc,(KeyboardInterrupt,SystemExit)):
            reason="interrupted"
        if code==78:
            reason="native drain quarantined"
        record=dict(marker,phase=phase,reason=reason,child_exit=code)
        failure(record,marker)
        persist(a.root/f"{i:02}.failure.json",encode(record))
    else:
        persist(a.root/f"{i:02}.json",encode(row))
    return trial.inspect(a.root,a.pin)[-1]


def disjoint(output,*sources):
    dest=output.resolve()
    check(dest==output,"unsafe output")
    for path in sources:
        src=path.resolve()
        check(not (src.is_relative_to(dest) or dest.is_relative_to(src)),"overlapping paths")


def main():
    ap=ArgumentParser(description=__doc__,allow_abbrev=False)
    subs=ap.add_subparsers(dest="action",required=True)
    for name in ("init","run","inspect","seal","replay"):
        p=subs.add_parser(name,allow_abbrev=False)
        p.add_argument("root",type=Path)
        p.add_argument("--paired",type=Path,required=True)
        p.add_argument("--tokenizer",type=Path,required=True)
        for k in ("parent-pin","parent-stamp","stage"):
            p.add_argument("--"+k,required=True)
        if name in ("init","run"):
            for k in ("slot","xcode","fixtures","model"):
                p.add_argument("--"+k,required=True,type=Path)
        else:
            p.add_argument("--full-source",action="store_true")
        if name!="init":
            p.add_argument("--pin",required=True)
        if name=="run":
            p.add_argument("--index",required=True,type=int,choices=range(6))
        if name=="seal":
            p.add_argument("--out",type=Path,required=True)
        if name=="replay":
            p.add_argument("--stamp",required=True)
    a=ap.parse_args()
    os.umask(0o077)
    a.root,a.paired=a.root.absolute(),a.paired.absolute()
    disjoint(a.root,a.paired,a.tokenizer)
    if a.action in ("init","run"):
        a.slot=a.slot.absolute()
        a.binary=a.slot/S["BIN"]
        disjoint(a.root,a.slot,a.fixtures,a.model,a.xcode)
        t=portable(a.paired,a.parent_pin,a.parent_stamp,a.stage)
        if a.action=="init":
            _,build,stage=attest(a)
            plan=t.plan(build,stage["files"][READER])
            same(stage,plan["stage"],"generated stage differs")
            raw=encode(plan)
            a.root.mkdir(mode=0o700,parents=True)
            persist(a.root/"plan.json",raw)
            print(digest(raw))
            return
        for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,pilot["stop"])
        result=step(a,t)
    else:
        parent=S["replay_parent"](a.paired,a.parent_pin,a.parent_stamp,a.tokenizer)
        t=Trial(parent,a.stage,a.full_source)
        if a.action=="inspect":
            result=t.inspect(a.root,a.pin)[-1]
        elif a.action=="seal":
            a.out=a.out.absolute()
            disjoint(a.out,a.paired,a.root,a.tokenizer)
            result=t.seal(a)
        else:
            result=closed(t,a.root,a.pin,a.stamp)
    print(encode(result).decode(),end="")
    if result["failures"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()

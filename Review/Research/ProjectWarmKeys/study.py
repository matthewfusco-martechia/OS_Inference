"""Replay and collect a cancellation preflight, then the original 32K warm screen on K32/V64."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy
import shutil


HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectWarmKeys/stage.py":"017ce119813befd7c6cbe2859c9596279d80f8a2b14b645ea1999851ab19f0bc",
    "ProjectSharedReceiverCheck/study.py":"742417d2fd427defd417b4ac82481767c925abe52a753b95a22b57745e435330",
    "ProjectWarmEligibility/check.py":"b7ff08a137db4e266843b83c931833df7fdd66f4ffe9d9f3a9cf338a07617a64",
    "ProjectVisibleCallback/review.py":"463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901",
}
STAGE = "4f40e8779408ffa2787b10d296ef86727c58dae80c91f18bc9316bb09183be27"
SOURCE = "0514e9686f606ebe41c4a3e3868efa1d782cce1557f2d7074963d4b343be1e5c"
G64_STAMP = "681290a37af501cf0627142fbaf3c021f048c5af0ad0b0c1cf992efbed27a3d9"
PARENT_CANCEL = "3d43afec6e8964ee73888084954d26b197ea2dbc870a2389e2bb4c928db0ffba"


def dependency(name):
    path = HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=PINS[name]:
        raise ValueError("changed warm-key dependency")
    return runpy.run_path(str(path))


G, R, E, V = map(dependency,PINS)
L,Warm = E["L"], E["Warm"]
K = R["K"]
S,P,bind,read,digest,encode,check = (K[k] for k in ("S","P","bind","read","digest","encode","check"))
ROW,N,LIMIT = K["ROW"],K["N"],12<<30
SLOTS = V["SLOTS"]
G64 = G["WARM"]
check(ROW==48640 and K["PROFILE"]==G["PROFILE"] and R["COMMANDS"][3]==G["CANCEL"]
      and Warm.schedule(N,"screen")== (G64["commands"],G64["arms"]), "incompatible parents")


def link(pin,stamp,binary,stage,rows):
    return dict(pin=pin,stamp=stamp,binary=binary,stage=stage,ended_ns=rows[-1]["ended_ns"])


def references(ctx, receiver_plan, rows, report, pin, stamp):
    """Only after the receiver collector has reconstructed the exact two registrations."""
    p = receiver_plan
    check(K["H"]["receipt"](pin) and K["H"]["receipt"](stamp) and
          report["pin"]==pin==digest(encode(p)) and report["stamp"]==stamp and
          report["complete"] is report["controls_verified"] is report["contract_verified"] is
          report["receiver_a_verified"] is True and not report["failures"] and
          report["verified"]==len(rows)==5 and report["predictions"]==189 and
          report["matched_active_caches"]==6 and report["cancelled_prefix_ids"]==8 and
          report["stage_sha256"]==p["stage"]==R["STAGE"], "missing verified reverse receipt")
    origin=p["parent"]
    check((origin["pin"],origin["stamp"],origin["stage"])==
          (G["SHARED_PLAN"],G["SHARED_STAMP"],G["PARENT"]) and
          p["n"]==N and p["profile_label"]==K["PROFILE"] and
          p["device"]==G64["host"] and p["checkpoint_sha256"]==G64["checkpoint"] and
          p["inputs_sha256"]==G64["inputs"] and p["commands"]==R["COMMANDS"] and
          (p["key_group"],p["value_group"],p["kv_bits"],p["row_bytes"],p["pitch_rows"],
           p["prefix_rows"],p["limit"],p["reserve"])==(32,64,4,ROW,512,30660,2560<<20,2560*ROW),
          "wrong compute or physical profile")
    refs=[origin["controls"][name] for name in S["NAMES"]]
    check(digest(encode(refs)[:-1])==G["CONTROL"] and refs[2]["cache_sha256"]==G["CHAT"] and
          all(a["prompt_sha256"]==b["prompt_sha256"] for a,b in zip(refs,G64["controls"],strict=True)),
          "changed synthetic input or response")
    scores={}
    for i,name in enumerate(S["NAMES"]):
        case=S["cases"](ctx,N)[name]
        score=S["answer"](ctx,case,refs[i]["ids"],False)
        check(score["exact"] and score["visible"] and score["stopped"] and
              all(score["correct"].values()) and not score["foreign_anywhere"],"K32 quality hold")
        scores[name]=score
    return refs,scores


def seen(rows,old=()):
    found=set(old)
    for row in rows:
        streams=[row["trace"]["samples"]]
        # The same cancellation witness is deliberately repeated on every
        # final task. Count its clocks once, independently of the retry.
        transaction=row["events"][0].get("contract")
        if transaction:
            streams.append(transaction["token_times_ns"])
        for event in row["events"]:
            if "chat" in event:
                streams.extend(event[k][field] for k in SLOTS if event[k] is not None
                               for field in ("token_times_ns","callback_times_ns"))
            else:
                streams.append(event["token_times_ns"])
        for stream in streams:
            h=digest(encode(stream))
            check(h not in found,"duplicated sample or delivery stream")
            found.add(h)
    return found


def history(ctx,parent,receiver):
    check(tuple(parent[1:])==(G["SHARED_PLAN"],G["SHARED_STAMP"]), "wrong registered K32 parent")
    directory,pin,stamp=receiver
    study=R["Study"](ctx,parent)  # fully replays the original 14 including its cancellation
    p,rows,_,_,report=study.collect(Path(directory),pin,ctx)
    refs,scores=references(ctx,p,rows,report,pin,stamp)
    prior=study.link
    # The archived G64 screen fixes the original workload and depth schedule.
    route=L["Study"](ctx,Warm)
    folder=G["BANK"]/"w-screen-32704-01/data"
    old,gate=E["_replay"](route,folder,G["G64"],G64_STAMP)
    check(old==G64 and gate["eligible"] and gate["ordinary_delivered"],"unverified warm baseline")
    g64_rows=[E["_record"](route,folder,G64_STAMP,f"{i:02}.json") for i in range(16)]
    cancelled=ctx[0]["parse"](read(Path(parent[0]),"08.json",PARENT_CANCEL))
    prefix=cancelled["events"][0]["contract"]["token_times_ns"]
    previous=prior["samples"]+prior["callbacks"]+[digest(encode(prefix))]
    prior_hashes=seen(g64_rows,seen(rows,previous))
    return dict(parent={k:prior[k] for k in ("pin","stamp","binary","stage","ended_ns")},
                receiver=link(pin,stamp,p["binary_sha256"],p["stage"],rows),
                g64=dict(pin=G["G64"],stamp=G64_STAMP,binary=old["binary"],ended_ns=g64_rows[-1]["ended_ns"]),
                controls=refs,scores=scores,control=None), prior_hashes


# Keep the stock response, authorization, clock and decoder checks. Rebind
# only the row-dependent expected ledger and the preload's expected bytes.
W=runpy.run_path(str(L["LIVE"]/"check_warm.py"))
I=dict(W["I"])
I["ledger"]=bind(I["ledger"],ROW=ROW)
I["check_job"]=bind(I["check_job"],ledger=I["ledger"])
I["verify"]=bind(I["verify"],check_job=I["check_job"])


def expected(actual,expected,reason):
    if reason=="preload parity or reset failed":
        check(expected["allocated_bytes"]==512*46080,"changed baseline preload")
        expected=dict(expected,allocated_bytes=512*ROW)
    W["exact"](actual,expected,reason)


verify_marker=bind(W["verify"],I=I,exact=expected,single_resume=bind(W["single_resume"],I=I))
warm_event=bind(Warm.verify,checker=lambda:verify_marker)


class Screen:
    marker=Warm.marker

    @staticmethod
    def options(arm):
        return dict(Warm.options(arm),OS_REQUIRE_POWER="1",OS_PROJECT_WARM_KEYS="1")

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        result=warm_event(ctx,p,event,marker,command,arm,ack)
        requirements=[]
        for i,key in enumerate(SLOTS):
            if event[key] is None:
                continue
            job=event[key]
            V["first_digit"](job,i,p["controls"][i],False)
            requirements.append(job["admission"]["required"])
        V["chat_clocks"](event["chat"],event,result,False)
        check(result["exact"]==result["jobs"] and
              max(marker[tag][k] for tag in ("before","after")
                  for k in ("peak_mlx_bytes","peak_footprint_bytes","peak_resident_bytes"))<LIMIT,
              "held quality or watermark")
        return dict(result,peak_required_kv_bytes=max(requirements))

    @staticmethod
    def outcome(rows,p):
        check(all(r["sampled_below_12_gib"] and not r["missed_polls"] and not r["swapouts"] and
                  0<r["sampled_peak_bytes"]<LIMIT for r in rows),"sample, swap or poll hold")
        s=Warm.outcome(rows,p)
        check(s["eligible"] and not s["paired_p95_established"],"unqualified observations")
        ok=False
        if s["complete"]:
            check(s["loaded"]==12 and s["standalone"]==4 and s["all_correct"]==s["matched_active_states"]==40
                  and s["delivered_ids"]==784 and s["warmup_ids"]==112 and not s["warmup_reused"],
                  "incomplete quality or preload")
            ok=s["ordinary_delivered"]
        return dict(s,screen_pass=ok,timing_descriptive_only=True,release_qualified=False,
                    peak_required_kv_bytes=max(r["peak_required_kv_bytes"] for r in rows))


class Contract:
    marker=None

    @staticmethod
    def options(arm):
        check(arm=="contract","unexpected preflight arm")
        return dict(OS_REQUIRE_POWER="1",OS_PROJECT_WARM_KEYS="1")


def contract_report(ctx,p,pin,item):
    check(set(item)==L["BRANCH_FIELDS"] and item["arm"]=="contract" and item["marker"] is None,
          "control inventory")
    data=S["cases"](ctx,N)
    controls=dict(zip(S["NAMES"],p["controls"],strict=True))
    refs={k:(v["ids"],v["cache_sha256"],v["active_tokens"]) for k,v in controls.items()}

    def service(ctx,plan,cmd,*args):
        # The forward receiver contract is command 3 of its original five-command
        # allowlist. Its isolated registration and raw index both remain zero.
        oracle=dict(commands=R["COMMANDS"],parent=dict(controls=controls))
        return R["service"](ctx,oracle,cmd,*args)

    validate=bind(K["process"],service=service)
    original={k:v for k,v in item.items() if k not in ("arm","marker")}
    row=validate(ctx,dict(binary_sha256=p["binary"],commands=p["commands"]),pin,0,original,
                 p["receiver"]["ended_ns"],set(),refs,{},data)
    t=item["events"][2]
    L["R"]["check_held"](item["trace"],row["terminal_ns"],item["ack_ns"])
    row.update(L["R"]["coverage"](item["trace"],dict(clock_ns=item["events"][0]["clock_ns"],
               end_ns=row["terminal_ns"],mode="contract"),item["ack_ns"]))
    check(row["contract"] and row["all_visible"] and row["count"]==row["exact"]==3 and
          row["completed_ids"]==63 and row["cancelled_prefix_ids"]==4 and
          row["required"]==1805<<20 and row["retained"]==1768161280 and
          row["sampled_below_12_gib"] and max(row["sampled_peak_bytes"],row["peak_mlx_bytes"])<LIMIT
          and not row["missed_polls"] and not row["swapouts"],"untimed preflight hold")
    row.update(arm="contract",route="combined",native_resumed=False,command=G["CANCEL"],
               intended_ns=t["visible_ns"]-t["arrival_ns"],queue_ns=t["start_ns"]-t["arrival_ns"])
    summary=dict(complete=True,contract_verified=True,receiver="agent_b",cancelled_prefix_ids=4,
                 matched_active_states=3,delivered_ids=63,revoked_calls=3,removals=1,
                 timing_eligible=False,release_qualified=False,paired_p95_established=False)
    return dict(pin=pin,summary=summary,scores=p["scores"],runs=[row])


class Study(L["Study"]):
    def __init__(self,ctx,links,prior):
        self.contract=links["control"] is None
        super().__init__(ctx,Contract if self.contract else Screen)
        self.links,self.prior=links,prior

    def plan(self,binary,n,profile):
        check(n==N and profile==("contract" if self.contract else "screen") and
              K["H"]["receipt"](binary) and
              len({binary}|{self.links[k]["binary"] for k in ("parent","receiver","g64")})==4,
              "new K32 binary and correct phase required")
        if not self.contract:
            check(self.links["control"]["binary"]==binary and
                  self.links["control"]["stage"]==STAGE,"preflight binary or stage changed")
        commands,arms=([G["CANCEL"]],["contract"]) if self.contract else Warm.schedule(n,"screen")
        return dict(G64,**self.links,study="warm-keys",profile=profile,commands=commands,arms=arms,
                    binary=binary,stage=STAGE,sources=SOURCE,profile_label=K["PROFILE"],key_group=32,
                    value_group=64,row_bytes=ROW,reserve=K["RESERVE"],prefix_rows=30660,pitch_rows=512,
                    kv_bits=4,helpers=PINS,adapter=digest(read(HERE,"study.py")),
                    purpose="Dedicated K32/V64 untimed contract then descriptive 32K warm screen only.")

    def attest(self,args):
        check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary,
              "absolute dedicated probe required")
        meta=G["check"](args.base,args.combined,args.binary.parent)
        check(digest(encode(meta))==STAGE and digest(encode(meta["files"]))==SOURCE,"wrong stage")
        P["sources"](G["ROOT"],P["LIVE"],P["HOST"])
        return P["inspect"](self.ctx,args)

    def summarize(self,p,pin,records):
        check(0<len(records)<=len(p["commands"]),"wrong observation count")
        seen(records,self.prior)
        check(records[0]["started_ns"]>max(v["ended_ns"] for v in
              (p["receiver"],p["g64"],p["control"]) if v),"cross-study overlap")
        if self.contract:
            return contract_report(self.ctx,p,pin,records[0])
        return super().summarize(p,pin,records)

    def collect(self,args):
        if not self.contract:
            return super().collect(args)
        # Combined records include a final_audit_ns duration. The native
        # combined normalizer preserves it instead of subtracting launch time.
        sender=bind(L["Study"].collect,C=dict(L["C"],relative=K["C"]["relative"]))
        return sender(self,args)


def prepare(ctx,parent,receiver,control):
    links,prior=history(ctx,parent,receiver)
    if control is not None:
        folder,pin,stamp=control
        folder=Path(folder)
        test=Study(ctx,links,prior)
        p=test.load(folder,pin)
        check(K["H"]["receipt"](stamp) and test.replay(folder,stamp)["summary"]["contract_verified"],
              "unverified contract")
        rows=[E["_record"](test,folder,stamp,"00.json")]
        prior=seen(rows,prior)
        links=dict(links,control=link(pin,stamp,p["binary"],p["stage"],rows))
    return Study(ctx,links,prior)


def replay(folder,pin,stamp,tokenizer,parent,receiver,control=None):
    """Requires the completed reverse and, for the screen, its own sealed contract."""
    ctx=S["context"](G["ROOT"],Path(tokenizer))
    study=prepare(ctx,parent,receiver,control)
    check(K["H"]["receipt"](stamp),"external seal required")
    study.load(Path(folder),pin)
    report=study.replay(Path(folder),stamp)
    check(report["pin"]==pin and report["summary"]["complete"],"wrong registration")
    return report


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("init","run","partial","seal","replay"))
    ap.add_argument("root",type=Path)
    ap.add_argument("--tokenizer",type=Path,required=True)
    for key in ("parent","receiver","control"):
        ap.add_argument("--"+key,nargs=3,required=key!="control",metavar=("DIR","PIN","STAMP"))
    ap.add_argument("--base",type=Path,default=G["ROOT"].parent/"project-warm-interactive")
    ap.add_argument("--combined",type=Path,default=G["ROOT"].parent/"project-combined")
    for key in ("binary","model","fixtures","out"):
        ap.add_argument("--"+key,type=Path)
    ap.add_argument("--profile",choices=("contract","screen"))
    ap.add_argument("--pin")
    ap.add_argument("--stamp")
    ap.add_argument("--index",type=int)
    a=ap.parse_args()
    os.umask(0o077)
    if a.action=="replay":
        result=replay(a.root,a.pin,a.stamp,a.tokenizer,a.parent,a.receiver,a.control)
    else:
        ctx=S["context"](G["ROOT"],a.tokenizer)
        study=prepare(ctx,a.parent,a.receiver,a.control)
        a.n=N
        if a.action in ("init","run"):
            check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1"
                  and a.model and a.fixtures and a.binary and shutil.disk_usage(a.root.parent).free>10<<30,
                  "require supervised powered queue and explicit inputs")
        if a.action=="init":
            check(a.profile==("contract" if study.contract else "screen"),"control required before screen")
            print(study.register(a))
            return
        check(a.profile is None,"registered phase only")
        if a.action=="run":
            result=study.collect(a)
            if study.contract:
                result=dict(index=0,contract_verified=True,timing_eligible=False)
        elif a.action=="partial":
            result=study.done(a.root,a.pin,len(list(a.root.glob("[0-9]*.json"))))[0]
        else:
            check(a.out is not None and not a.root.resolve().is_relative_to(a.out.resolve())
                  and not a.out.resolve().is_relative_to(a.root.resolve()),"separate output required")
            print(study.seal(a))
            return
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()

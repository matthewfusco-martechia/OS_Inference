"""Sustained natural K32/V64 service. The 'run' action alone may request a physical launch."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
FILES={
    "ProjectLongHandoff/stage.py":"47a64592c5a38ebfcdc3b8a6393cd31f4984b0e271c9d367ae033ea4a9f7a31b",
    "ProjectSustainedLong/study.py":"9ffefd8ca38114d789c5a1b9de26536d29770d8f2346d9a7df73751669df9e46",
    "ProjectWarmKeys/study.py":"5fbd32ecc5b6d23f3f78af480823a80c314522f0bbaa0796d01db0142b6a53f7",
    "ProjectWarmAnswers/review.py":"80bb53d527639abe416cf5d4eb9368bdd7f1bf80928452077add0b51fd080509"}
SOURCE="3fa61e94fd4a8bb7bbe31b46b15946d2cdd6b1252a8d471cf7d0e8b9e5994323"
STAGE="6026e1671d8ccfef8f47cf8671c18e7c10f5fd357a4c31f6b6c82899748bde6f"


def dependency(name):
    f=HERE.parent/name
    if f.resolve()!=f or sha256(f.read_bytes()).hexdigest()!=FILES[name]:
        raise ValueError("unregistered predecessor "+name)
    return runpy.run_path(str(f))


S,D,W,A=map(dependency,FILES)
L,eq,check,fixed,encode,digest,read=(D[k] for k in ("L","eq","check","fixed","encode","digest","read"))
K,G,E,bind,ROW=(W[k] for k in ("K","G","E","bind","ROW"))
N=D["N"]
BASE=D["SustainedLong"]
SHORT=(G["BANK"]/"sustained-8192-01/data",D["PIN8"],D["STAMP8"])
check(BASE.source==S["BASE"] and S["WARM_STAGE"]==W["STAGE"] and W["SOURCE"]==S["WARM_SOURCE"]
      and ROW==48640 and K["PROFILE"]==S["K"]["PROFILE"],"mixed parents")


def control_check(p):
    fixed(p,n=N,profile="screen",cap_bytes=2560<<20,memory_limit_exclusive=12<<30,
          profile_label=K["PROFILE"],key_group=32,value_group=64,kv_bits=4,row_bytes=ROW,
          pitch_rows=512,prefix_rows=30660,reserve=2560*ROW,stops=[151643,151645],max_predictions=64)
    check(digest(encode(p["controls"])[:-1])==G["CONTROL"],"unrecognized K32 references")
    for slot,name in enumerate(D["ROLES"]):
        ref,grade=p["controls"][slot],p["scores"][name]
        check(grade["exact"] is grade["visible"] is grade["stopped"] is True and
              all(grade["correct"].values()) and not grade["foreign_anywhere"] and
              len(ref["ids"])==(28,28,7)[slot] and ref["active_tokens"]==(32731,32731,166)[slot]
              and ref["prompt_sha256"]==D["REF"][slot]["prompt_sha256"],"quality or fixture hold")


def streams(rows,prior=()):
    hashes=set(prior)
    for r in rows:
        data=[r["trace"]["samples"]]
        for w in r["events"][0]["windows"]:
            for job in (w["agent"],w["chat"]):
                if job and job["status"]!="deferred":
                    data.extend((job["token_times_ns"],job["callback_times_ns"]))
        for seq in data:
            h=digest(encode(seq))
            check(seq and h not in hashes,"reused samples or callbacks")
            hashes.add(h)
    return hashes


def records(study,folder,stamp,n):
    return [E["_record"](study,Path(folder),stamp,f"{i:02}.json") for i in range(n)]


def check_screen(plan,summary,answers):
    control_check(plan)
    fixed(plan,study="warm-keys",stage=W["STAGE"],sources=W["SOURCE"])
    fixed(summary,complete=True,screen_pass=True,eligible=True,ordinary_delivered=True,
          loaded=12,standalone=4,matched_active_states=40,all_correct=40,delivered_ids=784,
          warmup_ids=112,release_qualified=False,paired_p95_established=False)
    fixed(answers,warm_screen_passed=True,k32_quality_verified=True)
    fixed(answers["k32"],pin=digest(encode(plan)),service_correct=40,service_ids=784,
          correct_requests=3,correct_positions=9,missed_service_windows=[],unsafe_processes=[])


def original(ctx,source):
    """Optional predecessor. Never replace its unanswered fields with K32 readings."""
    folder,pin,stamp=source
    study=D["Study"](ctx,SHORT)
    p,s=E["_replay"](study,Path(folder),pin,stamp)
    fixed(s,protocol_screen=True,resource_checks=True,incorrect=4,correct=15,committed=19,attempted=20,
          cancelled=1,deferred=0,functional_screen=False,prior_32k_a_miss=True,matched_expected_callbacks=277)
    rows=records(study,folder,stamp,3)
    return dict(pin=pin,stamp=stamp,binary=p["binary"],source=p["sources"],ended_ns=rows[-1]["ended_ns"],
                summary=s),rows


def ancestry(ctx,parent,receiver,control,screen,g64):
    # Fully reconstruct both earlier K32 contracts, the reverse and the 16 actual jobs.
    study=W["prepare"](ctx,parent,receiver,control)
    folder,pin,stamp=screen
    p,s=E["_replay"](study,Path(folder),pin,stamp)
    answers=A["review"](screen=(Path(folder),pin,stamp))
    check_screen(p,s,answers)
    rows=records(study,folder,stamp,16)
    prior=W["seen"](rows,study.prior)
    short=records(study,SHORT[0],SHORT[2],3)
    prior=streams(short,prior)
    old=None
    if g64:
        old,earlier=original(ctx,g64)
        prior=streams(earlier,prior)
    return dict(**study.links,screen=W["link"](pin,stamp,p["binary"],p["stage"],rows),
                sustained_g64=old),prior


ledger=bind(D["ledger"],ROW=ROW)


def verifier(refs):
    # Preserve the entire sustained oracle including polls, trigger/terminal logic,
    # both decoder segments, late-discard receipts, slot epochs and visibility.
    state=bind(D["state"],ROW=ROW,REF=refs)
    job=bind(D["job"],REF=refs)
    audit=bind(D["audit"],ROW=ROW,REF=refs,state=state,ledger=ledger,job=job)
    return bind(BASE.verify,controls=control_check,audit=audit)


class Policy(BASE):
    name="long-handoff"
    source=SOURCE
    purpose="Four independent private sends while K32 agents replace their own branches. No tail claim."

    @staticmethod
    def files():
        return dict(parent=BASE.files(),bindings=FILES,adapter=digest(read(HERE,"study.py")))

    @staticmethod
    def options(arm):
        return dict(BASE.options(arm),OS_PROJECT_LONG_HANDOFF="1",OS_REQUIRE_POWER="1")

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        row=verifier(p["controls"])(ctx,p,event,marker,command,arm,ack)
        clocks=row["windows"]
        if arm!="idle":
            eq([w["previous_kv_bytes"] for w in clocks],[i*ROW for i in (0,33280,35840,35840)],
               "old tail or mapping dropped")
            eq([w["peak_required_kv_bytes"] for w in clocks],[i*ROW for i in (35840,38400,40960,40960)],
               "wrong admission peak")
            eq([w["old_agent_tail_bytes"] for w in clocks],[0,0,2560*ROW,2560*ROW],"old tail")
        row["preload_ids"]=len(event["preload"]["ids"])
        row["active_rows_final"]=event["final"]["active_rows"]
        row["retained_bytes_final"]=event["final"]["allocated_bytes"]
        return row

    @staticmethod
    def outcome(rows,p):
        s=BASE.outcome(rows,p)
        s["historical_g64_a_miss"]=s.pop("prior_32k_a_miss")
        if s["protocol_screen"]:
            eq([r["callbacks"] for r in rows],[137,28,140],"callback count")
            eq([r["correct"] for r in rows],[7,4,8],"wrong service")
            fixed(s,attempted=20,committed=19,correct=19,cancelled=1,incorrect=0,correct_agents=8,
                  correct_chats=11,deferred=0,matched_expected_callbacks=305,final_kv_bytes=35840*ROW,
                  all_correct=True,functional_screen=True,paired_p95_established=False,release_qualified=False)
            eq([r["active_rows_final"] for r in rows],[34802,0,34802],"logical final state")
        return dict(s,preload_ids=sum(r["preload_ids"] for r in rows),
                    ordinary_success=s["functional_screen"],timing_eligible=False,
                    known_g64_control=p["sustained_g64"],peak_required_kv_bytes=max(
                        r["peak_required_kv_bytes"] for r in rows))


class Study(D["Study"]):
    def __init__(self,ctx,links,prior):
        super().__init__(ctx,SHORT)
        self.policy=Policy
        self.links,self.prior=links,prior
        self.last=max(self.last,links["screen"]["ended_ns"],
                      links["sustained_g64"]["ended_ns"] if links["sustained_g64"] else 0)

    def plan(self,binary,n,profile):
        p=super().plan(binary,n,profile)
        existing={self.links[k]["binary"] for k in ("parent","receiver","g64","control","screen")}
        if self.links["sustained_g64"]:
            existing.add(self.links["sustained_g64"]["binary"])
        check(L["H"]["receipt"](binary) and binary not in existing and
              self.links["screen"]["binary"]==self.links["control"]["binary"],
              "unbound or earlier binary")
        # The G64 setup passes its own original-control checks first. Only the
        # independently scored K32 controls may reach this host's validator.
        result=dict(p,**self.links,stage=STAGE,profile_label=K["PROFILE"],key_group=32,value_group=64,
                    kv_bits=4,row_bytes=ROW,pitch_rows=512,prefix_rows=30660,reserve=2560*ROW)
        control_check(result)
        return result

    def attest(self,args):
        check(args.binary.resolve()==args.native.resolve()/".build/project/handoff/project-probe","wrong host")
        evidence=S["render"](args.base,args.warm,args.combined,args.native,True)
        check(digest(encode(evidence))==STAGE and evidence["source"]==SOURCE,"staged build drift")
        return L["Study"].attest(self,args)

    def summarize(self,p,pin,rows):
        streams(rows,self.prior)
        return super().summarize(p,pin,rows)


def prepare(tokenizer,parent,receiver,control,screen,g64=None):
    ctx=L["S"]["context"](L["ROOT"],Path(tokenizer))
    return Study(ctx,*ancestry(ctx,parent,receiver,control,screen,g64))


def prerequisites(service):
    return dict(sustained_8192_pin=D["PIN8"],sustained_8192_stamp=D["STAMP8"],
                k32={k:service.links[k] for k in ("parent","receiver","control","screen")},
                sustained_g64=service.links["sustained_g64"],source=SOURCE,stage=STAGE,
                authorization=False)


def replay(folder,pin,stamp,tokenizer,parent,receiver,control,screen,g64=None):
    service=prepare(tokenizer,parent,receiver,control,screen,g64)
    service.load(Path(folder),pin)
    check(L["H"]["receipt"](stamp),"external seal required")
    report=service.replay(Path(folder),stamp)
    check(report["pin"]==pin and report["summary"]["complete"],"unexpected registration")
    return report


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("parents","init","run","partial","seal","replay"))
    parser.add_argument("root",type=Path,nargs="?")
    parser.add_argument("--tokenizer",type=Path,required=True)
    for key in ("parent","receiver","control","screen","g64"):
        parser.add_argument("--"+key,nargs=3,required=key!="g64",metavar=("DIR","PIN","STAMP"))
    S["arguments"](parser)
    for key in ("binary","model","fixtures","native","out"):
        parser.add_argument("--"+key,type=Path)
    for key in ("pin","stamp"):
        parser.add_argument("--"+key)
    parser.add_argument("--index",type=int,choices=(0,1,2))
    a=parser.parse_args()
    os.umask(0o077)
    a.n,a.profile=N,"screen"
    check((a.root is None)==(a.action=="parents"),"study directory")
    if a.action in ("init","run"):
        check(all(os.getenv(k)=="1" for k in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER"))
              and all((a.binary,a.model,a.fixtures,a.native)),"approved host and explicit inputs required")
    service=prepare(a.tokenizer,a.parent,a.receiver,a.control,a.screen,a.g64)
    if a.action=="parents":
        print(encode(prerequisites(service)).decode(),end="")
        return
    if a.action=="init":
        print(service.register(a))
        return
    check(L["H"]["receipt"](a.pin),"external plan required")
    if a.action=="run":
        check(a.index is not None,"index")
        row=service.collect(a)
        print(encode(row).decode(),end="")
        if not row["progress"]["prefix_safe"]:
            raise SystemExit(1)
        return
    if a.action=="seal":
        check(a.out and not a.out.resolve().is_relative_to(a.root.resolve())
              and not a.root.resolve().is_relative_to(a.out.resolve()),"new export directory")
        print(service.seal(a))
        return
    if a.action=="replay":
        service.load(a.root,a.pin)
        check(L["H"]["receipt"](a.stamp),"external stamp required")
        report=service.replay(a.root,a.stamp)
        check(report["pin"]==a.pin,"unexpected registration")
    else:
        report=service.done(a.root,a.pin,len(list(a.root.glob("[0-9]*.json"))))[0]
    print(encode(report).decode(),end="")


if __name__=="__main__":
    main()

"""Public, aggregate-only replay of progress, budget cliffs and sampling exposure."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
M = runpy.run_path(str(HERE/"admission.py"))
B, Window, Other, pin, need, MIB = (M[k] for k in ("B","Window","Other","pin","need","MIB"))
# Only for exercising the dry actor. No physical source attests these bounds.
ILLUSTRATIVE = Other(8<<30,256*MIB)
OBS = {
    "8k-g64": ("sustained-8192-01/data/02.json","aef7c87eeaf18d259e7955f1e906c9ccef94656446967a1e2a600d3e4195d3df"),
    "32k-k32": ("inventory-32704-01/data/03.json","a1324bb9381fdbc65f2618b611a523449205008a5b5cb89678fe63cb28b3375b"),
    "32k-g64": ("c-screen-32704-01/data/24.json","2ab6cfdaa89c6cc714a5cdf1c126b0c82cb82ce6a53904fbbd793cd3ef037772"),
}


def dependency(name,expected):
    path=HERE.parent/name
    pin(path,expected)
    return runpy.run_path(str(path))


def frame(profile="8k-g64",chat=True,retiring=0,ceiling=M["LIMIT"]):
    """Opaque CPU fixtures. No serialized handle has authority."""
    n,width,matched,capacity,_ = B["PROFILES"][profile]
    scope=B["Scope"](1,2,3,4,5,6,profile)
    def planes(x):
        return tuple(range(x,x+240))
    old=tuple(B["Prior"](scope,i,30+i,40+i,2560 if i<2 else 512,planes(1000+i*300))
              for i in range(2+int(chat)))
    writers=tuple(B["Lane"](scope,i,10+i,20+i,7,matched,2560,22,n-matched+21,
                            planes(2000+i*300),tuple(range(3000+i*3,3003+i*3))) for i in (0,1))
    owed=((4000,retiring),) if retiring else ()
    return B["Pair"](scope,8,9,7,width,capacity,writers,old,owed,ceiling=ceiling)


def chat(f):
    return B["Ticket"](f.scope,2,12,22,tuple(range(5000,5240)))


def issue(w):
    d=w.plan(w.f)
    need(d.action in ("single","pair"),"no modeled issue")
    c=w.encode(d,w.f)
    need(w.submit(c,w.f)=="drain_required","submission veto")
    return w.drain(c,completed=True,returned=240*(1+len(c.jobs)))


def scenario(profile,transfers):
    w=Window(frame(profile),ILLUSTRATIVE)
    first=w.plan(w.f)
    if first.action!="pair":
        return {"first":first.action}
    c=w.encode(first,w.f)
    need(w.submit(c,w.f)=="drain_required","submission")
    ticket=chat(w.f)
    need(w.offer(ticket)=="queued","chat offer")
    results=w.drain(c,completed=True,returned=720)
    renewal=w.foreground(ticket,w.f,"served")
    for r in results:
        w.accept(r,w.f)
        if r.slot in transfers:
            w.handoff(r,r.lane,w.f,aliases=0,exclusive=True,live=True)
    next_plan=w.plan(w.f)
    pair=w.trials[0]
    if next_plan.action in ("pair","single"):
        for r in issue(w):
            w.accept(r,w.f)
    return dict(first=asdict(first.bill),renewed=asdict(renewal),second_pair=asdict(pair),
                route=next_plan.action,moved=list(next_plan.moved),
                charged=asdict(w.bill()),next=w.plan(w.f).action,progress=w.status())


def intervals(doc):
    """Count only sampler timestamp coverage in matched ordinal brackets."""
    e=doc["events"][0]
    rows=([w["agent"] for w in e["windows"]] if "windows" in e else
          [r for r in doc["events"] if r["slot"] in (0,1)])
    tr=doc["trace"]
    need(not tr["missed"] and tr["swapouts"]==0 and
         tr["power_start"]==tr["power_end"]=="AC Power","bad parent capture")
    samples=[round(s["seconds"]*1e9) for s in tr["samples"]]
    need(samples and samples==sorted(set(samples)),"sampler")
    observed=[]
    for r in rows:
        times=r["token_times_ns"]
        need(len(r["ids"])==len(times) and times==sorted(set(times)) and
             r["ids"][-1] in (151643,151645),"bad natural reference")
        if len(times)<24:
            observed.append(dict(slot=r["slot"],stop_at=len(times)))
            continue
        a,b,c=times[21:24]
        need(samples[0]<a<b<c<samples[-1],"unbracketed")
        # The collector rounds timestamps to microseconds. Include ambiguous ties.
        observed.append(dict(slot=r["slot"],first_delta_ns=b-a,second_delta_ns=c-b,
                             sample_marks=sum(a-1000<=s<=c+1000 for s in samples),
                             bracket_ns=min(s for s in samples if s>c)-max(s for s in samples if s<a)))
    return dict(agents=observed,sampled=tr["sampled_peak_bytes"],
                difference_to_process_cap=M["PROCESS"]-tr["sampled_peak_bytes"],
                growth_bound=None)


def proof():
    baseline=dependency("ProjectBatchAdmission/audit.py",
        "49b643bab96ef4cc57e343d58c807b20e380144d2162902c8c3352cff6f1fe8b")
    prior=baseline["controls"]()
    d={k:json.loads(pin(PUBLIC/name,h)) for k,(name,h) in OBS.items()}
    controls=d["8k-g64"]["events"][0]["windows"]
    k=d["32k-k32"]["events"]
    for i,w in enumerate(controls):
        a=w["agent"]
        need(a["slot"]==i%2 and k[i%2]["slot"]==i%2 and len(a["ids"])==28 and
             a["ids"]==controls[i%2]["agent"]["ids"] and
             a["ids"][21:24]==k[i%2]["ids"][21:24],"ordinal divergence")
    need(all(k[0]["ids"][i]!=k[1]["ids"][i] for i in (21,22,23)),"indistinct continuation")
    need(d["32k-g64"]["events"][0]["ids"][-1]==151645 and
         len(d["32k-g64"]["events"][0]["ids"])==21,"G64 earlier stop")
    need(prior["k32_serial_max"]==k[1]["admission"]["required"] and
         prior["sustained_8k_retained"]==controls[-1]["released"]["allocated_bytes"],"ledger drift")
    independent=json.loads(pin(PUBLIC/"inventory-32704-01/data/04.json",
        "dbe5757852fdfe66a7c397b57b9b2be0447c61597a574e66b4881b39f83c9f10"))["events"]
    failed=independent[1]["deferral"]["admission"]
    later=independent[1]["admission"]
    model=B["charge"]("32k-k32",old=0,shared=False,chat=True)
    need(failed["required"]==model["kv_peak"]>M["LIMIT"] and
         later["required"]==failed["required"]-failed["tail"] and
         later["held"]==independent[2]["admission"]["tail"] and later["shared_rows"]==0,
         "unshared denial")
    prior.update(independent_k32_denied=failed["required"],
                 independent_k32_later_nominal=later["required"],
                 private_return_witnessed=False)
    return dict(serial=prior,reference={k:intervals(v) for k,v in d.items()})


def edited():
    rc=json.loads(pin(PUBLIC/"rc-32704-01/verified.json",
        "02da008ad75c608af2f8e0de952216cb9f50aad1179e139017bdac34343956d6"))
    row=rc["jobs"][9]
    fit=dependency("ProjectRestoreChatPitch/ledger.py",
        "73a056feef2a0f90de02f31168de7dbeb05960ba3808a23b451436b3c8b0d735")
    need(rc["complete"] and row["action"]=="fit-edited" and row["deferred"]==["replace-a"],
         "edited evidence")
    # Even one new preparation, before any duplicate writer or scratch.
    result={}
    for profile in ("32k-g64","32k-k32"):
        width=B["PROFILES"][profile][-1]
        old=(16384+2*16896+2560+2560)*width
        single=old+16896*width
        result[profile]=dict(held_plus_reserve=old,one_more_preparation=single,
                             fits=single<=M["LIMIT"])
    g=result["32k-g64"]
    need(row["max_accepted_bytes"]==g["held_plus_reserve"] and
         row["deferred_bytes"]==[g["one_more_preparation"]],"measured edit mismatch")
    exact=fit["report"]()["methods"]["tight"]["stock_max"]["exact_all"]
    result["tight_chat_k32_single"]=exact+16896*fit["ROW"]
    return result


def source(root):
    A=dependency("ProjectPairedCustody/stage.py",
        "597e634cf41241e5f7c40e6328ae42c24103bd67b846e1ac099c48e4a44ef518")
    files,meta=A["compose"](root)
    P=A["P"]
    need(A["digest"](A["encode"](meta))==
         "1ce215988c6b8dbecf8de61e8d69b541f70ea12395019d71e4d9b43af9624ffb","changed stage")
    scratch,_=P["stock"](P["sources"](root)[P["METAL"]].decode())
    actual=P["bill"](scratch)
    need(actual["pair_rounded"]==2*M["LANE"] and actual["controls_included"]==6*M["PAGE"],
         "scratch drift")
    cpp=files[A["CPP"]].decode()
    metal=files[A["H"]["CORE"]+P["METAL"]].decode()
    need("std::array<std::array<uint32_t,8192>,2> ids" in cpp and "uint32_t pending[2]" in cpp and
         metal.index("MetalBackend a(LaneTag{}") < metal.index("if (owner.separate())") and
         cpp.index("c.copied!=480") < cpp.index("pairedReplacement(c.model"),"serial charge drift")
    need(A["C"]["MEMORY"]["required_bytes"]==Window(frame(chat=False)).bill(2,2).nominal,
         "unmatched pilot bill")
    return actual


def report():
    return dict(unit="bytes",dispatch_allowed=False,measured=proof(),edited=edited(),
                hypothetical_bounds=asdict(ILLUSTRATIVE),
                arithmetic_only={p:dict(
                    single=asdict(Window(frame(p)).bill(1,1)),
                    serial_control_or_pair=asdict(Window(frame(p)).bill(2,2)))
                    for p in B["PROFILES"]},
                comparison={p:{name:scenario(p,slots) for name,slots in (
                    ("copy",()),("one_exclusive",(0,)),("both_exclusive",(0,1)))}
                    for p in B["PROFILES"]})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,help="optional matching reviewed native source tree")
    args=parser.parse_args()
    if args.root:
        source(args.root.resolve(strict=True))
    print(json.dumps(report(),indent=2,sort_keys=True))

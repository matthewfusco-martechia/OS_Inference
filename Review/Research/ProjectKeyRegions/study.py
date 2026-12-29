"""Fresh 32K A/B width discriminator. No latency or promotion decision."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COLLECTOR = "844b2867bda841152e26c4d4a8a67b8ee486b5ace47178c5852e5e0eaef425f9"
GENERATOR = "a03966c9e5e8bfc4bf596010035d35a0412364289fef68bff8a9248e1a1b8f02"
STAGE = "e70c87a0dc9b5ab8a1c34bcf10eb6b0601df5a86280697a9b5e05a61f301902f"
SHARED = "7073e6800a72bce689c3fe8ada085e623abd040cd0b56ef839a5b426a1d89386"


def tool(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unverified tool")
    return runpy.run_path(str(path))


Q = tool(HERE.parent/"ProjectSharedKeysCheck/study.py",COLLECTOR)
S,H,P,check,read,encode,digest,write = (Q[k] for k in ("S","H","P","check","read","encode","digest","write"))
A,B = NAMES = ("agent_a","agent_b")
N,CUT,ROW,PITCH = 32704,30660,48640,32768
MODES = ("GG","KK","KG","GK")
WIDTH = {"G":46080,"K":ROW}
COMMANDS = [["combined",f"32704-regions-{i:03}-{MODES[i//2]}","forced","0","0","alone",NAMES[i%2]]
            for i in range(8)]
PROFILE = Q["PROFILE"].replace("k32v64-shared","keyregions")
GUARD = 12<<30


def context(tokenizer):
    P["sources"](ROOT,P["DEPS"],P["LIB"])
    reg = runpy.run_path(str(ROOT/"scripts/project/registration.py"))
    tok = reg["classic"]["work"]["tokenizer"](Path(tokenizer))
    return reg,tok


def cases():
    raw = read(ROOT,"docs/prefill/project-verification/manifest.json",S["MANIFEST"])
    items = {c["name"]:c for c in json.loads(raw)["cases"] if c["name"] in NAMES and c["size"]==N}
    check(set(items)==set(NAMES) and all(c["project"]=="orchard" and c["session"]==name and
          c["project_tokens"]==CUT and c["width"]==2044 and c["length"]==N and
          c["path"]==f"{N}/{name}.json" for name,c in items.items()),"case drift")
    return items


def controls(ctx,identity):
    """Join forced and natural whole-state commitments to the original precision experiment."""
    get = Q["public_plan"]
    old,screen,src = get("k32-02",Q["SCREEN"])
    check(old["checkpoint"]==identity["checkpoint_sha256"] and old["project"]==S["MANIFEST"]
          and old["groups"]==dict(key=32,value=64),"wrong precision source")
    links = {"screen":src["study"]}
    controls = {}
    for mode,name,idx in (("GG","c-smoke-32704-01",Q["SMOKE"]),("KK","sharedk32-32704-01",SHARED)):
        p,load,m = get(name,idx)
        report = json.loads(read(Q["BANK"]/name,"verified.json",m["report_sha256"]))
        check(report["complete"] is True and m["study"]["pin"]==report["pin"] and
              p["checkpoint_sha256"]==identity["checkpoint_sha256"] and
              p["inputs_sha256"]==identity["inputs_sha256"]==old["inputs"] and
              p["binary_sha256"]!=identity["binary_sha256"] and
              p["profile_label"]==(identity["execution"] if mode=="GG" else Q["PROFILE"]),"parent profile")
        if mode=="KK":
            check(p["stage"]==Q["STAGE"] and report["stamp"]==m["study"]["evidence"] and
                  report["controls_verified"] is True and not report["failures"],"parent not verified")
        links[mode]=m["study"]
        controls[mode]={}
        for case,fixture in cases().items():
            slot=NAMES.index(case)
            source=(14 if case==A else 4)+int(mode=="GG")
            job=old["jobs"][source]
            output=screen(f"{source:02}.result.json")
            ids=output["token_ids"]
            check(job["name"]==case and job["n"]==N and job["prompt_file_sha256"]==fixture["sha256"]
                  and output["kv_group_size"]==(64 if mode=="GG" else old["groups"])
                  and output["kv_bits"]==4 and output["reused_tokens"]==0 and len(ids)==64,
                  "standalone pairing")
            anchor=dict(ids=ids,source_index=source,prompt_sha256=fixture["sha256"])
            for i,k in ((slot,"full"),(slot+3,"stop")):
                record=load(f"{i:02}.json")
                e,=record["events"]
                target=ids if i<3 else S["stopped"](ids)
                check(record["pin"]==m["study"]["pin"] and e["case"]==case and e["slot"]==slot
                      and e["prompt_sha256"]==fixture["sha256"] and e["ids"]==target
                      and e["forced"] is (i<3) and e["reused"]==0 and e["length"]==N
                      and e["active_tokens"]==N+len(target)-1 and H["receipt"](e["cache_sha256"])
                      and e["final"]=={str(slot):dict(active_tokens=e["active_tokens"],
                                                       cache_sha256=e["cache_sha256"])},"wrong active anchor")
                anchor[k]=e["cache_sha256"]
            score=S["answer"](ctx,fixture,ids,True)
            check(score["exact"]==(mode=="KK" or case==B) and score["stopped"]
                  and len(S["stopped"](ids))==(21 if case==A and mode=="GG" else 28),
                  "changed anchor quality")
            controls[mode][case]=anchor
    return links,controls


def plan(ctx,binary):
    identity=ctx[0]["registration"](binary)
    parents,anchors=controls(ctx,identity)
    return dict(schema=1,n=N,profile="keyregions",execution=PROFILE,commands=COMMANDS,
        binary_sha256=binary,checkpoint_sha256=identity["checkpoint_sha256"],inputs_sha256=identity["inputs_sha256"],
        device=ctx[0]["classic"]["HOST"],parents=parents,anchors=anchors,
        fixture_hashes={"manifest.json":S["MANIFEST"],**{c["path"]:c["sha256"] for c in cases().values()}},
        driver=digest(read(HERE,"study.py")),stage=STAGE,generator=GENERATOR,collector=COLLECTOR,
        indices={"public":[0,CUT],"private_prompt":[CUT,N],"feedback":[N,N+63]},
        physical_row_bytes=ROW,canonical_row_bytes=WIDTH,group_size={"G":64,"K":32},value_width=64,
        pitch=PITCH,reserve=2560*ROW,limit=2560<<20,max_tokens=64,stop_inclusive=list(S["STOPS"]),
        gap_s=1.5,resident_limit_exclusive=GUARD,timing_eligible=False,release_qualified=False)


def extent(mode,n):
    sizes=[CUT,min(n,N)-CUT,max(0,n-N)]
    return sizes,n*ROW,sum(size*WIDTH[key] for size,key in zip(sizes,mode+mode[-1],strict=True))


def snapshot(obj,mode,n):
    keys={"rows","physical","canonical","physical_bytes","canonical_bytes","unequal_pairs"}
    if n>=N: keys.add("live_private_v")
    check(isinstance(obj,dict) and set(obj)==keys and (n<N or H["receipt"](obj["live_private_v"])),
          "snapshot keys")
    sizes,x,y=extent(mode,n)
    check(encode([obj[k] for k in ("rows","physical_bytes","canonical_bytes")])==encode([n,x,y])
          and H["receipt"](obj["physical"]) and H["receipt"](obj["canonical"])
          and ((x==y)==(obj["physical"]==obj["canonical"])),"canonical accounting")
    counts=obj["unequal_pairs"]
    check(type(counts) is list and len(counts)==3,"metadata regions")
    for key,r,changed in zip(mode+mode[-1],sizes,counts,strict=True):
        check(type(changed) is int and 0<=changed<=r*40*8*2*2 and
              bool(changed)==(key=="K" and r>0),"missing fine coefficients or inexact expansion")


def validate_witness(m,e,anchor,previous):
    w=e["regions"]
    check(type(w) is dict and set(w)=={"mode","public","prompt","prompt_after","stop","full"}
          and w["mode"]==m,"region route")
    for k,n in (("public",CUT),("prompt",N),("prompt_after",N),("full",N+63)):
        snapshot(w[k],m,n)
    stopped=S["stopped"](e["ids"])
    has_stop=stopped[-1] in S["STOPS"]
    if has_stop:
        snapshot(w["stop"],m,N+len(stopped)-1)
    else:
        check(w["stop"] is None,"snapshot at nonexistent stop")
    check(w["full"]["physical"]==e["cache_sha256"] and w["prompt"]==w["prompt_after"],
          "live digest drift")
    ladder=[w["public"],w["prompt"]]+([w["stop"]] if has_stop else [])+[w["full"]]
    # The same live digest cannot prove two different extents, even
    # across physical and canonical views or nonadjacent snapshots.
    def distinct(x,y):
        return {x["physical"],x["canonical"]}.isdisjoint((y["physical"],y["canonical"]))
    for i,y in enumerate(ladder):
        check(all(x["rows"]==y["rows"] or distinct(x,y) for x in ladder[:i]),
              "cross-extent state alias")
    for x,y in zip(ladder,ladder[1:]):
        if x["rows"]==y["rows"]:
            check(x==y,"unequal repeated active range")
        else:
            check(all(x[k]!=y[k] for k in ("physical","canonical")) and
                  x["unequal_pairs"][:1]==y["unequal_pairs"][:1] and
                  (x["rows"]<N or x["unequal_pairs"][1]==y["unequal_pairs"][1])
                  and x["unequal_pairs"][2]<=y["unequal_pairs"][2],"snapshot prefix drift")
    check(all(o["live_private_v"]==w["prompt"]["live_private_v"] for o in ladder[1:]),
          "live values changed")
    for j,u in enumerate(previous):
        if u["mode"][0]==m[0] and NAMES[j%2]==e["case"]:
            check(u["prompt"]["live_private_v"]==w["prompt"]["live_private_v"],
                  "private values changed before seam")
        if m[0]==u["mode"][0]:
            check(u["public"]==w["public"],"same public region changed")
        else:
            check(u["public"]["physical"]!=w["public"]["physical"],"public profile aliased")
        for key in ("public","prompt","stop","full"):
            old=u[key]
            if old is None:
                continue
            for new in ladder:
                if key=="public" and new["rows"]==CUT and m[0]==u["mode"][0]:
                    continue
                check(distinct(old,new),"cross-run state alias")
    reasons=[]
    if anchor:
        if e["ids"]!=anchor["ids"]:
            reasons.append("forced ID anchor")
        for cut in ("stop","full"):
            if not w[cut] or w[cut]["canonical"]!=anchor[cut]:
                reasons.append(cut+" canonical anchor")
    return reasons


def first(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None if len(a)==len(b) else min(len(a),len(b)))


def quality(ctx,fixture,ids):
    base=S["answer"](ctx,fixture,ids,True)
    seq=S["stopped"](ids)
    stop=seq[-1] if seq[-1] in S["STOPS"] else None
    visible=seq[:-1] if stop else seq
    text=ctx[1].decode(visible,skip_special_tokens=True).strip()
    codes=re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    raw=re.findall(r"\d+",text)
    fields={}
    for i,(name,expected) in enumerate(zip(fixture["field_names"],fixture["expected"],strict=True)):
        slots=[j+1 for j,value in enumerate(codes) if value==expected]
        status="correct" if i+1 in slots else "shifted" if slots else "missing"
        fields[name]=dict(status=status,found_at=slots,raw_correct=i<len(raw) and raw[i]==expected)
        check((status=="correct")==base["correct"][name],"scorer disagreement")
    exact_ids=[220 if ch==" " else int(ch)+15 for ch in " ".join(fixture["expected"])]
    return dict(fields=fields,counts={s:sum(x["status"]==s for x in fields.values())
                for s in ("correct","shifted","missing")},exact=base["exact"],visible=base["visible"],
                exact_ids=visible==exact_ids,malformed_runs=base["malformed_runs"],stop_id=stop,
                stop_index=len(seq)-1 if stop else None,exact_and_stopped=bool(stop and base["exact"]))


def contrast(ctx,fixture,ids,report,anchor):
    base=anchor["ids"]
    before=quality(ctx,fixture,base)
    changes={}
    for name,old in before["fields"].items():
        new=report["fields"][name]
        changes[name]=[old["status"],new["status"]]
    losses=[]
    for name,(old,new) in changes.items():
        if old=="correct" and new!="correct": losses.append("position:"+name)
        if old!="missing" and new=="missing": losses.append("presence:"+name)
        if before["fields"][name]["raw_correct"] and not report["fields"][name]["raw_correct"]:
            losses.append("raw:"+name)
    for key in ("exact","exact_ids","exact_and_stopped","visible"):
        if before[key] and not report[key]: losses.append(key)
    if report["malformed_runs"]>before["malformed_runs"]: losses.append("malformed")
    if report["stop_id"]!=before["stop_id"]: losses.append("stop")
    return dict(losses=losses,fields=changes,first_id=first(ids,base),
                first_through_stop=first(S["stopped"](ids),S["stopped"](base)),
                stop_index_change=None if report["stop_id"] is None else report["stop_index"]-before["stop_index"])


def analyze(ctx,p,pin,rows):
    check(0<=len(rows)<=8 and digest(encode(p))==pin and p["commands"]==COMMANDS,"plan or count")
    seen,prior,proofs,items=set(),0,[],[]
    data=cases()
    for i,row in enumerate(rows):
        mode=MODES[i//2]
        case=NAMES[i%2]
        e,=row["events"]
        # Each fresh command gets an independent comparison scope. Use the
        # original per-process checklist and K32 accounting without its pooled rates.
        plain={k:v for k,v in e.items() if k!="regions"}
        result=Q["process"](ctx,p,pin,i,dict(row,events=[plain]),prior,seen,{},{},data)
        prior=row["ended_ns"]
        expected=p["anchors"].get(mode,{}).get(case)
        reasons=validate_witness(mode,e,expected,proofs)
        proofs.append(e["regions"])
        score=quality(ctx,data[case],e["ids"])
        change={key:contrast(ctx,data[case],e["ids"],score,by_case[case])
                for key,by_case in p["anchors"].items()}
        if not expected and change["GG"]["losses"]: reasons.append("new loss vs G64")
        if not score["visible"] or not score["stop_id"]: reasons.append("no visible stopped answer")
        if score["visible"] and e["visible_ns"]>e["token_times_ns"][1]: reasons.append("late visibility")
        times=[0]+[x["seconds"] for x in row["trace"]["samples"]]+[row["ack_ns"]*1e-9]
        gap=max(b-a for a,b in zip(times,times[1:]))
        if gap>p["gap_s"] or result["missed_polls"]: reasons.append("incomplete sampling")
        if not result["sampled_below_12_gib"] or result["peak_mlx_bytes"]>=GUARD:
            reasons.append("memory ceiling")
        check(not reasons or i==len(rows)-1,"continued after a hold")
        items.append(dict(index=i,case=case,mode=mode,quality=score,versus=change,failures=reasons,
            evidence=e["regions"],id_sha256=digest(encode(e["ids"])),max_poll_gap_s=gap,
            sampled_peak_bytes=row["trace"]["sampled_peak_bytes"],peak_mlx_bytes=result["peak_mlx_bytes"],
            allocated_bytes=e["allocated_bytes"],required_bytes=e["admission"]["required"]))
    return items


def disposition(items,complete):
    out={}
    for m in ("KG","GK"):
        runs=[r for r in items if r["mode"]==m]
        losses={base:[r["case"] for r in runs if r["versus"][base]["losses"]] for base in ("GG","KK")}
        out[m]=dict(observed=len(runs),losses=losses,
            recovered_without_loss=(not any(losses.values()) and
                all(r["versus"]["KK"]["first_through_stop"] is None for r in runs))
                if complete else None)
    return out


def totals(items):
    result={}
    for key in MODES:
        group=[r["quality"] for r in items if r["mode"]==key]
        result[key]=dict(requests=len(group),fields=4*len(group),
            stopped_exact=sum(x["exact_and_stopped"] for x in group),
            stopped=sum(x["stop_id"] is not None for x in group),
            **{k:sum(x["counts"][k] for x in group) for k in ("correct","shifted","missing")})
    return result


def collect(root,pin,ctx):
    root=Path(root)
    check(H["receipt"](pin) and root.is_dir() and not root.is_symlink(),"registration required")
    parse=ctx[0]["parse"]
    raw=read(root,"plan.json",pin)
    p=plan(ctx,parse(raw)["binary_sha256"])
    check(raw==encode(p),"plan changed")
    files={"plan.json":pin}
    names={x.name for x in root.iterdir()}
    rows,prev,bad=[],pin,None
    def take(key):
        raw=read(root,key)
        obj=parse(raw)
        check(raw==encode(obj),"noncanonical result")
        files[key]=digest(raw)
        return obj
    for i in range(len(COMMANDS)):
        mark,key,fail=(f"{i:02}."+k for k in ("started","json","failure.json"))
        if mark not in names: break
        link=Q["marker"](p,pin,i,prev)
        check(encode(take(mark))==encode(link),"broken launch chain")
        if key not in names:
            reason="interrupted"
            if fail in names:
                obj=take(fail)
                reason=obj["reason"]
                check(reason in Q["REASONS"] and encode(obj)==encode(dict(link,reason=reason)),
                      "invalid failure")
            bad=dict(index=i,reason=reason)
            break
        rows.append(take(key))
        prev=files[key]
    check(set(files)==names,"extra, conflicting or skipped record")
    items=analyze(ctx,p,pin,rows)
    failures=[dict(index=r["index"],reason=x) for r in items for x in r["failures"]]
    if bad:
        check(not failures,"launch after failed observation")
        failures.append(bad)
    complete=len(rows)==8 and not failures
    report=dict(profile=p["profile"],n=N,stage=STAGE,pin=pin,stamp=digest(encode(files)),parents=p["parents"],
        complete=complete,verified=len(rows),runs=items,failures=failures,
        pending=list(range(len(rows)+int(bool(bad)),8)),
        controls_verified=len(items)>=4 and not any(f["index"]<4 for f in failures),
        totals=totals(items),mixed=disposition(items,complete),release_qualified=False,timing_eligible=False,
        scope="Two existing requests. Forced trajectories. Observational scoring through first stop only.")
    return p,files,prev,report


def replay(folder,pin,stamp,tokenizer):
    result=collect(folder,pin,context(tokenizer))[-1]
    check(H["receipt"](stamp) and result["stamp"]==stamp and (result["complete"] or result["failures"]),
          "missing terminal outcome or wrong evidence pin")
    return result


def seal(ctx,root,pin,out):
    _,files,_,report=collect(root,pin,ctx)
    check(report["complete"] or report["failures"],"successful partial cannot seal")
    check(root.resolve() not in out.resolve().parents,"separate export required")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,h in files.items():
        write(out/name,read(root,name,h))
    check(collect(out,pin,ctx)[-1]==report,"changed export")
    return report


def attest(ctx,args):
    stage=tool(HERE/"stage.py",GENERATOR)
    check(args.binary.name=="project-probe" and args.binary.resolve(strict=True)==args.binary and
          os.access(args.binary,os.X_OK) and stage["commands"]()==COMMANDS and stage["PROFILE"]==PROFILE and
          digest(encode(stage["check"](args.native,args.binary.parent)))==STAGE,"different stage")
    P["sources"](ROOT,P["LIVE"],P["HOST"])
    read(args.fixtures,"manifest.json",S["MANIFEST"])
    a,b=[ctx[0]["parse"](read(args.fixtures,c["path"],c["sha256"])) for c in cases().values()]
    check(len(a)==len(b)==N and a[:CUT]==b[:CUT] and a[CUT:]!=b[CUT:],"private seam changed")
    return ctx[0]["inspect"](args.model,args.binary)["binary_sha256"]


def step(ctx,args):
    root,pin,i=args.root,args.pin,args.index
    p,files,prev,report=collect(root,pin,ctx)
    check(type(i) is int and i==report["verified"]<8 and not report["failures"] and
          (i<4 or report["controls_verified"]),"spent attempt, prior failure or missing controls")
    previous=[ctx[0]["parse"](read(root,f"{j:02}.json",files[f"{j:02}.json"])) for j in range(i)]
    link=Q["marker"](p,pin,i,prev)
    write(root/f"{i:02}.started",encode(link))
    reason="preflight failed"
    try:
        check(attest(ctx,args)==p["binary_sha256"],"changed executable or inputs")
        reason="capture failed"
        with TemporaryDirectory(prefix="keyregions-") as tmp:
            row=Q["capture"](ctx,Namespace(**dict(vars(args),root=Path(tmp))),p)
        reason="unverified native result"
        check(attest(ctx,args)==p["binary_sha256"],"changed executable or inputs")
        analyze(ctx,p,pin,previous+[row])
    except BaseException as exc:
        if isinstance(exc,(KeyboardInterrupt,SystemExit)): reason="interrupted"
        else: reason=Q["ERRORS"].get(str(exc),reason)
        write(root/f"{i:02}.failure.json",encode(dict(link,reason=reason)))
    else:
        write(root/f"{i:02}.json",encode(row))
    return collect(root,pin,ctx)[-1]


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("init","step","partial","seal","replay"))
    ap.add_argument("root",type=Path)
    ap.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
    ap.add_argument("--tokenizer",type=Path,required=True)
    for k in ("model","binary","fixtures","out"): ap.add_argument("--"+k,type=Path)
    ap.add_argument("--pin")
    ap.add_argument("--stamp")
    ap.add_argument("--index",type=int,choices=range(8))
    a=ap.parse_args()
    os.umask(0o077)
    if a.action=="replay":
        result=replay(a.root,a.pin,a.stamp,a.tokenizer)
    else:
        ctx=context(a.tokenizer)
        if a.action in ("init","step"):
            check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")==os.getenv("OS_REQUIRE_POWER")=="1"
                  and a.binary and a.fixtures and a.model and shutil.disk_usage(a.root.parent).free>10<<30,
                  "exclusive AC queue, explicit inputs and free space required")
            if a.action=="init":
                raw=encode(plan(ctx,attest(ctx,a)))
                a.root.mkdir(mode=0o700,parents=True,exist_ok=False)
                write(a.root/"plan.json",raw)
                print(digest(raw))
                return
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,Q["interrupted"])
            result=step(ctx,a)
        elif a.action=="seal":
            check(a.out is not None,"explicit export required")
            result=seal(ctx,a.root,a.pin,a.out)
        else:
            result=collect(a.root,a.pin,ctx)[-1]
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
    if a.action=="step" and result["failures"]: raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,IndexError,OSError,TypeError):
        raise SystemExit("Key-region input, registration or evidence rejected.") from None

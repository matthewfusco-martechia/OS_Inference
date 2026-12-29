"""Strict CPU replay for one Compound Synthetic RestoreService response."""
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent


def load(path, pin):
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed helper")
    return runpy.run_path(str(path))


F = load(HERE.parent/"ProjectRestoreFitCheck/study.py",
         "32f237f4c8e8d9438e65fe1bc8c6a0d58213c1b0aa2069dafec7604aca9992a0")
S = load(HERE/"stage.py","2de4f64b10a11859dcae5e9bbbdbae0f9d175e832e394be1ecd35552eaf607d0")
check,same,digest,encode,parse,bounded = (F[k] for k in ("check","same","digest","encode","parse","bounded"))
JOBS = ("fresh-a","fresh-b","fresh-edited-a","fresh-edited-b","fresh-chat","save",
        "stock","fit","stock-edited","fit-edited")
ROW,CEILING,RESERVE = 46080,2560<<20,2560*46080
SHAPES = {8192:(2048,6144,4096),32704:(2044,30660,16352)}
FIELDS = ("early","middle","late","private")
KEYS = {"a":"agent_a","b":"agent_b","seed":"baseline"}
SLOTS = {"a":0,"b":1,"chat":2,"seed":0,"replace-a":0}


def label(n,i):
    return f"{n}-service-{i:02}"


def sha(v):
    return type(v) is str and v!="0"*64 and re.fullmatch("[a-f0-9]{64}",v)


def compound(n,ctx):
    """Derive only prompt digests, scoring rubrics and existing-case identities for registration."""
    tok,idx = ctx
    _,cap,mid = SHAPES[n]
    cases = {name:idx[n,name] for name in ("baseline","edit_at","agent_a","agent_b")}
    for name,c in cases.items():
        check(c["name"]==name and c["project"]=="orchard" and c["project_tokens"]==cap
              and len(c["ids"])==n and c["sha256"]==digest(encode(c["ids"]))
              and tuple(c["field_names"])==FIELDS,"fixture")
    original = cases["baseline"]["ids"]
    changed = cases["edit_at"]["ids"]
    check([j for j,(a,b) in enumerate(zip(original,changed)) if a!=b]==[mid]
          and cases["agent_a"]["ids"]!=cases["agent_b"]["ids"],"fixture")
    out = {}
    for edit,public in enumerate((original,changed)):
        for role in ("a","b","seed"):
            if edit and role=="seed":
                continue
            case = cases[KEYS[role]]
            check(case["ids"][:cap]==original[:cap] and
                  (role=="seed" or case["ids"][cap]!=original[cap]),"fixture")
            ids = public[:cap]+case["ids"][cap:]
            observed = [tok.decode(ids[j:j+6]) for j in case["fact_offsets"]]
            declared = (cases["edit_at"] if edit else cases["baseline"])["expected"][:3]+case["expected"][3:]
            check(observed==declared and len(observed)==4 and case["session"]==
                  ("owner" if role=="seed" else KEYS[role]),"fixture")
            out[role+str(edit)] = dict(prompt_sha256=digest(encode(ids)),session=case["session"],
                                      field_names=list(FIELDS),expected=observed)
    for role in ("a","b"):
        a,b = out[role+"0"],out[role+"1"]
        check(a["prompt_sha256"]!=b["prompt_sha256"] and
              [j for j,(x,y) in enumerate(zip(a["expected"],b["expected"])) if x!=y]==[1],"fixture")
    out["chat"] = dict(prompt_sha256=digest(encode(cases["agent_a"]["ids"][:2048])))
    return out


def controls(n,ctx):
    base=F["ROOT"]/f"docs/prefill/project-cycle/evidence/v9-{n}"
    prior=parse(bounded(base/"project.json",F["V9"][n]))
    same(digest(encode(prior["files"])),prior["evidence_sha256"],"v9")
    stem=f"{n}-controls/results.jsonl"
    rows=bounded(base/stem,prior["files"][stem]).splitlines()
    refs={}
    for j,role in enumerate(("seed","a","b")):
        item=parse(rows[j])
        name=KEYS[role]
        c=ctx[1][n,name]
        check(item["case"]==name and item["route"]=="fresh" and item["prompt_sha256"]==c["sha256"]
              and item["audit"] is True and not item["cancelled"] and item["reused"]==0,"v9")
        score=F["verify"]["score"](ctx[0],item["ids"],c)
        same(score,prior["lengths"][str(n)]["fresh_quality"][name],"v9 score")
        refs[role]=item
    return refs


def pitch(rows):
    return (rows+511)//512*512*ROW


def expected(n,i):
    """Predicted native inputs and outputs, independently from the observed ledger."""
    width,cap,mid=SHAPES[n]
    hit=mid if i>=8 else cap
    mapping=pitch(hit if i in (7,9) else cap)
    agent,chat=pitch(n+64-hit),pitch(2048+256)
    calls=[]
    def call(work,length,limit,prefix=0,private=0,flight=0,shared=0,candidate=0):
        held=prefix+private+flight
        chunk=2048*ROW if work==1 else 0
        tail=pitch(length+limit-shared) if limit else 0
        extra=pitch(candidate)+max(tail,chunk)
        peak=held+extra
        total=peak+(0 if work==3 else RESERVE)
        calls.append(dict(work=work,accepted=total<=CEILING,ceiling_bytes=CEILING,chat_reserve_bytes=RESERVE,
                          held_prefix_bytes=prefix,held_private_bytes=private,in_flight_bytes=flight,
                          page_bytes=16384,prompt_tokens=length,output_limit=limit,
                          shared_rows=shared,candidate_rows=candidate,held_bytes=held,
                          candidate_bytes=pitch(candidate),chunk_bytes=chunk,tail_bytes=tail,
                          extra_bytes=extra,peak_bytes=peak,required_bytes=total))
    if i<4:
        call(0,n,64)
    elif i==4:
        call(3,2048,256)
    elif i==5:
        call(1,n,64,shared=cap,candidate=cap)
    else:
        call(2,n,0,candidate=hit if i==9 else cap)
        call(0,n,64,mapping,shared=hit)
        call(3,2048,256,mapping,flight=agent)
        call(0,n,64,mapping,private=agent+chat,shared=hit)
        if n==32704 and i==9:
            call(0,n,64,mapping,private=agent*2+chat,shared=hit)
        check(calls[1]["required_bytes"]==calls[2]["peak_bytes"],"ledger")
    check([j for j,x in enumerate(calls) if not x["accepted"]]==
          ([3] if n==32704 and i==8 else [4] if n==32704 and i==9 else []),"admissions")
    disk={}
    if i==5:
        disk=dict(archive_write_bytes=F["layout"](n,1)["archive_write_bytes"])
    elif i>=6:
        info=F["layout"](n,{6:4,7:5,8:2,9:3}[i])
        disk={k:v for k,v in info.items() if k.startswith(("fit_","archive_","restored_"))}
    roles=[("a","b","a","b","chat","seed")[i]] if i<6 else ["chat","a","b"]
    if i==9 and n==32704:
        roles.append("replace-a")
    return calls,disk,roles,min(n-1,hit+width) if i>=6 else 0


def clock(v):
    return type(v) is int and v>0


def response(n,i,pin,row,fixtures,ctx,refs,fresh):
    """Validate in order. 'fresh' holds only previously verified independent responses."""
    calls,disk,roles,boundary=expected(n,i)
    edit=i in (2,3,8,9)
    loaded=i>=6
    check(set(row)==set("schema size run action plan fit entry_offset_ns done_ns peak_mlx_bytes disk boundary admissions turns snapshots".split()),
          "reply")
    same({k:row[k] for k in ("schema","size","run","action","plan","fit","disk","boundary","admissions")},
         dict(schema=1,size=n,run=label(n,i),action=JOBS[i],plan=pin,fit=i in (7,9),
              disk=disk,boundary=boundary,admissions=calls),"ledger")
    check(clock(row["entry_offset_ns"]) and clock(row["done_ns"]) and clock(row["peak_mlx_bytes"])
          and row["peak_mlx_bytes"]<F["LIMIT"],"peak")
    turns=row["turns"]
    check(type(turns) is list and [r["role"] for r in turns]==roles,"reply")
    current={}
    snaps=[{}]
    scores={}
    failed=[]
    count=0
    for turn in turns:
        role=turn["role"]
        foreground=role=="chat"
        refused=role=="replace-a" or (n==32704 and i==8 and role=="b")
        key="chat" if foreground else ("a" if role=="replace-a" else role)+str(int(edit))
        fixture=fixtures[key]
        length,limit=(2048,256) if foreground else (n,64)
        start,end=turn["start_ns"],turn["end_ns"]
        ids=turn["ids"]
        check(clock(start) and clock(end) and start<end<row["done_ns"] and type(ids) is list,"clock")
        target=dict(role=role,slot=SLOTS[role],length=length,limit=limit,prompt_sha256=fixture["prompt_sha256"],
                    status="deferred" if refused else "served",ids=ids,start_ns=start,end_ns=end)
        if refused:
            check(ids==[],"reply")
            failed.append(role)
        else:
            first,last=turn["first_ns"],turn["last_ns"]
            check(clock(first) and clock(last) and start<first<last<end,"clock")
            check(len(ids)==limit and all(type(v) is int and 0<=v<151936 for v in ids),"reply")
            shared=calls[1]["shared_rows"] if loaded else calls[0]["shared_rows"]
            used=0 if foreground else shared
            public=calls[1]["held_prefix_bytes"] if loaded else calls[0]["candidate_bytes"]
            h=turn["usage"]["cache_sha256"]
            check(sha(h) and h not in (v[0] for v in current.values()),"active digest")
            current[str(SLOTS[role])]=(h,length+limit-1-used,pitch(length+limit-used))
            u=dict(cache_sha256=h,active_tokens=length+limit-1,reused=used if loaded else 0,
                   shared_tokens=shared,prefix_used=used,private_bytes=sum(v[1] for v in current.values())*ROW,
                   current_private_bytes=current[str(SLOTS[role])][1]*ROW,
                   allocated_bytes=public+sum(v[2] for v in current.values()))
            target.update(usage=u,first_ns=first,last_ns=last)
            anchor=(ids,h,fixture["prompt_sha256"])
            if loaded:
                same(anchor,fresh[key],"fresh parity")
            elif not edit and not foreground:
                same(anchor,tuple(refs[role][k] for k in ("ids","cache_sha256","prompt_sha256")),"v9 parity")
            count+=limit
            if foreground:
                full=ctx[0].decode(ids,skip_special_tokens=False)
                check(not any(x in full for x in F["work"]["SECRETS"].values()),"foreign marker")
            else:
                score=F["verify"]["score"](ctx[0],ids,fixture)
                check(not score["foreign_anywhere"],"foreign marker")
                scores[role]=score
        same(turn,target,"reply")
        if not (foreground and loaded):
            snaps.append({k:v[0] for k,v in current.items()})
    same(row["snapshots"],snaps,"branches")
    if loaded:
        t,a,b=turns[:3]
        check(a["start_ns"]<t["start_ns"]<t["end_ns"]<a["first_ns"] and a["end_ns"]<b["start_ns"],"clock")
        if len(turns)==4:
            check(b["end_ns"]<turns[3]["start_ns"],"clock")
    elif i<5:
        check(key not in fresh and all(h!=v[1] for v in fresh.values()),"duplicate control")
        fresh[key]=anchor
    return dict(scores=scores,forced_ids=count,served=len(roles)-len(failed),deferred=failed,
                max_accepted_bytes=max(q["required_bytes"] for q in calls if q["accepted"]),
                deferred_bytes=[q["required_bytes"] for q in calls if not q["accepted"]])

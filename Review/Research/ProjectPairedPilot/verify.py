"""Independent verdict on the 8K two-writer step. No admission or model access."""
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
import re
import json

ROOT=Path(__file__).resolve().parents[2]
DOCS=ROOT/"docs/prefill"
REGISTRY="1e438d3a722b9b707e934c26070b61fafb13ac11df966871e29b9c6a2c9cd0b6"
COMBINED="00413dc0cc4ed7deb2270a333a547b927ade98cdd8589f56d284423ec34aca58"
MODEL="19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
MANIFEST="87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
PROFILE="qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
KV_LIMIT=2560<<20
PROCESS_LIMIT=12<<30
LIMIT=22
N=8192
PEAKS=("peak_mlx_bytes","peak_footprint_bytes","peak_resident_bytes")
ROW=("slot","case","prompt_sha256","control_ids","control_ns","control_sha256",
     "ids","callback_ns","prepared_sha256","active_tokens","active_sha256","held_sha256")
CLOCKS=("start_ns","ready_ns","begin_ns","commit_ns","drain_ns","end_ns")
STATUS={
    "normal":("ok",3,3,0),
    "veto":("veto",0,0,1),
    "cancel":("cancelled",2,2,1),
    "revoke":("revoked",3,1,2),
}


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def canonical(x):
    return json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False)


def same(a,b,reason):
    check(canonical(a)==canonical(b),reason)


def fixed(path,pin):
    check(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<16<<20,"anchor path")
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==pin,"anchor identity")
    return json.loads(raw)


def stamp(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}",s) and s!="0"*64


@lru_cache(None)
def anchors():
    parent=DOCS/"project-cycle/evidence/stop-8192"
    index=fixed(parent/"registry.json",REGISTRY)
    combined=fixed(DOCS/"project-cycle2/evidence/c-smoke-8192-01/data/plan.json",COMBINED)
    check(combined["n"]==N and combined["checkpoint_sha256"]==MODEL,"control profile")
    refs=[]
    for slot,label in enumerate(("agent_a","agent_b")):
        f=f"{3+slot:02}.json"
        row,=fixed(parent/f,index["files"][f])["events"]
        ref=combined["original_controls"]["natural-"+label]
        check(row["case"]==label and row["slot"]==slot and row["forced"] is False,"wrong control slot")
        same(ref,{k:row[k] for k in ("active_tokens","cache_sha256","ids","prompt_sha256")},"control identity")
        check(len(ref["ids"])==28 and ref["ids"][-1]==151645 and
              not set(ref["ids"][:LIMIT+1])&{151643,151645},"nonterminal step required")
        refs.append((label,ref["prompt_sha256"],tuple(ref["ids"][:LIMIT+1])))
    a,b=refs
    check(a[1]!=b[1] and a[2][:21]==b[2][:21] and a[2][21:]==(23,18) and b[2][21:]==(17,22),
          "cannot distinguish slots")
    return tuple(refs)


def budget():
    row=40*8*2*(128//2+2*2*(128//64))
    # Each held writer gets a 2,560-row private bank. The public backing is shared exactly once.
    reserve=2560*row
    held=6144*row+2*reserve
    prepared=writers=2*reserve
    total=held+prepared+writers+reserve
    check(total<=KV_LIMIT and row==46080,"cache floor")
    return dict(held_bytes=held,prepared_bytes=prepared,writer_bytes=writers,
                reserve_bytes=reserve,required_bytes=total,scratch_bytes=2*11550720,
                retiring_bytes=0,credited_bytes=0)


def commands():
    return [["paired",f"pair-8192-{i:02}","serial" if i<2 else "pair",("ab","ba")[i%2],
             ("normal","normal","veto","cancel","revoke")[i//2]] for i in range(10)]


def times(ns):
    check(type(ns) is list and all(type(v) is int and 0<v<640_000_000_000 for v in ns)
          and all(x<y for x,y in zip(ns,ns[1:])),"callback or command order")


def review(i,e,first=None):
    """Index zero freezes active states. All other attempts must reproduce the appropriate state."""
    check(type(i) is int and 0<=i<10 and (first is None)==(i==0),"serial control required")
    _,run,arm,order,fault=commands()[i]
    status,staged,accepted,denied=STATUS[fault]
    count=2 if arm=="serial" else int(fault!="veto")
    fixed_fields=dict(schema=1,n=N,run=run,arm=arm,order=order,fault=fault,status=status,
                      profile=PROFILE,checkpoint_sha256=MODEL,manifest_sha256=MANIFEST,
                      memory=budget(),counts=dict(submitted=count,drained=count,discarded=int(fault=="veto"),
                      staged_mask=staged,accepted_mask=accepted,revoked_mask=denied,callbacks=2*LIMIT+accepted.bit_count(),
                      wrapped=720,returned=720,unmapped=480,published=0,retries=0))
    check(type(e) is dict and set(e)==set(fixed_fields)|set(PEAKS)|set(CLOCKS)|{"branches"},"event schema")
    same({k:e[k] for k in fixed_fields},fixed_fields,"identity, cancellation, custody or bytes")
    check(all(type(e[k]) is int and 0<e[k]<PROCESS_LIMIT for k in PEAKS),"process high water")
    check(type(e["commit_ns"]) is type(e["drain_ns"]) is list and
          len(e["commit_ns"])==len(e["drain_ns"])==count,"missing command or drain")
    check(type(e["branches"]) is list and len(e["branches"])==2,"both writers required")
    baselines=[]
    seeds=[]
    ends=[]
    prior=[]
    live=[]
    nxt=[]
    for slot,(label,pin,ids) in enumerate(anchors()):
        r=e["branches"][slot]
        delivered=bool((1<<slot)&accepted)
        n=LIMIT+int(delivered)
        check(type(r) is dict and set(r)==set(ROW),"branch schema")
        same([r["slot"],r["case"],r["prompt_sha256"],r["ids"],r["control_ids"],r["active_tokens"]],
             [slot,label,pin,ids[:n],ids[:LIMIT],N+n-1],"slot, input, output or active length")
        c=r["control_sha256"]
        a=r["active_sha256"]
        check(stamp(c) and stamp(a) and c==r["held_sha256"]==r["prepared_sha256"] and (a!=c)==delivered,
              "control, replacement or rejected state")
        if first is not None:
            check(c==first["control"][slot] and a==(first["final"][slot] if delivered else c),
                  "active bytes differ from serial")
        for k,nc in (("control_ns",LIMIT),("callback_ns",n)):
            check(type(r[k]) is list and len(r[k])==nc,"duplicate or missing callback")
        prior.extend(r["control_ns"])
        live.extend(r["callback_ns"][:LIMIT])
        nxt.extend(r["callback_ns"][LIMIT:])
        baselines.append(c)
        seeds.append(ids[LIMIT-1])
        ends.append(a)
    check(len(set(baselines))==2 and len(set(ends))==2 and
          (not i and len(set(baselines+ends))==4 or i>0),"distinct owner states")
    ordered=[e["start_ns"],e["ready_ns"],*prior,*live,e["begin_ns"]]
    for commit,drain in zip(e["commit_ns"],e["drain_ns"],strict=True):
        ordered.extend((commit,drain))
    times(ordered+[*nxt,e["end_ns"]])
    return dict(index=i,run=run,arm=arm,order=order,fault=fault,status=status,
                control=baselines,final=ends,seeds=seeds,received_mask=accepted,
                callbacks=e["counts"]["callbacks"],command_count=count,
                final_ids=[b["ids"][LIMIT:] for b in e["branches"]],
                drain_ns=[y-x for x,y in zip(e["commit_ns"],e["drain_ns"],strict=True)],
                step_ns=e["end_ns"]-e["begin_ns"],**{k:e[k] for k in PEAKS})

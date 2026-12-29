"""Raw event checks after replaying a sealed parent. No collector, permits or launch."""
from pathlib import Path
import runpy

S=runpy.run_path(str(Path(__file__).resolve().with_name("stage.py")))
V,C=S["V"],S["C"]
need,same=V["check"],V["same"]
PEAKS=V["PEAKS"]
CLOCKS=V["CLOCKS"]+("pending_ns","audited_ns")
ROW=V["ROW"]+("intermediate_sha256","preserved_sha256")
DEFAULT_STATUS=("ok","ok","ok","ok","veto","cancelled")


def commands():
    return [["handoff","handoff-8192-%02d"%i,arm,order,fault]
            for i,(arm,order,fault) in enumerate((
                ("copy","ab","normal"),("copy","ba","normal"),
                ("move","ab","normal"),("move","ba","normal"),
                ("move","ab","veto"),("move","ba","cancel")))]


def budget(arm):
    need(arm in ("copy","move"),"arm")
    b=V["budget"]()
    bank=2560*46080
    if arm=="copy":
        b["writer_bytes"]+=bank
        b["required_bytes"]+=bank
    b["scratch_bytes"]+=11_550_720
    need(b["required_bytes"]==sum(b[k] for k in ("held_bytes","prepared_bytes","writer_bytes","reserve_bytes"))
         and b["required_bytes"]<=V["KV_LIMIT"],"KV overlap")
    return b


def review(i,e,parent,first=None):
    """parent = stage.replay_parent(...). first = this function's row 00 result."""
    need(type(i) is int and i in range(6) and (first is None)==(i==0) and
         parent["complete"] is True and V["stamp"](parent["pin"]) and
         V["stamp"](parent["stamp"]),"complete parent and ordered control required")
    base,prior=parent["control"],parent["intermediate"]
    need(len(base)==len(prior)==2 and len(set(base+prior))==4 and
         all(V["stamp"](h) for h in base+prior),"missing states")
    _,run,arm,order,fault=commands()[i]
    n=int(fault=="normal")
    commands_sent=1+int(fault!="veto")
    extra=240 if arm=="copy" else 0
    counts=dict(submitted=commands_sent,drained=commands_sent,discarded=2-commands_sent,
                staged_mask=3,accepted_mask=3,single_staged=n,single_accepted=n,
                revoked_mask=1-n,pending_at_handoff=2,callbacks=46+n,wrapped=1200,returned=1200,
                unmapped=480+extra,moved=240-extra,copied=extra,published=0,retries=0)
    fixed=dict(schema=1,n=8192,run=run,arm=arm,order=order,fault=fault,status=DEFAULT_STATUS[i],
               profile=V["PROFILE"],checkpoint_sha256=V["MODEL"],manifest_sha256=V["MANIFEST"],
               memory=budget(arm),counts=counts)
    need(type(e) is dict and set(e)==set(fixed)|set(CLOCKS)|set(PEAKS)|{"branches"},"schema")
    same({k:e[k] for k in fixed},fixed,"command, custody or lifetime")
    need(all(type(e[k]) is int and 0<e[k]<V["PROCESS_LIMIT"] for k in PEAKS),"watermark")
    need(all(type(e[k]) is list and len(e[k])==commands_sent for k in ("commit_ns","drain_ns"))
         and type(e["branches"]) is list and len(e["branches"])==2,"wrong count")
    if i:
        need(type(first) is dict and first["index"]==0 and first["parent"]==parent and
             first["arm"]=="copy" and first["order"]=="ab" and V["stamp"](first["a24"]),
             "wrong fresh copy anchor")
    controls=[]; prepared=[]; delivered=[]
    refs=S["references"]()
    for s,(label,prompt,ids) in enumerate(V["anchors"]()):
        r=e["branches"][s]
        count=23+(n if s==0 else 0)
        need(type(r) is dict and set(r)==set(ROW),"branch schema")
        same([r["slot"],r["case"],r["prompt_sha256"],r["control_ids"],r["ids"],r["active_tokens"]],
             [s,label,prompt,ids[:22],refs[s][:count],8191+count],"visible callback or count")
        same([r[k] for k in ("control_sha256","held_sha256","prepared_sha256",
                             "intermediate_sha256","preserved_sha256")],
             [base[s]]*3+[prior[s]]*2,"prior state or stalled bytes changed")
        h=r["active_sha256"]
        if s or not n:
            need(h==prior[s],"B changed or denied extra row credited")
        else:
            need(V["stamp"](h) and h not in base+prior and (not i or h==first["a24"]),"copy parity")
        need(type(r["callback_ns"]) is type(r["control_ns"]) is list and
             len(r["control_ns"])==22 and len(r["callback_ns"])==count,"callback count")
        controls.extend(r["control_ns"])
        prepared.extend(r["callback_ns"][:22])
        delivered.append(r["callback_ns"][22:])
    ordered=[e["start_ns"],e["ready_ns"],*controls,*prepared,e["begin_ns"],e["commit_ns"][0],
             e["drain_ns"][0],delivered[0][0],e["pending_ns"]]
    if commands_sent==2:
        ordered.extend((e["commit_ns"][1],e["drain_ns"][1]))
    ordered.extend((e["audited_ns"],*delivered[0][1:],delivered[1][0],e["end_ns"]))
    V["times"](ordered)
    return dict(index=i,run=run,parent=parent,arm=arm,order=order,fault=fault,status=DEFAULT_STATUS[i],
                a24=e["branches"][0]["active_sha256"] if n else None,
                callbacks=counts["callbacks"],command_count=commands_sent,
                controls=44,kv=budget(arm)["required_bytes"],published=False,
                timing_eligible=False,dispatch=False,**{k:e[k] for k in PEAKS})


def panel(events,parent):
    need(type(events) is list and len(events)==6,"incomplete comparison")
    rows=[]
    for i,e in enumerate(events):
        rows.append(review(i,e,parent,rows[0] if rows else None))
    need(sum(r["callbacks"] for r in rows)==280 and sum(r["command_count"] for r in rows)==11,
         "incomplete handoff")
    return dict(rows=rows,controls=264,callbacks=280,submitted=11,drained=11,
                published=False,dispatch=False,timing_eligible=False,release=False)

"""Model-free exercise of the four checkpoints. No receiver for live records."""
from pathlib import Path
import json
import runpy

stage=runpy.run_path(str(Path(__file__).resolve().with_name("stage.py")))
src=stage["PARENT"]
stage["pinned"](src/"review.py","8722b3117c54f2da29e5c9aaf31566dc83825483af952aba30df8f4aad78849e")
stage["pinned"](src/"counterexamples.py","ef544ccb7dd84a8abab68b54222d1117a710627551e3a8115eee612fe504b9b2")
f=runpy.run_path(str(src/"counterexamples.py"))
m=f["m"]
require=m["need"]
uint=m["uint"]
bits=m["BIT"]
MiB=f["M"]
T=m["TICKET"]
# 32 MiB restore scratch + 64 MiB of A still held + 32 MiB child scratch.
# Extra one MiB of unrelated KV is present in every call.
CROSS=f["RESUME_ROUTE"]-129*MiB


def charge(row,kind):
    return next(c for c in row["bounds"]["charges"] if c["kind"]==bits[kind])


def example(case="retained",resume=32*MiB):
    require(case in ("retained","child-cancel","a-cancel","stale","denied"),"case")
    spec,panel=f["panel"](extra=MiB,resume=resume)
    restore,a,chat,again=rows=panel[:4]
    for row in rows[1:]:
        row["bounds"]["charges"].append(dict(id=51,kind=bits["other"],bytes=32*MiB))
    charge(chat,"paused")["id"]=52
    for ident,amount in [(52,64),(53,32)]:
        again["bounds"]["charges"].append(dict(id=ident,kind=bits["other"],bytes=amount*MiB))
    journal=dict(delivered=1,completion=1250,childCancelled=False,ticketCommitted=True,
                 callbackCount=256,aCommitted=False,ended=1400,terminal="quoted")
    if case=="denied":
        rows=rows[:2]
        journal.update(completion=1110,ticketCommitted=False,callbackCount=0,terminal="denied")
    elif case in ("a-cancel","stale"):
        rows=rows[:3]
        journal["terminal"]="cancelled" if case=="a-cancel" else "stale"
    elif case=="child-cancel":
        journal.update(callbackCount=4,childCancelled=True,ticketCommitted=False)
        # The child did not publish. Retain its full charge under the same
        # canonical ID. No physical backing or success is inferred.
        gone=again["owners"].pop("chat")
        again["ownedBytes"]-=sum(plane[-1] for plane in gone["planes"])
        for part in ("live","bounds"):
            again[part]["input"].update(held_private_bytes=0,other_kv=MiB+T)
        charge(again,"private")["kind"]=bits["other_kv"]
        again["bounds"]["verifiedZero"] |= bits["private"]
    if len(rows)==4 and resume>=CROSS:
        journal["terminal"]="deficitTotal"
    return spec,rows,journal


def exercise(spec,rows,journal):
    """Verify fixture structure and independently price the terminal quote."""
    require(spec["source"]==m["SOURCE"] and 0<uint(spec["ceiling"])<=m["PROCESS"],"profile")
    require(type(rows) is list and 2<=len(rows)<=4,"missing checkpoints")
    m["fields"](journal,"delivered","completion","childCancelled","ticketCommitted","callbackCount",
                "aCommitted","ended","terminal")
    require(journal["aCommitted"] is False and uint(journal["delivered"])==1,"publication")
    cancelled=journal["childCancelled"]
    published=journal["ticketCommitted"]
    require(type(cancelled) is bool and type(published) is bool,"child status")
    reply=uint(journal["completion"],True)
    ended=uint(journal["ended"],True)
    observed=uint(journal["callbackCount"])
    terminal=journal["terminal"]
    if len(rows)==2:
        require(not published and not cancelled and not observed and terminal=="denied","denial")
    elif len(rows)==3:
        require(published and observed==256 and not cancelled and terminal in ("cancelled","stale"),"aborted A")
    else:
        require((published and not cancelled and observed==256) or
                (not published and cancelled and observed==4),"wrong child")
    held,backing={},{}
    clock=ledger=peak=0
    total=[]
    for i,row in enumerate(rows):
        live,b=row["live"],row["bounds"]
        require(row["phase"]==m["PHASES"][i],"phase order")
        now=uint(live["nowNs"],True)
        epoch=uint(live["key"]["ledger"],True)
        require(ledger<epoch and max(clock,reply if i==3 else 0)<uint(b["issuedNs"])<=now
                <uint(b["expiresNs"]) and now<ended and (i==3 or now<reply<ended),"stale")
        ledger,clock=epoch,now
        key=dict(spec["identity"],ledger=ledger,request=spec["requests"]["a" if i==3 else row["phase"]])
        q,kv,_=m["geometry"](spec,i,MiB)
        if i==3 and cancelled:
            q.update(held_private_bytes=0,other_kv=MiB+T)
        for part in (live,b):
            m["named_numbers"](part["key"],key,"wrong key")
            m["named_numbers"](part["input"],q,"wrong debit")
            require(uint(part["ceiling"])==spec["ceiling"],"ceiling")
        m["named_numbers"](live["observed"],kv,"double or missing debit")
        require(uint(live["accepted"])==1 and kv["required_bytes"]<=m["LIMIT"],"unexpected KV refusal")
        # Map + A remain backed on cancellation. Reuse the frozen owner
        # validator's pre-child inventory for that case, never invent a chat.
        owner_i=2 if i==3 and cancelled else i
        amount=m["geometry"](spec,i,0)[2]
        n=m["owners"](row["owners"],spec,owner_i,amount,backing,held)
        require(n==uint(row["ownedBytes"]),"backing sum")
        charges={}
        seen=0
        for c in b["charges"]:
            ident,kind,value=(uint(c[k],True) for k in ("id","kind","bytes"))
            require(ident not in charges and ident not in backing and kind in bits.values(),"alias")
            charges[ident]=(kind,value)
            seen|=kind
        require(uint(b["verifiedZero"])==(4095^seen) and len(charges)<=64,"unproved category")
        # Fixed fixture IDs. The A work becomes PAUSED, then carried
        # OTHER. All spent claims cross phases once. Only ROUTE is new.
        expected={41:(1,9216*MiB),42:(2,256*MiB),43:(4,64*MiB),44:(16,128*MiB),
                  46:(512,MiB),26:(1024,T),21:(64 if i else 2048,m["MAP"])}
        if i:
            expected.update({51:(4,32*MiB),22:(256 if i==2 else 2048,f["TIGHT"])})
        if i>=2:
            expected.update({52:(8 if i==2 else 4,64*MiB),
                             23:(2048 if i==2 else 512 if cancelled else 128,T)})
        if i==3:
            expected[53]=(4,32*MiB)
        route=charges.get(51+i,(0,0))[1]
        require(route>0 and (i==3 or route==32*MiB),"missing scratch")
        expected[51+i]=(32,route)
        require(charges==expected,"lost reservation or scratch")
        footprint=uint(row["footprintBytes"],True)
        high=uint(row["highWaterBytes"],True)
        unspent=T+128*MiB+route+(0 if i==3 else kv["extra_bytes"])
        due=m["add"](*(value for kind,value in charges.values()))
        require(peak<=high<=spec["ceiling"] and footprint<=min(high,due-unspent),"uncovered footprint")
        peak=high
        total.append(due)
        if i==3:
            require(terminal==("deficitTotal" if due>spec["ceiling"] else "quoted"),"false disposition")
        else:
            require(due<=spec["ceiling"],"invalid continuation")
    return dict(terminal=terminal,total_bytes=total,ticket_committed=published,callbacks=observed,
                resumed=False,run=False,release_credit=0,synthetic=True)


if __name__=="__main__":
    print(json.dumps({k:exercise(*example(k)) for k in
          ("retained","child-cancel","a-cancel","stale","denied")} |
          {"one-byte":exercise(*example(resume=CROSS))},sort_keys=True,indent=2))

"""Synthetic bounds and fake opaque allocation IDs. No measured system data."""
from pathlib import Path
import json
import runpy

HERE=Path(__file__).resolve().parent
m=runpy.run_path(str(HERE/"review.py"))
M=1<<20
MAP,CHAT,TIGHT,STOCK=(760*M,245*M//2,3075*M//4,1575*M//2)
CAP=2560*M
PROTECTED=128*M
COMMON=(9216+256+64)*M + PROTECTED
RESUME_ROUTE=12*1024*M-COMMON-MAP-TIGHT-2*CHAT
ROOM=CAP-MAP-2*TIGHT-2*CHAT


def panel(a=16448,b=16448,extra=0,**scratch):
    """Make a complete fictional sequence ending at the first modeled refusal."""
    spec=dict(source=m["SOURCE"],identity=dict(device=1,reader=2,profile=3,lease=4,generation=5,route=6),
              requests=dict(restore=7,a=8,chat=9,b=10,replace=11),
              reservations=dict(map=21,a=22,chat=23,b=24,replace=25,future=26),
              ceiling=12*1024*M-1,a=a,b=b,minimumForeground=PROTECTED)
    rows=[]
    sizes={"map":MAP,"a":TIGHT if a==16448 else STOCK,"chat":CHAT,
           "b":TIGHT if b==16448 else STOCK}
    sizes["replace"]=sizes["a"]
    A,B=sizes["a"],sizes["b"]
    for i,phase in enumerate(("restore","a","chat","resume","b","replace")):
        role="a" if phase=="resume" else "map" if not i else phase
        key=dict(spec["identity"],ledger=501+i,request=spec["requests"]["a" if i==3 else phase])
        route=scratch.get(phase+"_scratch" if phase in ("a","b") else phase,32*M)
        charges=[]
        def add(kind,ident,size):
            if size:
                charges.append(dict(kind=m["BIT"][kind],id=ident,bytes=size))
        add("model",41,9216*M)
        add("fixed",42,256*M)
        add("other",43,64*M)
        add("foreground",44,PROTECTED)
        add("route",51+i,route)
        add("paused",45,64*M if i==2 else 0)
        add("other_kv",46,extra)
        add("future_kv",26,CHAT)
        add("incoming",spec["reservations"][role],sizes[role])
        if i:
            add("prefix",21,MAP)
        if i==2:
            add("flight",22,A)
        if i>=3:
            add("private",23,CHAT)
        if i>=4:
            add("private",22,A)
        if i==5:
            add("private",24,B)
        zero=sum(bit for bit in m["BIT"].values() if not any(c["kind"]==bit for c in charges))
        private=(0,0,0,CHAT,A+CHAT,A+B+CHAT)[i]
        q=dict(ceiling_bytes=CAP,chat_reserve_bytes=CHAT,held_prefix_bytes=MAP if i else 0,
               held_private_bytes=private,in_flight_bytes=A if i==2 else 0,page_bytes=16384,
               prompt_tokens=2048 if i==2 else 32704,output_limit=(0,64,256,64,64,64)[i],
               shared_rows=(0,16352,0,16352,16352,16352)[i],candidate_rows=0 if i else 16352,
               edited_pitch=(0,a,2560,a,b,a)[i],other_kv=extra,work=(2,0,3,0,0,0)[i])
        held=(0,MAP,MAP+A,MAP+CHAT,MAP+A+CHAT,MAP+A+B+CHAT)[i]+extra
        inc=sizes[role]
        req=held+inc+CHAT
        obs=dict(held_bytes=held,candidate_bytes=0 if i else MAP,chunk_bytes=0,
                 tail_bytes=inc if i else 0,extra_bytes=inc,peak_bytes=held+inc,required_bytes=req)
        live=dict(key=key,nowNs=1000+100*i,ceiling=spec["ceiling"],input=q,observed=obs,
                  accepted=int(req<=CAP))
        bound=dict(key=key.copy(),issuedNs=live["nowNs"]-2,expiresNs=live["nowNs"]+2,
                   ceiling=live["ceiling"],input=q.copy(),verifiedZero=zero,charges=charges)
        owners={}
        if i:
            owners["map"]=dict(reservation=21,active=16352,pitch=16384,planes=[[800,MAP,MAP,MAP]])
        for at,name,pitch,ident in ((2,"a",a,22),(3,"chat",2560,23),(5,"b",b,24)):
            if i<at: continue
            planes=[]
            for j in range(240):
                raw=(512,64,64,512,32,32)[j%6]*pitch
                rounded=(raw+16383)&~16383
                planes.append([ident*1000+j,raw,rounded,rounded+16384*(j%2)])
            owners[name]=dict(reservation=ident,pitch=pitch,planes=planes,
                              active=2303 if name=="chat" else 2044 if i<4 else 16415)
        physical=sum(v[3] for o in owners.values() for v in o["planes"])
        rows.append(dict(phase=phase,live=live,bounds=bound,owners=owners,
                         ownedBytes=physical,footprintBytes=9200*M+physical,highWaterBytes=11700*M))
        if req>CAP or req+COMMON+(64*M if i==2 else 0)+route>live["ceiling"]:
            break
    return spec,rows


def examples():
    out={}
    for name,opts in (("compact",{}),("stock_a",dict(a=16896)),("stock_b",dict(b=16896)),
                      ("exact",dict(extra=ROOM)),("plus_one",dict(extra=ROOM+1)),
                      ("chat_protection",dict(chat=RESUME_ROUTE-64*M)),
                      ("resume_only",dict(a_scratch=RESUME_ROUTE,resume=RESUME_ROUTE))):
        doc=m["review"](*panel(**opts))
        last=doc["checks"][-1]
        out[name]=dict(status=doc["status"],phase=doc["phase"],reason=last["deficit"],
                       terminal_kv=last["kv"],terminal_total=last["total"],live=False,
                       phases=len(doc["checks"]),b_kv=next((row["kv"] for row in doc["checks"]
                                                            if row["phase"]=="b"),None))
    return out


if __name__=="__main__":
    print(json.dumps(examples(),indent=2,sort_keys=True))

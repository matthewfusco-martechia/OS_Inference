"""Offline edited-tail shadow comparator for one five-request sequence and one resume.
No I/O, admission token, live evidence, numeric execution permission or release credit.
"""
from collections import Counter

SOURCE = "98b7244657cc8eb55d8b408d456ba6fe2359cb4f6da7ee13b8e2ce15b6fbece9"
PAGE, LIMIT, PROCESS, MAX = 16384, 2560 << 20, (12 << 30)-1, (1 << 64)-1
MAP, TICKET = 760 << 20, 128450560
AGENTS = (16448,16896)
PHASES = ("restore","a","chat","resume","b","replace")
KINDS = ("model","fixed","other","paused","foreground","route","prefix","private",
         "flight","other_kv","future_kv","incoming")
BIT = {k:1 << i for i,k in enumerate(KINDS)}
IDENTITY = ("device","reader","profile","lease","generation","route")
ROLES = ("map","a","chat","b","replace","future")
# Holds on entry. RESUME keeps the original A reservation (as incoming)
# and its already observed backing. Neither is a second bank.
HELD = ((),(),(),("chat",),("a","chat"),("a","chat","b"))
BACKED = ((),("map",),("map","a"),("map","a","chat"),
          ("map","a","chat"),("map","a","chat","b"))
INCOMING = ("map","a","chat","a","b","replace")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def uint(n, positive=False):
    need(type(n) is int and int(positive) <= n <= MAX,"invalid unsigned integer")
    return n


def add(*values):
    return uint(sum(uint(n) for n in values))


def fields(obj,*names):
    need(type(obj) is dict and set(obj)==set(names),"missing or unknown field")
    return obj


def named_numbers(obj,expected,label):
    fields(obj,*expected)
    need(all(uint(obj[k])==v for k,v in expected.items()),label)


def plane(pitch,i):
    width = (64,8,8,64,4,4)[i%6]
    n=8*pitch*width
    return n, (n+PAGE-1)//PAGE*PAGE


def bank(pitch):
    need(uint(pitch) in (*AGENTS,2560),"private pitch")
    return sum(plane(pitch,i)[1]+PAGE for i in range(240))


def geometry(spec,i,other):
    """Exact edited-tail planner inputs and outputs. Scope is fixed to this test."""
    pitch={"map":0,"a":spec["a"],"b":spec["b"],"chat":2560,"replace":spec["a"]}
    amounts={k:bank(p) if p else MAP for k,p in pitch.items()}
    incoming=INCOMING[i]
    prefix=MAP if i else 0
    held=sum(amounts[k] for k in HELD[i])
    flight=amounts['a'] if i==2 else 0
    q=dict(ceiling_bytes=LIMIT,chat_reserve_bytes=TICKET,held_prefix_bytes=prefix,
           held_private_bytes=held,in_flight_bytes=flight,page_bytes=PAGE,
           prompt_tokens=2048 if i==2 else 32704,output_limit=0 if not i else 256 if i==2 else 64,
           shared_rows=0 if i in (0,2) else 16352,candidate_rows=0 if i else 16352,
           edited_pitch=pitch[incoming],other_kv=uint(other),work=2 if not i else 3 if i==2 else 0)
    base=add(prefix,held,flight,other)
    extra=amounts[incoming]
    kv=dict(held_bytes=base,candidate_bytes=MAP if not i else 0,chunk_bytes=0,
            tail_bytes=extra if i else 0,extra_bytes=extra,peak_bytes=add(base,extra),
            required_bytes=add(base,extra,TICKET))
    return q,kv,amounts


def charges(bounds,spec,i,q,amounts,used,stable):
    """Match every KV reservation to exactly one charge, then sum only non-KV."""
    entries=bounds["charges"]
    need(type(entries) is list and 1<=len(entries)<=64,"charge count")
    now=set()
    seen=0
    got=Counter()
    totals=Counter()
    permanent={}
    unreleased={}
    for c in entries:
        fields(c,"id","kind","bytes")
        ident=uint(c["id"],True)
        bit=uint(c["kind"],True)
        need(bit in BIT.values() and ident not in now,"duplicate charge or ambiguous class")
        now.add(ident)
        kind=KINDS[bit.bit_length()-1]
        value=uint(c["bytes"],True)
        if kind in ("model","foreground"):
            permanent[ident]=(kind,value)
        if kind in ("fixed","other","other_kv"):
            unreleased[ident]=value
        family=kind
        if kind in ("prefix","private","flight","incoming","future_kv"):
            family="kv"
            got[kind,ident,value]+=1
        else:
            need(ident not in spec["reservations"].values(),"borrowed KV charge")
        # One backing cannot silently change class across checkpoints.
        need(used.setdefault(ident,family)==family,"recycled identity")
        totals[kind]=add(totals[kind],value)
        seen|=bit
    zero=uint(bounds["verifiedZero"])
    need((zero & seen)==0 and (zero | seen)==(1<<len(KINDS))-1,"incomplete charge coverage")
    need(all(totals[k] for k in ("model","fixed","foreground","route")) and
         bool(totals["paused"])==(i==2),"missing protected or paused scratch")
    ids=spec["reservations"]
    expected=Counter({("future_kv",ids["future"],TICKET):1,
                      ("incoming",ids[INCOMING[i]],amounts[INCOMING[i]]):1})
    for k in HELD[i]:
        expected["private",ids[k],amounts[k]]+=1
    if i:
        expected["prefix",ids["map"],MAP]+=1
    if i==2:
        expected["flight",ids["a"],amounts["a"]]+=1
    need(got==expected and totals["other_kv"]==q["other_kv"],"KV charges or owner phase")
    need(totals["foreground"]>=spec["minimumForeground"],"foreground scratch below floor")
    need(stable.setdefault("held",permanent)==permanent,"changed model or protected scratch")
    # There is no retirement witness in this test. Carried charges may grow
    # or new backing may appear, but no existing charge receives release credit.
    need(all(unreleased.get(k,0)>=v for k,v in stable.get("carried",{}).items()),"unsupported release")
    stable["carried"]=unreleased
    # All calls are observed before this request takes its additional route scratch.
    # A's resumed writer is the previously backed bank, never a second allocation.
    unspent=add(TICKET,totals["foreground"],totals["route"],0 if i==3 else totals["incoming"])
    return add(*(totals[k] for k in KINDS[:6])),unspent


def owners(samples,spec,i,amounts,used,held):
    """Check current storage against a precharged bound. No credit for headroom."""
    fields(samples,*BACKED[i])
    measured=0
    for role in BACKED[i]:
        record=fields(samples[role],"reservation","active","pitch","planes")
        pitch={"map":16384,"a":spec["a"],"b":spec["b"],"chat":2560}[role]
        rows={"map":16352,"a":2044 if i in (2,3) else 16415,"b":16415,"chat":2303}[role]
        need(uint(record["reservation"])==spec["reservations"][role] and
             uint(record["active"])==rows and uint(record["pitch"])==pitch,"wrong live owner")
        planes=record["planes"]
        need(type(planes) is list and len(planes)==(1 if role=="map" else 240),"incomplete inventory")
        actual=0
        for j,p in enumerate(planes):
            need(type(p) is list and len(p)==4,"plane receipt")
            identifier,logical,wrap,owned=(uint(v,True) for v in p)
            raw,aligned=(MAP,MAP) if role=="map" else plane(pitch,j)
            need((logical,wrap)==(raw,aligned) and
                 (owned==aligned or (role!="map" and owned==aligned+PAGE)), "bad backing extent")
            location=(role,j)
            need(identifier not in spec["reservations"].values() and
                 used.setdefault(identifier,location)==location,"aliased backing")
            # A donor swap needs independent retirement evidence unavailable here.
            need(held.setdefault(location,(identifier,owned))==(identifier,owned),"lost or replaced owner")
            actual=add(actual,owned)
        need(actual<=amounts[role],"owner exceeds reservation")
        measured=add(measured,actual)
    return measured


def review(spec,rows):
    """Compare source-pinned observations. Return no permission, even for consistent data."""
    fields(spec,"source","identity","requests","reservations","a","b","ceiling","minimumForeground")
    need(spec["source"]==SOURCE,"source profile")
    identity=fields(spec["identity"],*IDENTITY)
    for group in (identity,fields(spec["requests"],"restore","a","chat","b","replace"),
                  fields(spec["reservations"],*ROLES)):
        for v in group.values():
            uint(v,True)
        if group is not identity:
            need(len(set(group.values()))==len(group),"repeated identity")
    need(uint(spec["a"]) in AGENTS and uint(spec["b"]) in AGENTS,"agent pitch")
    ceiling=uint(spec["ceiling"],True)
    need(ceiling<=PROCESS and uint(spec["minimumForeground"],True)>0,"unsupported bounds")
    need(type(rows) is list and 0<len(rows)<=len(PHASES),"panel length")
    used,held,stable,results={},{},{},[]
    last_clock=last_ledger=prior_high=0
    for i,row in enumerate(rows):
        fields(row,"phase","live","bounds","owners","ownedBytes","footprintBytes","highWaterBytes")
        need(row["phase"]==PHASES[i],"checkpoint order")
        live=fields(row["live"],"key","nowNs","ceiling","input","observed","accepted")
        b=fields(row["bounds"],"key","issuedNs","expiresNs","ceiling","input","charges","verifiedZero")
        fields(live["key"],*IDENTITY,"ledger","request")
        fields(live["input"],*geometry(spec,i,0)[0])
        ledger=uint(live["key"]["ledger"],True)
        clock=uint(live["nowNs"],True)
        need(ledger>last_ledger and clock>last_clock and
             last_clock<uint(b["issuedNs"],True)<=clock<uint(b["expiresNs"],True),"stale snapshot")
        last_clock,last_ledger=clock,ledger
        request=spec["requests"]["a" if i==3 else PHASES[i]]
        expected=dict(identity,ledger=ledger,request=request)
        q,kv,amounts=geometry(spec,i,live["input"]["other_kv"])
        for part in (live,b):
            named_numbers(part["key"],expected,"grant mismatch")
            need(uint(part["ceiling"])==ceiling,"different ceiling")
            named_numbers(part["input"],q,"request mismatch")
        named_numbers(live["observed"],kv,"native debit mismatch")
        fits=kv["required_bytes"]<=LIMIT
        need(uint(live["accepted"])==int(fits),"wrong native answer")
        nonkv,unspent=charges(b,spec,i,q,amounts,used,stable)
        required=add(kv["required_bytes"],nonkv)
        measured=owners(row["owners"],spec,i,amounts,used,held)
        need(measured==uint(row["ownedBytes"]),"measured ownership mismatch")
        current=uint(row["footprintBytes"],True)
        high=uint(row["highWaterBytes"],True)
        need(current<=high and high>=prior_high and high<=ceiling and current<=required-unspent,
             "uncovered footprint")
        prior_high=high
        reason="kv" if not fits else "total" if required>ceiling else None
        results.append(dict(phase=PHASES[i],kv=kv["required_bytes"],nonkv=nonkv,total=required,
                            unspent=unspent,measuredBacking=measured,footprint=current,highWater=high,deficit=reason))
        if reason is not None:
            need(i==len(rows)-1,"work after insufficient budget")
            return dict(status="expected-replacement-refusal" if i==5 else "defer",
                        phase=PHASES[i],checks=results,live=False,run=False,releaseCredit=0)
    raise ValueError("unobserved or missing terminal checkpoint")

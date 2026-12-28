"""Immutable workloads and independent cache accounting for the joint candidate."""
from math import ceil
from pathlib import Path
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE.parent/"ProjectStopCheck/stop.py"))
check, encode, digest, pitch = (S[k] for k in ("check","encode","digest","pitch"))
LIMIT, RESERVE, ROW = (S[k] for k in ("LIMIT","RESERVE","ROW"))
CAP = S["H"]["CAP"]
A, B, T = S["NAMES"]
U, W, E, L = "unrelated", "changed_width", "edit_before", "chat_long"
NAMES = (A, B, T, U, W, E, L)
B_REASON = {B:"shared", U:"project", W:"width", E:"edited"}
ALL_MODES = ("00", "11", "10", "01")
PROFILES = ("smoke", "screen", "safety", "short-read", "short-decode", "long-read", "long-decode")
NAT, FOR = "natural", "forced"


def inputs(ctx,n):
    S["cases"](ctx,n)
    data = {c["name"]: c for c in ctx[2]["cases"] if c["size"] == n and c["name"] in NAMES}
    check(set(data)==set(NAMES)-{L}, "different fixture inventory")
    arrays = {k:ctx[0]["parse"](ctx[3][v["path"]]) for k,v in data.items()}
    cap = CAP[n]
    for name in B_REASON:
        a, x = data[A], data[name]
        actual = ("project" if a["project"] != x["project"] else
                  "width" if a["width"] != x["width"] else
                  "edited" if arrays[A][:cap] != arrays[name][:cap] else "shared")
        check(actual == B_REASON[name] and arrays[A] != arrays[name], "grant classification")
    short = arrays[T]
    q, r = divmod(1024-len(short),32)
    check(q > 0 and r == 0,"long prompt layout")
    tokens = short[:32] + short[32:64]*q + short[32:]
    data[L] = dict(data[T], name=L, length=len(tokens), width=1023, sha256=digest(encode(tokens)),
                   fact_offsets=[x+32*q for x in data[T]["fact_offsets"]])
    check(len(tokens)==1024 and tokens[-64:]==short[-64:], "private suffix")
    return data


def commands(n,profile):
    check(n in CAP and profile in PROFILES,"unknown comparison")
    rows = []
    def add(policy=NAT, flags="00", trigger="alone", names=()):
        label = f"{n}-{profile}-{len(rows):03}"
        rows.append(["combined", label, policy, *flags, trigger, *names])

    def loaded(flags="11",trigger="read-250",b=B,t=T,policy=NAT):
        add(policy,flags,trigger,(A,b,t))

    def controls(names):
        for policy in (FOR,NAT):
            for name in names:
                add(policy,names=(name,))

    if profile=="smoke":
        controls((A,B,T))
        loaded("11", policy=FOR)
        loaded("11", "decode-8", policy=FOR)
        loaded("11", "contract")
        for flags in ALL_MODES:
            loaded(flags)
        loaded("11", "decode-8")
    elif profile=="screen":
        controls((A,B,T,U,L))
        # Balance the order of the switches and of the two project types.
        for turn,(trigger,t) in enumerate((("read-250",T), ("decode-8",L),
                                           ("read-1250",L), ("decode-20",T))):
            for b in ((B,U) if turn%2==0 else (U,B)):
                order = ALL_MODES if turn%2==0 else ALL_MODES[::-1]
                for flags in order:
                    loaded(flags, trigger, b, t)
    elif profile=="safety":
        controls(NAMES)
        for flags in ALL_MODES:
            if n==8192 or flags[0]=="1":
                loaded(flags,"contract")
            loaded(flags,policy=FOR)
            loaded(flags,"decode-8",policy=FOR)
        for b in (U,W,E):
            loaded("11","read-250",b,L,FOR)
            loaded("11","decode-8",b,T)
    else:
        t = T if profile.startswith("short-") else L
        controls((A,B,t))
        # A permutation of 100 unique offsets in [50,1436] or two balanced
        # decode ordinals. Equal numbers of idle-first and loaded-first pairs.
        for j in range(100):
            k = (37*j+11)%100
            trigger = (f"read-{50+14*k}" if profile.endswith("-read") else
                       ("decode-8" if (k//2)%2==0 else "decode-20"))
            if j%2==0:
                add(names=(t,))
            loaded("11",trigger,B,t)
            if j%2:
                add(names=(t,))
    return rows


def mode(command):
    kind, _, policy, share, priority, trigger, *names = command
    loaded = trigger != "alone"
    check(kind=="combined" and policy in (NAT,FOR) and share+priority in ALL_MODES,"request")
    if loaded:
        check(len(names)==3 and names[0]==A and names[1] in B_REASON and names[2] in (T,L),"queue")
    else:
        check(len(names)==1 and names[0] in NAMES and share+priority=="00","solo")
    eligibility = loaded and names[1] == B
    sharing = ("alone" if not loaded else "disabled" if share=="0" else B_REASON[names[1]])
    service = ("alone" if not loaded else "fifo" if priority=="0" else
               "decode" if trigger.startswith("decode-") else "layer")
    return dict(share=share=="1", priority=priority=="1", eligible=eligibility,
                sharing=sharing, service=service, trigger=trigger)


def reservation(c,shared,create,held,paused=0):
    """All sizes in bytes except shared_rows. A reservation survives an early stop."""
    prefix = pitch(shared) if create else 0
    chunk = 2048*ROW if prefix else 0
    tail = pitch(c["length"]+64-shared)
    extra = prefix+max(chunk,tail)
    peak = held+paused+extra
    return dict(held=held+paused, candidate=prefix, chunk=chunk, tail=tail, extra=extra, peak=peak,
                required=peak+(0 if c["name"] in (T,L) else RESERVE),
                limit=LIMIT, reserve=RESERVE, shared_rows=shared, page=16384, paused=paused)


def account(data,command):
    """Independently reconstruct admission and committed bytes, including rejected work."""
    flags = mode(command)
    names = command[6:]
    if len(names)==1:
        name, = names
        q = reservation(data[name],0,False,0)
        check(q["required"]<=LIMIT, "solo overflow")
        return {name:(q,q["tail"])}, None
    a,b,t = names
    n = data[a]["length"]
    shared = CAP[n] if flags["sharing"]=="shared" else 0
    nested = flags["priority"]
    qa = reservation(data[a],shared,bool(shared),0)
    seed = qa["candidate"]+qa["tail"]
    charged = 0
    if nested:
        qt = reservation(data[t],0,False,0,qa["extra"])
        charged = qt["tail"]
    qb = reservation(data[b],shared,False,seed+charged)
    reject = None
    if qb["required"] > LIMIT:
        reject = qb
        check(not shared and n==32704, "unexpected pressure")
        qb = reservation(data[b],0,False,charged)
    keep = (0 if reject else seed)+charged+qb["tail"]
    if not nested:
        qt = reservation(data[t],0,False,keep)
    check(all(q["required"]<=LIMIT for q in (qa,qb,qt)), "unsafe admission")
    return {a:(qa,seed+charged), b:(qb,keep), t:(qt,qt["tail"]+(0 if nested else keep))},reject


def summarize(items,profile):
    loaded = [x for x in items if x["loaded"]]
    if not loaded:
        return {}
    basic = dict(request_sets=len(loaded), deferrals=sum(x["deferred"] for x in loaded),
                 cancelled_retried=sum(x["contract"] for x in loaded),
                 slowest_background_s=max(x["agents_end_ns"] for x in loaded)/1e9,
                 peak_gib=max(x["sampled_peak_bytes"] for x in items)/2**30,
                 missed_polls=sum(x["missed_polls"] for x in items),
                 swapouts=sum(x["swapouts"] for x in items),
                 exact=sum(x["exact"] for x in loaded), tasks=sum(x["count"] for x in loaded),
                 max_admission=max(x["required"] for x in loaded),
                 total_device_s=sum(x["elapsed_s"] for x in items))
    perf = all(x["sampled_below_12_gib"] and x["missed_polls"]==0 and x["all_visible"]
               and x["ticket_ok"] for x in items)
    if profile in PROFILES[3:]:
        pairs = items[6:]
        check(len(pairs)==200 and len(loaded)==100 and all(
              sum(r["loaded"] for r in pairs[i:i+2])==1 for i in range(0,len(pairs),2)),"unbalanced p95")
        def latency(rows):
            values = sorted(x["ticket_ns"]/1e6 for x in rows)
            return dict(count=len(values),p50_ms=median(values),p95_ms=values[ceil(.95*len(values))-1],
                        max_ms=max(values))
        a = latency([x for x in pairs if not x["loaded"]])
        b = latency(loaded)
        ratio = b["p95_ms"]/a["p95_ms"]
        basic.update(alone=a,loaded=b,p95_ratio=ratio,p95_pass=perf and ratio<=1.1)
    else:
        table = {}
        for x in loaded:
            if x["contract"] or x["forced"]:
                continue
            key = ".".join((x["b"],x["trigger"],x["chat"]))
            cell = table.setdefault(key,{})
            check(x["switches"] not in cell,"duplicate cell")
            cell[x["switches"]] = dict(chat_ms=x["ticket_ns"]/1e6, last_s=x["finish_ns"]/1e9,
                    returns_s=x["done_ns"]/1e9, peak_gib=x["sampled_peak_bytes"]/2**30,
                    exact_per_minute=x["exact"]*60e9/x["finish_ns"], processed=x["processed"],
                    retained_mib=x["retained"]/2**20, deferred=x["deferred"])
        basic.update(tests=table)
    return dict(basic,observations_complete=perf)

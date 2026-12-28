"""Offline checks for isolated FIFO and one compatible replacement under the default KV cap."""
from hashlib import sha256
import json
import re


ROW, LIMIT, RESERVE = 46080, 2560 << 20, 2560*46080
CAP = {8192:6144,32704:30660}
BASE, CHAT, B, C = CASES = ("baseline","chat_short","agent_b","agent_a")
SLOT = {BASE:0,CHAT:2,B:1,C:0,"-":-1}
FRESH, FIFO, BYPASS = "ready-fresh","ready-fifo","ready-bypass"
ROUTES = (FRESH,)*4+(FIFO,BYPASS,BYPASS,FIFO)
TRACE = set(("attempted binary_sha256 command elapsed_s missed power_end power_start sampled_peak_bytes "
             "samples swapouts wall_s").split())
CLOCKS = ("start_ns","first_ns","visible_ns","last_ns","end_ns")
EVENT = set(("schema route run size sequence action case slot length prompt_sha256 reuse_enabled reused ids "
             "active_tokens cache_sha256 allocated_bytes before after admission peak_mlx_bytes owner_denied").split())
EVENT.update(CLOCKS)


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def receipt(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}",value) and value!="0"*64


def command(n,i):
    return [ROUTES[i],f"{n}-{i:02}",*([CASES[i]] if i<4 else CASES)]


def expected(n,i):
    """A real denial precedes either policy's next decision. Releases are operations."""
    if i<4:
        return [("serve",CASES[i],False)]
    start = [("serve",BASE,True),("serve",CHAT,False)]
    if n==8192:
        return start+[("serve",B,True),("serve",C,True)]
    unlock = [("release_all","-",False),("serve",B,False),("release_b",B,False)]
    start.append(("defer",B,True))
    if ROUTES[i]==FIFO:
        return start+unlock+[("serve",C,False)]
    return start+[("serve",C,True)]+unlock


def pitch(count):
    return ((count+511)//512)*512*ROW


def projection(n,case,enable,prefix,held):
    length = case["length"]
    chunks = (length-1+2047)//2048
    width = (length-1+chunks-1)//chunks
    seed_width = 2048 if n==8192 else 2044
    cap = min(length-1,case["project_tokens"])//width*width
    check(width==case["width"],"chunk width")
    create = cap if enable and not prefix else 0
    reuse = 0
    if enable and prefix and width==seed_width:
        reuse = min(case["common_tokens"],cap,CAP[n])//width*width
    shared = reuse+create
    candidate = pitch(create)
    chunk = 2048*ROW if create else 0
    tail = pitch(length+64-shared)
    extra = candidate+max(chunk,tail)
    peak = held+extra
    # The configured pause reserve remains visible. A private chat may use it.
    required = peak+(0 if case["name"]==CHAT else RESERVE)
    return dict(limit=LIMIT,page=16384,held=held,shared_rows=shared,chunk=chunk,tail=tail,
                candidate=candidate,reserve=RESERVE,extra=extra,peak=peak,required=required),reuse


def quality(classic,tok,case,ids):
    check(type(ids) is list and len(ids)==64 and all(type(v) is int and 0<=v<151936 for v in ids),
          "invalid forced output")
    score = classic["verify"]["score"](tok,ids,case)
    text = tok.decode(ids,skip_special_tokens=True)
    check(not score["foreign_anywhere"] and not score["foreign_visible"] and
          not any(v in text for name,v in classic["work"]["SECRETS"].items() if name!=case["session"]),
          "foreign synthetic ticket")
    return score


def replay_rows(classic,tok,cases,n,i,events,controls,elapsed_ns):
    actions = expected(n,i)
    check(type(events) is list and len(events)==len(actions),"missing or extra actions")
    route,label,*_ = command(n,i)
    prefix,branches,sizes = 0,{},{}
    prev_end,mlx,rows = 0,0,[]
    for seq,((action,name,enable),r) in enumerate(zip(actions,events,strict=True)):
        check(type(r) is dict and set(r)==EVENT,"unexpected event schema")
        fields = classic["fields"]
        fields(r,"route or state",schema=1,route=route,run=label,size=n,sequence=seq,action=action,
               case=name,slot=SLOT[name],reuse_enabled=enable,before=branches,owner_denied=True)
        start,first,visible,last,end = (r[k] for k in CLOCKS)
        check(type(start) is type(end) is int and prev_end<start<end<=elapsed_ns,
              "overlap or invalid action clock")
        prev_end = end
        check(type(r["peak_mlx_bytes"]) is int and 0<r["peak_mlx_bytes"]<=48<<30 and
              r["peak_mlx_bytes"]>=mlx,"invalid process MLX peak")
        mlx = r["peak_mlx_bytes"]
        slot = str(SLOT[name])
        if action.startswith("release"):
            fields(r,"release",length=0,prompt_sha256=None,admission=None)
            if action=="release_all":
                check(prefix and branches,"empty release")
                prefix,branches,sizes = 0,{},{}
            else:
                check(set(branches)=={"1"} and not prefix,"unrelated live branch on B release")
                del branches[slot],sizes[slot]
        else:
            c = cases[name]
            alloc,reused = projection(n,c,enable,prefix,prefix+sum(sizes.values()))
            fields(r,"prompt or planner",length=c["length"],prompt_sha256=c["sha256"],admission=alloc)
            check((alloc["required"]>LIMIT)==(action=="defer"),"predicted vs actual deferral")
        score = None
        if action=="serve":
            score = quality(classic,tok,c,r["ids"])
            check(type(first) is type(last) is int and start<first<last<=end,"delivery clocks")
            if score["visible"]:
                check(type(visible) is int and first<=visible<=end,"visibility mismatch")
                if visible>last:
                    # The final callback records its timestamp before decoding its new ID.
                    prev = classic["verify"]["score"](tok,r["ids"][:-1],c)
                    check(not prev["visible"],"late visibility")
            else:
                check(visible is None,"unexpected visibility")
            fields(r,"computed cache",active_tokens=c["length"]+63,reused=reused)
            h = r["cache_sha256"]
            check(receipt(h),"active KV digest")
            if route==FRESH:
                check(name not in controls and all(h!=t["cache_sha256"] for t in controls.values()),
                      "duplicate control or repeated KV on distinct inputs")
                controls[name] = dict(ids=r["ids"],cache_sha256=h)
            else:
                fields(r,"fresh IDs or active KV",**controls[name])
            prefix += alloc["candidate"]
            branches[slot],sizes[slot] = h,alloc["tail"]
        else:
            fields(r,"no result on refusal or release",ids=[],cache_sha256=None,active_tokens=0,reused=0,
                   first_ns=None,visible_ns=None,last_ns=None)
        fields(r,"retained branches",after=branches,allocated_bytes=prefix+sum(sizes.values()))
        def delta(t):
            return None if t is None else t-start
        rows.append(dict(action=action,case=name,slot=r["slot"],sequence=seq,
                         required_bytes=None if not r["admission"] else r["admission"]["required"],
                         retained_bytes=r["allocated_bytes"],active_kv_bytes=ROW*r["active_tokens"],
                         reused=r["reused"],processed=r["length"]-r["reused"] if score else 0,
                         action_ns=end-start,first_ns=delta(first),visible_ns=delta(visible),
                         last_ns=delta(last),score=score))
    return rows


def audit_record(classic,tok,cases,plan,pin,i,record,controls,previous,seen):
    n = plan["n"]
    keys = {"pin","index","trace","events","started_ns","ended_ns","elapsed_ns","swap_before","swap_after"}
    check(type(record) is dict and set(record)==keys and set(record["trace"])==TRACE,"record schema")
    fields = classic["fields"]
    fields(record,"unregistered process",index=i,pin=pin)
    start,end,elapsed = (record[k] for k in ("started_ns","ended_ns","elapsed_ns"))
    check(type(start) is type(end) is type(elapsed) is int and previous<start<end and
          0<elapsed<=640_000_000_000,"overlap or duration")
    a,b = record["swap_before"],record["swap_after"]
    check(type(a) is type(b) is int and a==b and a>=0,"swap drift")
    trace = record["trace"]
    fields(trace,"measurement",power_start="AC Power",power_end="AC Power",
           elapsed_s=elapsed*1e-9,wall_s=(end-start)*1e-9,swapouts=b-a)
    events = record["events"]
    rows = replay_rows(classic,tok,cases,n,i,events,controls,elapsed)
    proc = classic["process"](trace,command(n,i),plan["binary_sha256"],events[-1]["end_ns"]*1e-9)
    key = digest(encode(trace["samples"]))
    check(proc["samples"] and key not in seen,"missing or repeated process samples")
    seen.add(key)
    proc.update(actions=rows,peak_mlx_bytes=events[-1]["peak_mlx_bytes"],
                peak_swapped_or_compressed_bytes=max(t["rows"]["TOTAL"]["swapped_or_compressed_bytes"]
                                                      for t in trace["samples"]),
                processed=sum(r["processed"] for r in rows),
                deferrals=sum(r["action"]=="defer" for r in rows),
                active_ns=sum(r["action_ns"] for r in rows))
    if i>=4:
        total = 0
        # Sum explicit action windows only. No simulated idle time or inter-action gaps.
        for r in rows[2:]:
            total += r["action_ns"]
            if r["action"]=="serve":
                proc[r["case"]+"_through_delivery_ns"] = total-r["action_ns"]+r["last_ns"]
        proc["pair_work_ns"] = total
    return proc


def report(classic,tok,cases,plan,pin,records):
    check(1<=len(records)<=8,"unexpected number of processes")
    controls,seen,runs = {},set(),[]
    previous = 0
    for i,record in enumerate(records):
        runs.append(audit_record(classic,tok,cases,plan,pin,i,record,controls,previous,seen))
        previous = record["ended_ns"]
    result = dict(completed=len(runs),complete=len(runs)==8,release_qualified=False,
                  memory=classic["memory"](runs),runs=runs)
    if not result["complete"]:
        return result
    fresh = [p["actions"][0]["score"] for p in runs[:4]]
    summary = dict(cases=len(fresh),strict=sum(t["exact"] for t in fresh),
                   fields=sum(len(t["correct"]) for t in fresh),
                   correct=sum(sum(t["correct"].values()) for t in fresh))
    pairs = []
    for fifo,bypass in ((4,5),(7,6)):
        left,right = runs[fifo],runs[bypass]
        comparisons = {key:left[key]-right[key] for key in (
            "processed","pair_work_ns","active_ns","agent_a_through_delivery_ns","agent_b_through_delivery_ns",
            "sampled_peak_bytes")}
        check(comparisons["processed"]==(30660 if plan["n"]==32704 else 0),"unexpected avoided prefill")
        pairs.append(dict(fifo=fifo,bypass=bypass,fifo_minus_bypass=comparisons))
    result.update(n=plan["n"],pairs=pairs,quality_on_four_fresh_cases=summary,matched_ids=4*4*64,
                  matching_active_caches=4*4,complete_sampling=result["memory"]["missed_polls"]==0,
                  sampled_memory_gate=result["memory"]["missed_polls"]==0 and
                  result["memory"]["sampled_below_12_gib"] is True,
                  repeated_pair_work_savings=all(x["fifo_minus_bypass"]["pair_work_ns"]>0 for x in pairs),
                  scope="Serial synthetic active work only. Pair work begins after the private chat and sums "
                  "the measured generate, deferral and release calls. Delivery ends at the 64th ID. "
                  "No idle time, queue wait or interactive latency is imputed. Sampling can miss peaks. "
                  "Separate fresh controls set the accuracy denominator. No release or concurrency claim.")
    return result

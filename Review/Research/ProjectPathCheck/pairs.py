"""Matched stock/packed measurements from one executable. All clocks are monotonic."""
from statistics import mean,median

N = {8192:(2048,6144,128),32704:(2044,30660,160)}
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
ROW = 46080
A,B = "stock","packed"
SLOTS = ["agent_a","agent_b","chat"]
# The two no-agent runs include the request flag, but do not project any long prompt.
# The six clean pairs have no chat before A's first token. The last two pairs
# introduce a foreground question during prompt processing.
CASES = [("alone",0),("decode",1),("decode",8),("decode",1),("decode",8),
         ("decode",1),("decode",1),("deadline",250),("deadline",250)]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def jobs(n):
    check(n in N,"unexpected size")
    commands,arms = [],[]
    for j,(mode,value) in enumerate(CASES):
        # Balance which side starts within each trigger type, including clean jobs.
        order = (A,B) if j in (0,1,2,5,7) else (B,A)
        for arm in order:
            commands.append(["interactive",f"paired-{n}-{len(commands):02}",mode,str(value)])
            arms.append(arm)
    return commands,arms


def same(a,b):
    if type(a)!=type(b):
        return False
    if isinstance(b,dict):
        return set(a)==set(b) and all(same(a[k],v) for k,v in b.items())
    if isinstance(b,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def check_route(r,meta,arm):
    """The foreground telemetry is a second channel. The normal checker verifies stdout first."""
    n = r["n"]
    width,cap,short = N[n]
    is_packed = arm==B
    modes = ["nax64" if i==(3 if n==8192 else 4) else "naxlocal64" for i in range(7)]
    expected = dict(schema=1,run=r["run"],n=n,mode=r["mode"],value=r["value"],requested=is_packed,
                    profile=PROFILE+(f"-p7-v1-{n}" if is_packed else ""),fallback="none",route=arm,
                    modes=modes if is_packed else [],jobs=[])
    solo = r["mode"]=="alone"
    slots = [2] if solo else [0,1,2]
    counts = 0
    check(arm in (A,B) and len(meta["jobs"])==len(slots),"route or job count")
    for i,s in enumerate(slots):
        x,side = r[SLOTS[s]],meta["jobs"][i]
        prompt = short if s==2 else n
        start = cap if s==1 else 0
        groups = [] if s==2 else [min(width,n-1-j) for j in range(start,n-1,width)]
        first = side["prediction_ns"]
        active = prompt+len(x["ids"])-1
        check(type(first) is int and x["begin_ns"]<=first<=x["first_ns"]<=x["visible_ns"],"prediction clocks")
        check(x["reused"]==start and active==x["active_tokens"],"unexpected active length")
        if s!=2:
            check(all((q["at_ns"]<=first if 1<=q["layer"]<=39 else q["at_ns"]>=first)
                      for q in x["polls"]),"prediction clock conflicts with layer boundary")
        public = cap if s!=2 else 0
        products = 273 if is_packed and s!=2 else 0
        expected["jobs"].append(dict(slot=s,prompt_rows=prompt,reused_rows=start,processed_rows=prompt-start,
            prefix_rows=public,chunk_rows=groups,calls=products*len(groups),tail_calls=products,
            active_rows=active,active_bytes=active*ROW,private_rows=active-public,allocated_bytes=x["allocated_bytes"],
            prediction_ns=first,first_ns=x["first_ns"],visible_ns=x["visible_ns"]))
        counts += products*len(groups)
    check(same(meta,expected),"unexpected route, fallback, clock, layer count, or KV usage")
    measurements = dict(arm=arm,calls=counts,solo=solo,clean=False)
    if not solo:
        a,b = r["agent_a"],r["agent_b"]
        if r["mode"]=="decode":
            check(a["first_ns"]<=r["submit_ns"],"foreground work before first token")
            measurements["clean"] = True
        for job,s,key in ((a,0,"a"),(b,1,"b")):
            measurements[key+"_prediction_s"] = (meta["jobs"][s]["prediction_ns"]-job["begin_ns"])/1e9
            measurements[key+"_first_s"] = (job["first_ns"]-job["begin_ns"])/1e9
            measurements[key+"_visible_s"] = (job["visible_ns"]-job["begin_ns"])/1e9
            measurements[key+"_enqueue_s"] = (job["visible_ns"]-job["enqueued_ns"])/1e9
        measurements["a_wait_s"] = (a["last_ns"]-a["begin_ns"])/1e9
        measurements["b_wait_s"] = (b["last_ns"]-b["begin_ns"])/1e9
    return measurements


def compare(rows,key,scale=1):
    check(len(rows)>0 and len(rows)%2==0,"unpaired measurements")
    pairs = []
    for i in range(0,len(rows),2):
        a,b = rows[i:i+2]
        check(a["arm"]!=b["arm"] and (a["mode"],a["value"])==(b["mode"],b["value"]),"wrong pair")
        vals = {row["arm"]:row[key]*scale for row in (a,b)}
        check(min(vals.values())>0,"nonpositive measurement")
        pairs.append(dict(vals,first=a["arm"],saved_pct=100*(1-vals[B]/vals[A])))
    def gain(g):
        return 100*(1-mean(q[B] for q in g)/mean(q[A] for q in g))
    check(sum(q["first"]==A for q in pairs)*2==len(pairs),"unbalanced orders")
    skip = [gain(pairs[:j]+pairs[j+1:]) for j in range(len(pairs))]
    return dict(pairs=len(pairs),stock_mean=mean(q[A] for q in pairs),packed_mean=mean(q[B] for q in pairs),
                saved_pct=gain(pairs),median_paired_change=median(q[B]-q[A] for q in pairs),
                wins=sum(q[B]<q[A] for q in pairs),stock_first_pct=gain([q for q in pairs if q["first"]==A]),
                packed_first_pct=gain([q for q in pairs if q["first"]==B]),
                omit_pair_range=[min(skip),max(skip)],values=pairs)


def outcomes(n,rows):
    commands,arms = jobs(n)
    check(0<len(rows)<=len(arms) and [r["arm"] for r in rows]==arms[:len(rows)] and
          [r["command"] for r in rows]==commands[:len(rows)],"changed schedule or order")
    loaded = [r for r in rows if not r["solo"]]
    clean = [r for r in loaded if r["clean"]]
    interrupted = [r for r in loaded if not r["clean"]]
    eligible = all(r["sampled_below_12_gib"] and not r["missed_polls"] and not r["swapouts"] and
                   r["ticket_correct"] and r["all_visible"] for r in rows)
    served = sum(r["on_time_service"] for r in loaded)
    ok = len(rows)==len(arms)
    trial = dict(n=n,complete=ok,processes=len(rows),probe_count=sum(r["calls"] for r in rows),
        predictions=sum(r["tokens"] for r in rows),caches=sum(r["jobs"] for r in rows),
        exact_tasks=sum(r["exact"] for r in rows),sampled_peak_gib=max(r["sampled_peak_bytes"] for r in rows)/2**30,
        sampled_peak_by_arm_gib={a:max(r["sampled_peak_bytes"] for r in rows if r["arm"]==a)/2**30
                                 for a in {r["arm"] for r in rows}},
        misses=sum(r["missed_polls"] for r in rows),swapouts=sum(r["swapouts"] for r in rows),eligible=eligible,
        timely=served,loaded=len(loaded),advance=False,release_qualified=False)
    if not ok:
        return trial
    check(len(clean)==12 and len(interrupted)==4 and len(loaded)==16,"incomplete profile")
    fresh = compare(clean,"a_first_s")
    visible = compare(clean,"a_visible_s")
    reused = compare(loaded,"b_first_s")
    whole = compare(loaded,"finish_ns",1e-9)
    waits = compare(loaded,"intended_ns",1e-6)
    # Only an early screen. No p95 or statistical population claim from this workload.
    advance = eligible and served==len(loaded) and fresh["wins"]>=5 and fresh["saved_pct"]>=3 and min(
        fresh["stock_first_pct"],fresh["packed_first_pct"],fresh["omit_pair_range"][0])>0 and min(
        visible["saved_pct"],whole["saved_pct"])>0 and reused["saved_pct"]>=-3 and waits["saved_pct"]>=-10
    trial.update(fresh=fresh,visible=visible,reused=reused,finish_s=whole,chat_ms=waits,advance=advance,
        typed=compare(clean,"a_prediction_s"),reused_visible=compare(loaded,"b_visible_s"),
        user_during_prompt=compare(interrupted,"intended_ns",1e-6),
        user_during_generation=compare(clean,"intended_ns",1e-6),
        caution="Repeated input on one machine. B uses a matched public prefix. The first 32K answer "
                "is already wrong in the stock reader. A paired change here cannot establish general intelligence.")
    return trial

"""Offline integrity, timing and outcome replay. No subprocess, SDK or engine imports."""
from hashlib import sha256
from pathlib import Path
import json
import re
import runpy


HERE = Path(__file__).resolve().parent
CLOCK = HERE.parent/"ProjectBackendClocks"
WIRE = "f679aa308195c1619084f47e52c9bd51345a65498ed8164aaabc981581e3d2c2"
STAGE = "aeedc73b8d9edaefc8d2abd2ceec94055aa0b74fdaef04aba64411b95c94da66"
DOCUMENT = "cddb9b80b200096698c8719f2710032de17416c541a9feace028c576745d048d"
NS = 10**9
LIMIT = 12 << 30
POLL = 750_000_000
GAP = 2*POLL
TIMEOUT = 1500*NS
REAP = 3*NS


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return sha256(raw).hexdigest()


def valid(h):
    return type(h) is str and re.fullmatch("[0-9a-f]{64}",h) and h!="0"*64


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"


def same(a,b):
    return encode(a)==encode(b)


def ordinary(path,limit=1<<20):
    require(path.resolve(strict=True)==path and path.is_file() and 0<path.stat().st_size<=limit,"input file")
    return path.read_bytes()


def read(path):
    raw = ordinary(path)
    value = json.loads(raw)
    require(encode(value)==raw,"noncanonical record")
    return value


require(sha(ordinary(CLOCK/"wire.py"))==WIRE,"changed wire reader")
W=runpy.run_path(str(CLOCK/"wire.py"))
Q=W["Q"]
SLOTS=W["inventory"]()
ARCHIVE=Q["read"](Q["BANK"])["backends/plan.json"]
INPUTS=ARCHIVE["hashes"]
TOKENIZER=INPUTS["Qwen3-14B-4bit-128K/tokenizer.json"]
ARMS=tuple(W["CLOCKS"])
STOPS=(151643,151645)
POLICIES=("forced","natural")
require(W["TIMEOUT"]==TIMEOUT and W["STOPS"]==STOPS and len(SLOTS)==24,"changed protocol")


def tokenizer(path):
    import tokenizers
    raw=ordinary(path,16<<20)
    require(sha(raw)==TOKENIZER and tokenizers.__version__=="0.22.2","tokenizer identity")
    tok=tokenizers.Tokenizer.from_str(raw.decode())
    def decode(ids):
        return tok.decode(ids,skip_special_tokens=True)
    for slot in SLOTS.values():
        ids=slot["token_ids"]
        cut=next((i for i,t in enumerate(ids) if t in STOPS),64)
        require(decode(ids[:cut]).strip()==slot["answer"],"decoder reference")
    return tok,decode


def check_build(m):
    require(set(m)=={"schema","stage","original","llama","python","dependencies"}
            and same(m["schema"],1) and m["stage"]==STAGE,"build manifest")
    digests=[m[k] for k in ("original","llama","python","dependencies")]
    require(all(valid(v) and v not in INPUTS.values() for v in digests)
            and len(set(digests))==4,"expected new instrumented binaries")


def argument_shape(slot):
    if slot["arm"]=="original":
        return ["OS","probe","IDS","--kv-bits","4","--max-tokens","64"]
    if slot["arm"]=="llama":
        return ["LLAMA","GGUF","IDS","64","2048","q4_0","--no-warmup"]
    return ["PY","-I","-B","MLX","PROFILE","IDS","64","2048" if slot["n"]==8192 else "512"]


def registration(build,nonce):
    check_build(build)
    require(valid(nonce),"registration nonce")
    jobs=[]
    # The 32K phase remains conditional. Keep a row even when launch is forbidden.
    for length in (8192,32704):
        for policy in POLICIES:
            for i,s in SLOTS.items():
                if s["n"]==length:
                    peak=max(s["resident_samples"])
                    jobs.append(dict(sequence=len(jobs),index=i,policy=policy,n=length,
                        task=s["task"],arm=s["arm"],prompt=s["prompt_sha256"],
                        archived_peak_bytes=peak,blocked=peak>=LIMIT,command=argument_shape(s)))
    require(len(jobs)==48 and [j["index"] for j in jobs if j["blocked"]]==[19,21,24,30]*2,
            "unexpected historical allocation")
    return dict(schema=2,kind="m5-private-backend-observer-v2",nonce=nonce,build=build,
                manifest=sha(encode(build)),host=ARCHIVE["host"],archive=W["BUNDLE"],
                code={**{k:sha(ordinary(HERE/k)) for k in ("replay.py","observer.py")},
                      "wire":WIRE,"document":DOCUMENT},tokenizer=TOKENIZER,tokenizers="0.22.2",
                jobs=jobs,power="AC Power",swapouts=0,peak_exclusive=LIMIT,poll_ns=POLL,
                sample_clock="monotonic_ns, footprint dispatch and completion from launch",
                min_live_samples=2,exit_boundary="first observed exit by either thread",
                max_gap_ns=GAP,max_exit_poll_ns=NS//4,max_clock_skew_ns=NS//10,timeout_ns=TIMEOUT,
                reap_ns=REAP,limit=64,reuse=0,min_idle=65,max_gpu=15,release=False)


def positive(t):
    return type(t) is int and 0<t<2**63


def check_clock(row,job,decode,wire_hash):
    """Reconstruct the actual line bytes, parent timeline and quality independently of wire.replay."""
    slot,mode=SLOTS[job["index"]],job["policy"]
    require(row["policy"]==mode,"policy substitution")
    # This also checks the exact field set, engine clock names and archive/slot binding.
    ref=W["replay"](row,slot,decode)
    spent=row["elapsed_ns"]
    require(positive(spent) and valid(wire_hash),"timing envelope")
    if row["status"]!="ok":
        require(row["status"]!="spawn" or wire_hash==sha(b""),"spawn payload")
        return dict(received=row["received"],elapsed_ns=spent,success=False)
    ready,go=row["ready_ns"],row["go_ns"]
    require(0<ready<=go<spent<TIMEOUT,"GO clock")
    buf=[f'R {slot["arm"]} {mode} {slot["n"]} {slot["prompt_sha256"]}\n']
    ids,stop,clock,last,visible,text=[],None,0,go,None,""
    for i,(token,ns,host,rendered) in enumerate(row["events"]):
        require(clock<ns<=host-go and last<=host<=spent,"time inversion")
        buf.append(f"I {i} {token} {ns}\n")
        ids.append(token)
        if stop is None and token in STOPS:
            stop=i
        if stop is None:
            text=decode(ids.copy())
            require(positive(rendered) and host<=rendered<=spent,"decode time")
            if visible is None and text.split("\ufffd",1)[0].strip():
                visible=rendered
            last=rendered
        else:
            require(rendered is None and (mode=="forced" or stop==i),"post-stop event")
            last=host
        clock=ns
    count=len(ids)
    require(count==(stop+1 if mode=="natural" and stop is not None else 64),"wrong count")
    drain,seen,cursor=row["engine_drain_ns"],row["host_drain_ns"],row["cache_rows"]
    require(clock<=drain<=seen-go and last<=seen<=spent,"drain envelope")
    high=slot["n"]+count
    require(cursor in {"original":(-1,),"mlx":(high-1,high),"llama":(high-1,)}[slot["arm"]],"cursor")
    buf.append(f"D {count} {drain} {cursor}\n")
    require(sha("".join(buf).encode())==wire_hash,"input framing")
    goal=slot["expected"]
    fields=text.split()
    found=[text.strip()] if len(goal)==1 else re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    terminal=row["events"][stop] if stop is not None else row["events"][-1]
    finish=terminal[2] if stop is not None else terminal[3]
    exact=fields==goal
    success=exact and stop is not None and visible is not None
    require(visible is None or go<visible<=finish,"visible clock")
    r=dict(elapsed_ns=spent,ids=count,success=success,exact=exact,
           correct_positions=sum(a==b for a,b in zip(goal,found)),
           positional=sum(a==b for a,b in zip(goal,fields)),stop_index=stop,
           engine_ttft_ns=row["events"][0][1],engine_last_id_ns=clock,engine_drain_ns=drain,
           engine_stop_ns=terminal[1] if stop is not None else None,
           launch_to_id_ns=row["events"][0][2],launch_to_visible_ns=visible,
           launch_to_answer_ns=finish,launch_to_correct_ns=finish if success else None,
           launch_to_host_drain_ns=seen,prepared_to_id_ns=row["events"][0][2]-go,
           prepared_to_visible_ns=None if visible is None else visible-go,prepared_to_answer_ns=finish-go)
    require(same(r,{k:ref[k] for k in r}),"replay disagreement")
    return dict(r,archived_ids_match=ref["archived_ids_match"],launch_to_ready_ns=ready,go_ns=go,
                last_to_drain_ns=drain-clock,host_drain_to_observer_end_ns=spent-seen,
                prepared_to_correct_ns=finish-go if success else None)


def estimate(cols):
    # Same ten columns and semantics as resident_memory.py. Wired can overlap dirty.
    require(type(cols) is list and len(cols)==10 and
            all(type(v) is int and 0<=v<1<<47 for v in cols),"memory counters")
    def resident(x):
        require(x[0]>=x[1],"swapped > dirty")
        return x[0]-x[1]+x[2]+x[3]
    base,mapped=resident(cols[:5]),resident(cols[5:])
    require(mapped<=base and cols[9]<=cols[4],"mapped exceeds total")
    value=max(base+max(cols[9]-mapped,0),cols[4])
    require(value>0,"empty footprint")
    return value


def monitor(t,row):
    require(set(t)=={"idle","starts","samples","miss","fault","post","wall_ns","reaped","exit_seen_ns"}
            and type(t["starts"]) is type(t["samples"]) is list and type(t["reaped"]) is bool
            and type(t["wall_ns"]) is int and t["wall_ns"]>=0,"monitor")
    idle=t["idle"]
    require(type(idle) is list and len(idle)==3 and all(type(x) is int and 0<=x<=100 for x in idle)
            and idle[0]>=65 and idle[1]>=65 and idle[2]<=15,"preflight load")
    require(t["fault"] in (None,"budget","power","swap","sampler","coverage","reap","interrupted")
            and t["post"] in ("ok","power","swap","identity","interrupted","unavailable"),"guard failure")
    samples,starts,miss=t["samples"],t["starts"],t["miss"]
    spent,exit_seen=row["elapsed_ns"],t["exit_seen_ns"]
    require(exit_seen is None and not t["reaped"] or positive(exit_seen) and exit_seen<=spent,
            "invalid exit observation")
    require(row["status"]!="spawn" or
            (not t["reaped"] and exit_seen is None and not starts),"spawn with process evidence")
    require(len(starts)==len(samples)+int(miss is not None),"poll inventory")
    boundary=exit_seen if exit_seen is not None else spent
    previous=last_live=live=peak=live_peak=longest=0
    raced=False
    for i,start in enumerate(starts):
        reading=i<len(samples)
        if reading:
            s=samples[i]
            require(type(s) is list and len(s)==11,"sample fields")
            end,amount=s[0],estimate(s[1:])
            peak=max(peak,amount)
            require(peak<LIMIT or i==len(starts)-1,"sampling after cap")
        else:
            end=miss
        require(positive(start) and positive(end) and start-previous>=POLL and end>=start,
                "nonmonotone, overlapping or premature poll")
        previous=end
        if reading and end<=boundary:
            longest=max(longest,end-last_live)
            last_live=end
            live+=1
            live_peak=max(live_peak,amount)
        else:
            # A single in-flight read may return after reap. Charge its high
            # water to the safety gate, but never credit it toward coverage.
            raced |= start>=boundary or i!=len(starts)-1 or abs(end-boundary)>NS//4
    longest=max(longest,boundary-last_live)
    failure=t["fault"]
    if peak>=LIMIT:
        failure="budget"
    elif not t["reaped"] and row["status"]!="spawn":
        failure="reap"
    elif not failure and t["post"]!="ok":
        failure=t["post"]
    if row["status"]=="ok":
        if longest>GAP or live<2 or abs(spent-t["wall_ns"])>=NS//10:
            failure=failure or "coverage"
        if raced or (miss is not None and miss<row["host_drain_ns"]):
            failure=failure or "sampler"
    return dict(peak_bytes=peak or None,live_peak_bytes=live_peak or None,samples=live,
                late_samples=len(samples)-live,missed=int(miss is not None),max_gap_ns=longest,
                launch_to_exit_seen_ns=exit_seen,
                reaped=t["reaped"],returncode=row["returncode"],
                guard=failure,execution_ok=(row["status"]=="ok" and failure is None))


def ticket(pin,previous,j):
    return dict(pin=pin,previous=previous,sequence=j["sequence"],index=j["index"],policy=j["policy"])


def blocked(mark,j):
    return dict(ticket=mark,reason="over_budget",archived_peak_bytes=j["archived_peak_bytes"])


def result(item,mark,j,decode):
    common={k:j[k] for k in ("sequence","index","n","policy","arm","task")}
    if j["blocked"]:
        require(same(item,blocked(mark,j)),"budget exclusion")
        return dict(common,status="over_budget",attempted=False,success=False,
                    archived_peak_bytes=j["archived_peak_bytes"])
    require(set(item)=={"ticket","clock","monitor","wire_sha256"} and same(item["ticket"],mark),"ticket")
    row=item["clock"]
    facts=check_clock(row,j,decode,item["wire_sha256"])
    health=monitor(item["monitor"],row)
    return dict(common,**facts,**health,status=row["status"],attempted=True,
                credit=bool(facts["success"] and health["execution_ok"]))


def summary(plan,observations,receipts):
    outcomes=list(observations)
    for job in plan["jobs"][len(outcomes):]:
        keys={k:job[k] for k in ("sequence","index","n","policy","arm","task")}
        outcomes.append(dict(keys,attempted=False,success=False,
                             status="over_budget" if job["blocked"] else "unrun"))
    groups={}
    for n in (8192,32704):
        for policy in POLICIES:
            for arm in ARMS:
                rows=[r for r in outcomes if (r["n"],r["policy"],r["arm"])==(n,policy,arm)]
                ok=[r for r in rows if r.get("execution_ok")]
                require(len(rows)==4,"denominator")
                complete=len(ok)==4
                key=f"{n}/{policy}/{arm}"
                groups[key]=dict(scheduled=4,attempted=sum(r["attempted"] for r in rows),
                    failed=sum(r["attempted"] for r in rows)-len(ok),
                    excluded=sum(r["status"]=="over_budget" for r in rows),
                    unrun=sum(r["status"]=="unrun" for r in rows),valid=len(ok),
                    stopped_correct=sum(r["credit"] for r in ok),
                    wrong_stopped=sum(r["stop_index"] is not None and not r["exact"] for r in ok),
                    capped=sum(r["stop_index"] is None for r in ok),
                    capped_exact=sum(r["stop_index"] is None and r["exact"] for r in ok),
                    legacy=sum(r["correct_positions"] for r in ok),positional=sum(r["positional"] for r in ok),
                    fields_scheduled=21,recorded_elapsed_ns=sum(r.get("elapsed_ns",0) for r in rows) or None,
                    ttft_total_ns=sum(r["engine_ttft_ns"] for r in ok) if complete else None,
                    launch_to_answer_total_ns=sum(r["launch_to_answer_ns"] for r in ok) if complete else None,
                    decode_252_ids_ns=sum(r["engine_last_id_ns"]-r["engine_ttft_ns"] for r in ok)
                       if complete and policy=="forced" else None,
                    visible_total_ns=sum(r["launch_to_visible_ns"] for r in ok)
                       if complete and all(r["launch_to_visible_ns"] is not None for r in ok) else None,
                    conditional_correct_ns=[r["launch_to_correct_ns"] for r in ok if r["credit"]])
    pairs={}
    for i in SLOTS:
        f,m=[next(r for r in outcomes if r["index"]==i and r["policy"]==p) for p in POLICIES]
        if f.get("execution_ok") and m.get("execution_ok"):
            def ids(r):
                return [e[0] for e in receipts[r["sequence"]]["clock"]["events"]]
            forced=ids(f)
            stop=f["stop_index"]
            pairs[str(i)]="agree" if forced[:64 if stop is None else stop+1]==ids(m) else "drift"
        else:
            pairs[str(i)]="over_budget" if f["status"]=="over_budget" else "incomplete"
    return dict(groups=groups,rows=outcomes,prefix=pairs,observed=len(observations),
                release=False,energy_j=None,user_display_ns=None,eligible_for_claims=False)


def review(root,pin,decode,*,allow_torn=False):
    require(root.is_dir() and root.resolve()==root,"records root")
    plan=read(root/"plan.json")
    require(sha(encode(plan))==pin and same(plan,registration(plan["build"],plan["nonce"])),"plan identity")
    files={"plan.json":pin}
    previous=pin
    receipts=[]
    outcomes=[]
    terminal=None
    for j in plan["jobs"]:
        i=j["sequence"]
        name=f"{i:02}"
        if not (root/(name+".started")).exists():
            break
        mark=ticket(pin,previous,j)
        require(same(mark,read(root/(name+".started"))),"attempt chain")
        files[name+".started"]=sha(encode(mark))
        if not (root/(name+".json")).exists():
            require(allow_torn,"attempt without terminal receipt")
            terminal=i
            keys={k:j[k] for k in ("sequence","index","n","policy","arm","task")}
            outcomes.append(dict(keys,status="interrupted",attempted=True,success=False))
            break
        item=read(root/(name+".json"))
        r=result(item,mark,j,decode)
        outcomes.append(r)
        receipts.append(item)
        previous=files[name+".json"]=sha(encode(item))
        if r["attempted"] and not r["execution_ok"]:
            terminal=i
            break
    names={p.name for p in root.iterdir()}
    require(names-set(files)<= {"seal.json"} and set(files)<=names,"unexpected, missing or repeated record")
    facts=summary(plan,outcomes,receipts)
    return plan,dict(facts,pin=pin,terminal=terminal,last=previous,
                     complete=terminal is None and len(outcomes)==48,evidence=sha(encode(files)))


def replay(root,pin,evidence,decode):
    _,report=review(root,pin,decode,allow_torn=True)
    expected=dict(pin=pin,evidence=evidence,observed=report["observed"],terminal=report["terminal"])
    require(same(read(root/"seal.json"),expected) and report["evidence"]==evidence,"seal")
    return report

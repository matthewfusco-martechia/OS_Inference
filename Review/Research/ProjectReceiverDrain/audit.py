"""Strict public byte replay. No tokenizer, checkpoint or engine required."""
from hashlib import sha256
from pathlib import Path
import json
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = {
    "ProjectCombinedCheck/study.py":"48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d",
    "ProjectCombinedCheck/design.py":"36709506a92478426dd73fd4d3c3e444f8e18fca4ef56cee67b39be9563fc9bd",
    "ProjectCombinedCheck/audit.py":"c6793134b02d48e3377b7e8ed0cf9290a2734d0d47c1ed10e648cea10f47376c",
    "ProjectStopCheck/stop.py":"e52b1a9d0de6cc1e19d8bcff78389ee255665ea2a7fdcec05ae277009df7a9dd",
    "ProjectReceiverDrain/stage.py":"cee7954a6d91b9d663b612802ea56bc4f06a6c4a3f8ee4f4f30934dd59dad76a",
    "ProjectReceiverDrain/ReceiverDrain.swift.in":"b3efe24e907670010aaf3dac09fcbb99c383d7876756b5070f35880bfd784762",
}
for name,pin in CODE.items():
    src = HERE.parent/name
    if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed source "+name)
STAGE = "8bf20b888b0ab81e1b3ddf9044aa9c96ef330d48ab819b506f2ccb301dcdfcfb"
G = runpy.run_path(str(HERE/"stage.py"))
C = runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/study.py"))
S,P,H,A,D,check,read,digest,encode = [C[k] for k in ("S","P","H","A","D","check","read","digest","encode")]
P["sources"](ROOT,P["DEPS"],P["LIB"])
classic = runpy.run_path(str(ROOT/"scripts/project/report.py"))
PARENT = dict(name="c-screen-32704-01", index=24, plan=G["PIN"],
              package="a2b954d21de9656d00bcdb38a4b188d308161f3f722478ce4c563706d5cd46d9",
              receipt="5b97f3a4635239c8b9759e40e56f4542dc1e922cb4ea8061762ded50faa22c91",
              raw="2ab6cfdaa89c6cc714a5cdf1c126b0c82cb82ce6a53904fbbd793cd3ef037772")
NAMES = ("agent_a","agent_b","chat_long")
ARMS = G["ARMS"]
COMMANDS = G["commands"]()
PAIRS = [[0,1],[3,2]]
LIMIT, SAVE, GAP = 12<<30, 512<<20, 1_500_000_000
CLOCKS = set(H["CLOCKS"])|{"resume_ns","token_times_ns","final_audit_ns"}
CHANGING = CLOCKS|{"run","peak_mlx_bytes"}
PEAKS = ("peak_mlx_bytes","peak_resident_bytes","peak_footprint_bytes")
TIMES = ("b_ttft_ns","b_call_ns","last_output_ns","done_ns","elapsed_ns")
POINTS = ("before","after","evaluated","cleared","final")
MARKERS = set(POINTS)|set(("schema index arm begin_ns end_ns existing_begin_ns existing_end_ns vm_ns "
                          "resident_bytes peak_resident_bytes footprint_bytes peak_footprint_bytes").split())


def parse(raw):
    def reject(_):
        raise ValueError("nonfinite JSON")
    value = json.loads(raw,parse_constant=reject)
    check(encode(value)==raw,"non-canonical record or duplicate key")
    return value


def exact(x,y,msg):
    check(encode(x)==encode(y),msg)


def parent(ctx=None,folder=G["PARENT"]):
    """Authenticate the full 42-command parent, not just its displayed summary."""
    root = folder/"data"
    index = parse(read(folder,"index.json",PARENT["package"]))
    exact(index["study"],dict(kind="combined",pin=PARENT["plan"],evidence=PARENT["receipt"],
                              stopped=False),"wrong parent")
    expected = {"plan.json","registry.json","verified.json"}|{f"{i:02}.json" for i in range(42)}
    check(set(index["files"])==expected=={p.name for p in root.iterdir()},"parent inventory")
    read(folder,"summary.json",index["summary_sha256"])
    # Regenerate the raw table from the pinned files, including independent controls.
    raw = {name:read(root,name,pin) for name,pin in index["files"].items()}
    check(index["files"]["24.json"]==PARENT["raw"] and index["files"]["plan.json"]==PARENT["plan"]
          and index["files"]["registry.json"]==PARENT["receipt"] and
          raw["verified.json"]==read(folder,"verified.json",index["report_sha256"]),"parent link")
    report,plan = parse(raw["verified.json"]),parse(raw["plan.json"])
    rows = [parse(raw[f"{i:02}.json"]) for i in range(42)]
    check(report["complete"] and len(report["runs"])==42 and plan["source_tree"]==C["NATIVE"] and
          plan["source_revision"]==C["REV"] and plan["commands"]==D["commands"](32704,"screen"),
          "parent coverage or native identity")
    if ctx is not None:
        exact(C["replay"](root,PARENT["receipt"],ctx),report,"parent tokenizer replay")
    base = rows[24]
    check(report["runs"][24]["sampled_peak_bytes"]==base["trace"]["sampled_peak_bytes"]==12878957040,
          "parent high water")
    refs,owners = {},{}
    for name,i,e in zip(NAMES,(0,1,4),base["events"],strict=True):
        for j in (i,i+5):
            ref, = rows[j]["events"]
            score = report["runs"][j]["tasks"][name]["score"]
            check(ref["case"]==name and ref["forced"]==(j==i) and score["exact"]==(name!="agent_a")
                  and score["stopped"] and score["visible"] and not score["foreign_anywhere"]
                  and not score["foreign_visible"] and S["stopped"](ref["ids"])==e["ids"],
                  "parent natural/forced/quality mismatch")
            if j==i+5:
                for k in ("case","prompt_sha256","ids","active_tokens","cache_sha256"):
                    exact(ref[k],e[k],"parent independence")
            refs[name,j==i] = ref,score
            owners[ref["cache_sha256"]] = (name,ref["active_tokens"],tuple(ref["ids"]))
    check(len(owners)==6 and [len(e["ids"]) for e in base["events"]]==[21,28,7],"control identity")
    return dict(plan=plan, row=base, refs=refs, owners=owners,
                samples={digest(encode(r["trace"]["samples"])) for r in rows},
                clocks={digest(encode(e["token_times_ns"])) for r in rows for e in r["events"]})


def positive(x):
    return type(x) is int and x>0


def observation(o,i,events,ack):
    """All new observations are relative to A.start. All original clocks are spawn-relative."""
    a,b,t = events
    origin = a["clock_ns"]
    check(type(o) is dict and set(o)==MARKERS and type(o["schema"]) is type(o["index"]) is int and
          (o["schema"],o["index"],o["arm"])==(1,i,ARMS[i]),"receiver marker")
    for k in MARKERS-set(POINTS)-{"index","arm"}:
        check(positive(o[k]),"invalid observation counter")
    for name in POINTS:
        p = o[name]
        check(type(p) is dict and set(p)=={"begin_ns","end_ns","active_bytes","cached_bytes","peak_bytes"}
              and all(positive(v) or (k=="cached_bytes" and type(v) is int and v==0) for k,v in p.items())
              and p["active_bytes"]<=p["peak_bytes"]<=48<<30 and p["cached_bytes"]<=48<<30,
              "invalid allocator point")
    for k in ("resident_bytes","footprint_bytes"):
        check(o[k]<=o["peak_"+k]<=48<<30,"invalid lifetime watermark")
    pre,post,ev,cut,last = (o[k] for k in POINTS)
    clocks = [b["begin_ns"]-origin, pre["begin_ns"],pre["end_ns"],o["begin_ns"],o["end_ns"],
              post["begin_ns"],post["end_ns"],ev["begin_ns"],ev["end_ns"],
              o["existing_begin_ns"],o["existing_end_ns"],cut["begin_ns"],cut["end_ns"],
              b["first_ns"]-origin,b["end_ns"]-origin+b["final_audit_ns"],last["begin_ns"],
              last["end_ns"],o["vm_ns"],ack-origin]
    check(clocks==sorted(clocks) and post["end_ns"]<ev["begin_ns"] and cut["end_ns"]<b["first_ns"]-origin
          and (ARMS[i]=="base" or o["begin_ns"]<o["end_ns"]) and
          o["existing_begin_ns"]<o["existing_end_ns"],"observation clocks")
    peaks = [t["peak_mlx_bytes"],a["peak_mlx_bytes"],pre["peak_bytes"],post["peak_bytes"],
             ev["peak_bytes"],cut["peak_bytes"],b["peak_mlx_bytes"],last["peak_bytes"]]
    check(peaks==sorted(peaks) and all(positive(v) for v in peaks),"lifetime MLX reset")
    return dict(active_delta_bytes=post["active_bytes"]-pre["active_bytes"],
                freed_bytes=pre["cached_bytes"]-post["cached_bytes"],
                before_cached_bytes=pre["cached_bytes"],after_cached_bytes=post["cached_bytes"],
                action_ns=o["end_ns"]-o["begin_ns"],observed_ns=post["end_ns"]-pre["begin_ns"],
                existing_freed_bytes=ev["cached_bytes"]-cut["cached_bytes"],
                existing_active_delta_bytes=cut["active_bytes"]-ev["active_bytes"],
                existing_ns=o["existing_end_ns"]-o["existing_begin_ns"],
                peak_mlx_bytes=last["peak_bytes"],peak_resident_bytes=o["peak_resident_bytes"],
                peak_footprint_bytes=o["peak_footprint_bytes"])


def events_for(row,i,parent,clocks):
    events = [dict(e) for e in row["events"]]
    a,b,t = events
    receipt = a.pop("receiver_drain")
    for e,old,name in zip(events,parent["row"]["events"],NAMES,strict=True):
        def fixed(r):
            return {k:v for k,v in r.items() if k not in CHANGING}
        check(set(e)==A["EVENT"] and e["run"]==COMMANDS[i][1],"event fields or run")
        exact(fixed(e),fixed(old),"different output, digest, admission, scope or workload")
        times = e["token_times_ns"]
        key = digest(encode(times))
        check(type(times) is list and len(times)==len(e["ids"]) and times[0]==e["first_ns"] and
              times[-1]==e["last_ns"] and key not in clocks and 15<=e["ids"][0]<=24 and
              e["first_ns"]<=e["visible_ns"]<=times[1],"unbound callback or first visible digit")
        clocks.add(key)
        A["ordered"](times,"callback clock order")
        S["timing"](e,parent["refs"][name,False][1],row["elapsed_ns"])
        check(e["clock_ns"]==a["start_ns"] and e["done_ns"]==e["agents_end_ns"]==b["end_ns"] and
              e["agents_last_ns"]==b["last_ns"] and e["final_audit_ns"]==a["final_audit_ns"] and
              e["resume_ns"]==a["resume_ns"] and all(positive(e[k]) for k in CLOCKS-{"token_times_ns"}),
              "completion or common clocks")
    check(a["arrival_ns"]==b["arrival_ns"]==a["start_ns"],"background arrival")
    A["interruption"](events,D["mode"](COMMANDS[i]),None)
    check(t["end_ns"]<=a["resume_ns"]<a["token_times_ns"][8],"chat/agent handoff")
    return events,receipt


def process(parent,plan,pin,i,row,prior,seen,clocks,ctx=None):
    check(set(row)==set(parent["row"]) and type(row["index"]) is int and row["index"]==i and
          row["pin"]==pin and set(row["trace"])==H["TRACE"],"wrong process")
    start,end,elapsed,ack = (row[k] for k in ("started_ns","ended_ns","elapsed_ns","ack_ns"))
    check(all(map(positive,(start,end,elapsed,ack))) and prior<start<end and ack<elapsed<=640_000_000_000,
          "duration or overlap")
    trace = row["trace"]
    check(type(row["swap_before"]) is type(row["swap_after"]) is int and
          0<=row["swap_before"]==row["swap_after"] and trace["power_start"]==trace["power_end"]=="AC Power"
          and trace["elapsed_s"]==elapsed*1e-9 and trace["wall_s"]==(end-start)*1e-9,"power/swap/clock")
    events,receipt = events_for(row,i,parent,clocks)
    a,b,t = events
    origin = a["clock_ns"]
    stats = observation(receipt,i,events,ack)
    last = b["end_ns"]+a["final_audit_ns"]
    check(last<=ack and not trace["missed"],"audit or sampling gap")
    if ctx is not None:
        # Use the original combined validator with replayed forced and natural controls.
        full = A["process"](ctx,plan,pin,i,dict(row,events=events),prior,set(),dict(parent["refs"]),
                            dict(parent["owners"]),D["inputs"](ctx,32704))
        check(full["exact"]==2 and full["emitted"]==56 and full["ticket_ok"],"quality changed")
    proc = classic["process"](trace,COMMANDS[i],plan["binary_sha256"],last*1e-9)
    samples = trace["samples"]
    sig = digest(encode(samples))
    check(sig not in seen and samples and proc["sampled_below_12_gib"],"replayed samples or resident cap")
    seen.add(sig)
    at = [round(p["seconds"]*1e9) for p in samples]
    gap = max(y-x for x,y in zip([0]+at,at+[ack]))
    check(at[-1]<=ack+1000 and gap<=GAP and
          all(not p["rows"]["TOTAL"]["swapped_or_compressed_bytes"] for p in samples),
          "sampling interval or compression")
    def peak(u,v,minimum):
        points = [(classic["estimate"](x),z) for x,z in zip(samples,at) if u<=z<=v]
        check(len(points)>=minimum,"insufficient phase coverage")
        size,time = max(points)
        return dict(samples=len(points),peak_bytes=size,peak_ns=time)
    window = peak(b["start_ns"],b["end_ns"],4)
    prefill = peak(origin+receipt["after"]["end_ns"],origin+receipt["evaluated"]["begin_ns"],3)
    after = peak(b["first_ns"],b["end_ns"],1)
    total = peak(0,ack+1000,1)
    return dict(index=i,arm=ARMS[i],process=total,b_window=window,private_chunk=prefill,b_decode=after,
                max_gap_ns=gap,b_ttft_ns=b["first_ns"]-b["start_ns"],b_call_ns=b["end_ns"]-b["start_ns"],
                b_first_from_arrival_ns=b["first_ns"]-b["arrival_ns"],last_output_ns=b["last_ns"]-origin,
                done_ns=b["done_ns"]-origin,chat_visible_ns=t["visible_ns"]-t["arrival_ns"],
                agent_a_ns=a["end_ns"]-origin,elapsed_ns=elapsed,final_audit_ns=a["final_audit_ns"],
                required_bytes=b["admission"]["required"],retained_bytes=b["allocated_bytes"],**stats)


def pair(base,trial):
    check(base["arm"]=="base" and trial["arm"]=="clear","swapped arms")
    savings = {k:base[k]["peak_bytes"]-trial[k]["peak_bytes"] for k in ("process","b_window","private_chunk")}
    timing = {k:trial[k]-base[k] for k in TIMES}
    delta = {k:trial[k]-base[k] for k in PEAKS}
    gates = dict(stable=base["active_delta_bytes"]==trial["active_delta_bytes"]==base["freed_bytes"]==0,
                 pool=trial["freed_bytes"]>=SAVE,process=savings["process"]>=SAVE,
                 receiver=savings["b_window"]>=SAVE,peak=all(n<=0 for n in delta.values()),
                 time=all(100*trial[k]<=103*base[k] for k in TIMES))
    return dict(base=base["index"],clear=trial["index"],saved_bytes=savings,peak_change_bytes=delta,
                time_change_ns=timing,gates=gates,passed=all(gates.values()))


def analyze(parent,plan,pin,rows,ctx=None):
    check(digest(encode(plan))==pin and 0<len(rows)<=4,"plan pin or process count")
    seen,clocks = set(parent["samples"]),set(parent["clocks"])
    items = []
    prior = 0
    for i,row in enumerate(rows):
        if i:
            check(row["swap_before"]>=rows[i-1]["swap_after"],"decreasing system swap counter")
        items.append(process(parent,plan,pin,i,row,prior,seen,clocks,ctx))
        prior = row["ended_ns"]
    pairs = [pair(items[a],items[b]) for a,b in PAIRS if max(a,b)<len(items)]
    done = len(items)==4
    return dict(schema=1,pin=pin,complete=done,attempts=len(items),runs=items,pairs=pairs,
                emitted=56*len(items),active_matches=3*len(items),wrong_a=len(items),
                score={k:parent["refs"][k,False][1] for k in NAMES},
                interprocess_swapouts=[r["swap_before"]-p["swap_after"] for p,r in zip(rows,rows[1:])],
                mechanism_passed=done and all(p["passed"] for p in pairs),
                quality_passed=False,release_qualified=False)

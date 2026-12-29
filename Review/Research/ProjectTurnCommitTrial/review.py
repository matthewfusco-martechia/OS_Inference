"""Pinned registration and CPU replay. No SDK, model, tokenizer or device."""
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NS=10**9
LIMIT=12<<30
CHILD=120
SERIES=1200
PINS={
    "Research/ProjectTurnCommitTrial/reader.py":"4bc523f60fa92f6e796f5ce4e0e0427d14c0c0857418a70174273fb62cdb4e8e",
    "scripts/project/campaign.py":"63bbb95d1e0add8dac04a3f9f905aa27c153b0b4589724424deaf75ef257178e",
    "scripts/project/report.py":"f7dddd78d02c1e6f4f833052a5054fdb8159423aedfbdf4d68bff75f113cdc93",
    "scripts/project/verify.py":"f9bc231eddc25c3961ede3b296646b96e2eeaf078a12aabd38272bfe3257c64b",
    "scripts/project/workload.py":"b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841",
    "scripts/project/support.py":"44577168cb5936ff7b20f0a2dfa3c9f86338138e5ee9a9b8814b8d4ceb89dc51",
    "scripts/context_capacity.py":"6df7765e45d072b37ec7910f9cde8e01ceaed385d15f70bd3ba0d83e528161ef",
    "scripts/compare.py":"dbb6a2e72cdf40174600d372c1b3785efcde3228e586e655cd2d212b280a9e59",
    "scripts/resident_memory.py":"a6774886d647e15e930ff9ed9b3c97272a9bac0419922733ff3bcc29a102a382",
    "scripts/weight_residency.py":"2c24c24ab29bf2abe7c78f83be84035cd802b7a731ebf06c87f8117205745dd4",
}
PHASES="setup model binary guard load launch sampling process output answer state write final interrupted".split()


def check(x,msg):
    if not x:
        raise ValueError(msg)


def sha(raw):
    return sha256(raw).hexdigest()


def enc(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def same(a,b,why):
    check(enc(a)==enc(b),why)


def read(p,pin=None):
    check(p.resolve()==p and p.is_file() and 0<p.stat().st_size<=2<<20,"unsafe evidence")
    data=p.read_bytes()
    check(pin is None or sha(data)==pin,"input digest")
    return data


def put(path,data):
    with path.open("xb") as f:
        f.write(enc(data))
        f.flush()
        os.fsync(f.fileno())


for name,h in PINS.items():
    read(ROOT/name,h)
R=runpy.run_path(str(HERE/"reader.py"))
W,P,S,REF=(R[k] for k in ["W","P","S","REFERENCE"])
classic=runpy.run_path(str(ROOT/"scripts/project/report.py"))
parse=classic["parse"]
COMMAND=[S["CLI"][0],S["FIXTURE"].name,*S["CLI"][2:]]
JOBS=[dict(index=i,on=on,audit=audit,challenge=(i==2),pair=0 if i<3 else 1+(i-3)//2)
      for i,(on,audit) in enumerate(W["ORDER"][:2]+[(True,True)]+W["ORDER"][2:])]


def plan(build):
    return dict(schema=1,study="turn-window-01",build=R["validate"](build),
                parent=P["plan"](build["binary"],R["HOST"]),follow_pin=W["PLAN"],follow_evidence=W["DATA"],
                window=R["WINDOW_PIN"],core=W["CORE"],base_stage=W["STAGE"],
                files={**PINS,**{n:sha(read(HERE/n)) for n in ("review.py","pilot.py")}},
                command=COMMAND,jobs=JOBS,power="AC Power",swapouts=0,child_s=CHILD,series_s=SERIES,
                sampled_below=LIMIT,min_samples=2,poll_s=.75,max_gap_s=1.5,misses=0,
                idle_min=65,gpu_max=15,load_tries=3,mono_tolerance_ns=10_000_000,
                api_wins=5,by_order=dict(api_ns=20_000_000,post_stop_ns=20_000_000,api_pct=5,
                    protect=["visible","stop","native","series_stop","series_api"]),
                label="private synchronous completion diagnostic",release_eligible=False)


def clock(s,origin=None):
    check(set(s)=={"monotonic_ns","unix_ns","power","swapouts_pages"} and s["power"]=="AC Power"
          and all(type(s[k]) is int and s[k]>0 for k in ("monotonic_ns","unix_ns"))
          and type(s["swapouts_pages"]) is int and s["swapouts_pages"]>=0,"host clock")
    if origin:
        dm=s["monotonic_ns"]-origin["monotonic_ns"]
        check(s["swapouts_pages"]==origin["swapouts_pages"] and 0<dm<=SERIES*NS
              and abs(s["unix_ns"]-origin["unix_ns"]-dm)<NS//10,"swap, sleep or deadline")


def ready(load):
    return (type(load) is dict and set(load)=={"gpu_busy_pct","cpu_idle_pct"}
            and type(load["gpu_busy_pct"]) is int and 0<=load["gpu_busy_pct"]<=15
            and type(load["cpu_idle_pct"]) is list and len(load["cpu_idle_pct"])==2
            and all(type(v) is int and 65<=v<=100 for v in load["cpu_idle_pct"]))


def answers(result,job):
    """Never normalize a challenge into the ordinary timing screen."""
    copy_result=copy.deepcopy(result)
    first,second=copy_result,copy_result["warm"]
    warm=second["window"]
    roots=warm.pop("post_roots")
    start,end=warm.pop("post_begin_ns"),warm.pop("post_end_ns")
    entry,post=warm.pop("entry_mono_ns"),warm.pop("post_mono_ns")
    check(type(entry) is type(post) is int and 0<entry<post and
          abs((post-entry)-(warm["start_offset_ns"]+end))<=10_000_000,"clock anchor")
    check(type(roots) is list and len(roots)==2 and roots[0]!=roots[1]
          and all(type(v) is str and len(v)==64 and v!="0"*64 and set(v)<=set("0123456789abcdef")
                  for v in roots),"missing post-return state")
    check(type(start) is type(end) is int and warm["api_return_ns"]<=start<end,"hash clocks")
    times=[]
    for i,turn in enumerate((first,second)):
        r=turn["window"]
        challenge=job["challenge"] and i==0
        same(r.pop("challenge"),int(challenge),"challenge")
        prev=turn["phase"]["elapsed_ns"]
        check(type(turn["phys_footprint_peak_bytes"]) is int and 0<turn["phys_footprint_peak_bytes"]<LIMIT,
              "lifetime footprint")
        check(all(type(turn[k]) in (float,int) for k in ("ttft_s","first_text_s","decode_tps")),
              "token clock types")
        visible=round(turn["first_text_s"]*NS)
        if challenge:
            # Independently verify a real one-to-two continuation in the four-ID parent.
            same({k:r[k] for k in r if k not in ("stop_id","start_offset_ns","stop_ns",
                                                "api_return_ns","active_sha256")},
                 dict(requested=1,eligible=0,initial=1,submitted=5,waited=4,active=16388),"refill")
            check(type(r["start_offset_ns"]) is int and r["start_offset_ns"]==0 and
                  type(r["stop_id"]) is int and r["stop_id"] in (151643,151645) and
                  type(r["stop_ns"]) is type(r["api_return_ns"]) is int and
                  visible<=r["stop_ns"]<=prev["native_return"]<=r["api_return_ns"],"challenge clock")
        else:
            W["inspect_turn"](r,warm=bool(i),requested=job["on"],audit=job["audit"],
                              visible_ns=visible,native_ns=prev["native_return"])
        if job["audit"]:
            same(r["active_sha256"],roots[i],"direct vs post-return digest")
        if i==0:
            # The original rate spans exactly three delivered-ID intervals.
            check(turn["decode_tps"]>0 and
                  round((turn["ttft_s"]+3/turn["decode_tps"])*NS)<=r["stop_ns"]+1,"late final ID")
        times.append(dict(visible_ns=visible,stop_ns=r["stop_ns"],native_ns=prev["native_return"],
                          post_stop_ns=prev["native_return"]-r["stop_ns"],
                          post_native_ns=r["api_return_ns"]-prev["native_return"],
                          api_ns=r["api_return_ns"],stop_id=r["stop_id"]))
    check(times[0]["api_ns"]<=warm["start_offset_ns"],"overlapping turns")
    base=copy.deepcopy(copy_result)
    del base["window"],base["warm"]["window"]
    P["validate"](base,REF,"phase")
    return (dict(times=times,roots=roots,hash_ns=end-start,post_end_ns=warm["start_offset_ns"]+end,
                 entry_mono_ns=entry,post_mono_ns=post,
                 series_stop_ns=warm["start_offset_ns"]+warm["stop_ns"],
                 series_api_ns=warm["start_offset_ns"]+warm["api_return_ns"]),
            None if job["challenge"] else copy_result)


def validate(row,job,plan,origin,previous,prev_ns,anchor):
    check(set(row)==set(("job binary previous start end before spawn_ns reaped_ns trace peak_rss "
                        "resident exit result launch_mono_ns reap_mono_ns").split()),"event shape")
    same(row["job"],job,"schedule")
    binary=plan["build"]["binary"]
    check(row["previous"]==previous and row["binary"]==binary and ready(row["before"])
          and type(row["exit"]) is int and row["exit"]==0,"event link")
    clock(row["start"],origin)
    clock(row["end"],origin)
    s,f=row["spawn_ns"],row["reaped_ns"]
    check(type(s) is type(f) is int and prev_ns<row["start"]["monotonic_ns"]<=s<f<=row["end"]["monotonic_ns"]
          and f-s<=CHILD*NS and row["end"]["monotonic_ns"]-row["start"]["monotonic_ns"]<=CHILD*NS,
          "child span")
    check(type(row["resident"]) is list and len(row["resident"])==2 and
          all(type(v) is int and 0<v<LIMIT for v in [row["peak_rss"],*row["resident"]]),"resident limit")
    view,ordinary=answers(row["result"],job)
    launch,reap=row["launch_mono_ns"],row["reap_mono_ns"]
    check(type(launch) is type(reap) is int and 0<launch<view["entry_mono_ns"]<view["post_mono_ns"]<reap
          and abs(reap-launch-(f-s))<=10_000_000,"process time anchors")
    current=[view["roots"],[t["stop_id"] for t in view["times"]]]
    if anchor is not None:
        same(current,anchor,"control state or stop")
    trace=row["trace"]
    check(set(trace)==set(("command binary_sha256 attempted samples missed power_start power_end "
                          "swapouts elapsed_s wall_s sampled_peak_bytes").split()),"trace")
    stats=classic["process"](trace,COMMAND,binary,view["post_end_ns"]/NS)
    check(stats["power"]=="AC Power" and stats["samples"]>=2 and trace["missed"]==[]
          and stats["sampled_below_12_gib"] and round(stats["elapsed_s"]*NS)==f-s,"sampling")
    ticks=[0]+[x["seconds"] for x in trace["samples"]]+[stats["elapsed_s"]]
    check(all(b-a<=1.5 for a,b in zip(ticks,ticks[1:])),"poll gap")
    view.update(index=job["index"],sampled_peak_bytes=stats["sampled_peak_bytes"],
                child_ns=f-s,launch_to_entry_ns=view["entry_mono_ns"]-launch,
                post_to_reap_ns=reap-view["post_mono_ns"])
    return view,current,ordinary


def load(folder,pin):
    raw=read(folder/"plan.json",pin)
    doc=parse(raw)
    check(raw==enc(plan(doc["build"])),"registration mismatch")
    return doc


def review(folder,pin,evidence=None,partial=False):
    folder=Path(folder).absolute()
    check(folder.resolve()==folder and folder.is_dir(),"root")
    doc=load(folder,pin)
    hashes={"plan.json":pin}
    def pull(name):
        b=read(folder/name)
        obj=parse(b)
        check(enc(obj)==b,"noncanonical record")
        hashes[name]=sha(b)
        return obj
    origin=pull("started.json")
    clock(origin)
    prev=hashes["started.json"]
    last=origin["monotonic_ns"]
    views,ordinary=[],[]
    anchor=None
    for job in JOBS:
        name="%02d.json"%job["index"]
        if not (folder/name).exists():
            break
        row=pull(name)
        item,anchor,clean=validate(row,job,doc,origin,prev,last,anchor)
        views.append(item)
        if clean is not None:
            ordinary.append(clean)
        prev=hashes[name]
        last=row["end"]["monotonic_ns"]
    failure=None
    complete=(folder/"closed.json").exists()
    if complete:
        tail=pull("closed.json")
        check(len(views)==len(JOBS) and set(tail)=={"pin","previous","end"}
              and tail["pin"]==pin and tail["previous"]==prev,"unclosed or short series")
        clock(tail["end"],origin)
        check(tail["end"]["monotonic_ns"]>last,"short release clock")
    else:
        check(partial,"expected a closed series")
        if (folder/"failure.json").exists():
            failure=pull("failure.json")
            check(set(failure)=={"pin","index","phase","exit","peak","sample_count","previous"}
                  and failure["phase"] in PHASES and failure["pin"]==pin and failure["previous"]==prev
                  and type(failure["index"]) is int and failure["index"]==len(views)
                  and all(type(failure[k]) is int and failure[k]>=0 for k in ("peak","sample_count"))
                  and (failure["exit"] is None or type(failure["exit"]) is int),"bad failure")
        else:
            failure={"phase":"unsealed interruption","index":len(views)}
    check({p.name for p in folder.iterdir()}==set(hashes),"unexpected record")
    stamp=sha(enc(hashes))
    check(evidence is None or stamp==evidence,"external evidence digest")
    output=dict(pin=pin,evidence_sha256=stamp,complete=complete,failure=failure,expected=len(JOBS),
                verified=len(views),attempts=views,release_eligible=False,original_gate_pass=False)
    if complete:
        trial=W["screen"](ordinary)
        output.update({k:trial[k] for k in ("api_wins","service_signal","pairs","visible_misses_by_arm")})
        output.update(active_pairs=2,correct_stops=len(views)*2,
                      verified_post_return_roots=2*len(views),longer_continuation_verified=True)
        output["timed_mean_ms"]={}
        for mode,name in [(False,"stock"),(True,"one_initial")]:
            group=[v for v,j in zip(views,JOBS) if not j["audit"] and j["on"]==mode]
            def mean(ns):
                return round(sum(ns)/(len(group)*1_000_000),6)
            output["timed_mean_ms"][name]={
                **{key[:-3]:mean(v["times"][1][key] for v in group) for key in
                   ("visible_ns","stop_ns","post_stop_ns","native_ns","post_native_ns","api_ns")},
                **{key[:-3]:mean(v[key] for v in group) for key in
                   ("launch_to_entry_ns","series_stop_ns","series_api_ns","hash_ns","post_to_reap_ns","child_ns")}}
    return output,hashes

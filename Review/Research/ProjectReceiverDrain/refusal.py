"""Verify a single stopped baseline without continuing or scoring a broken pair."""
import runpy
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
PLAN="f4b96c37b39694300baa30f4b2147c395a8af80dd429b403e6abad170211cad5"
ROW="d3efc30c3c5afc29137292fa8fa20878d2880d74ee2ad264448b1a1db2453a20"
D=runpy.run_path(str(HERE/"study.py"))
M=D["M"]
check=M["check"]


def rejected(parent,plan,row,context):
    """Keep the original veto. Distinguish a new over-limit sample from an empty or reused trace."""
    check(M["ARMS"][0]=="base" and plan["rule"]["exclusive_bytes"]==12<<30,"wrong receiver rule")
    trace=row["trace"]
    samples=trace["samples"]
    check(samples and M["digest"](M["encode"](samples)) not in parent["samples"],"reused samples")
    try:
        M["analyze"](parent,plan,PLAN,[row],context)
    except ValueError as e:
        if str(e)!="replayed samples or resident cap":
            raise
    else:
        raise ValueError("original process veto no longer fires")
    events,marks=M["events_for"](row,0,parent,set(parent["clocks"]))
    a,b,_=events
    counted=M["classic"]["process"](trace,M["COMMANDS"][0],plan["binary_sha256"],
                                      (b["end_ns"]+a["final_audit_ns"])*1e-9)
    values=[M["classic"]["estimate"](sample) for sample in samples]
    high=[i for i,x in enumerate(values) if x>=M["LIMIT"]]
    check(counted["sampled_below_12_gib"] is False and counted["samples"]==78 and high==[74] and
          max(values)==12892867056 and not counted["missed_polls"] and counted["swapouts"]==0,
          "different high-water observation")
    instant=round(samples[high[0]]["seconds"]*1e9)
    origin=a["clock_ns"]
    check(instant==59787875000 and b["start_ns"]<=instant<b["first_ns"],
          "process maximum no longer in the receiver prefill interval")
    in_chunk=origin+marks["after"]["end_ns"]<=instant<=origin+marks["evaluated"]["begin_ns"]
    return dict(reason="resident cap",arm="base",processes_observed=1,complete_pairs=0,
                candidate_started=False,pending=[1,2,3],samples=len(samples),over_limit=len(high),
                peak_bytes=max(values),excess_bytes=max(values)-M["LIMIT"],
                during_b_before_first_callback=True,within_private_chunk=in_chunk,
                original_veto=True,unscored=True,release_qualified=False)


def review(folder,pin,tokenizer):
    folder=Path(folder)
    check(pin==PLAN and folder.resolve()==folder and
          {p.name for p in folder.iterdir()}=={"plan.json","00.started","00.json"} and
          all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),"wrong exclusion set")
    check((folder/"00.started").read_bytes()==(PLAN+"\n").encode(),"unbound launch")
    data=(folder/"00.json").read_bytes()
    check(sha256(data).hexdigest()==ROW,"changed rejected record")
    context=M["S"]["context"](M["ROOT"],tokenizer)
    parent=M["parent"](context)
    return rejected(parent,D["registered"](folder,PLAN,parent),M["parse"](data),context)

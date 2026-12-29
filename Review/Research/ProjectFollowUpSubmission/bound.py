"""Host-only supplement to sealed compile-02. No dispatch, command repair or new verdict."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"ProjectFollowUpCompile"
PUBLISHED = HERE.parents[1]/"docs/prefill/project-cycle2/evidence/compile-02"
PIN = "c6a139887eb3e4bdae5b854a33b53107cda4479a2de6e6eefdacf224b0689c00"
SEAL = "90329eacb2f9f92c7d0f18679b041f135d5d8abf920d736125c541274ebb352f"
INDEX = "2d53b6407ab89a337c144fd15067cef0ce187e28a84de3567a7c468573788e5d"
SCRIPTS = {"follow.py":"598bff4ccc22b4be1cfc8774cbca53a26f3abfb57825532614d00b2dae0fc1db",
           "stage.py":"9cc8caa656df3524ba98ab52e6470afb187aad33dd2849797d03c150bb91a445",
           "Trace.h":"499aaa161334fbbefff6d88037ba96842b2379ab0d2f6681670705f74e83f182"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path, pin):
    require(path.resolve()==path and path.is_file() and 0<path.stat().st_size<2**21, "unsafe input")
    data=path.read_bytes()
    require(sha256(data).hexdigest()==pin, "identity mismatch")
    return data


for name,pin in SCRIPTS.items():
    checked(SOURCE/name,pin)
P = runpy.run_path(str(SOURCE/"follow.py"))
FAMILIES = {1:"split_k", 2:"split_sum", 3:"qmm32"}


def union(intervals,lo,hi):
    """Nanoseconds in the union clipped to [lo,hi). Charge overlapping calls once."""
    cursor=lo
    total=0
    for start,end in sorted(intervals):
        a,b=max(start,cursor),min(end,hi)
        if b>a:
            cursor=b
            total+=b-a
    return total


def host(row):
    obs=P["inspect"](row)
    require(obs and obs["expected_families"] and obs["creation_outside_gpu_ns"] is None,
            "unexpected original scope")
    trace=row["trace"]
    stamp=row["result"]["warm"]["phase"]["elapsed_ns"]
    lo,hi=stamp["graph"],stamp["predicted"]
    commands=trace["commands"]
    require(len(commands)==69 and all(c[0]==1 for c in commands),"missing or pending command")
    # Preserve equal nonzero device times on zero-dispatch commands as unresolved.
    # They still have a submission and callback. Do not assign them any GPU duration.
    equal=zero=dispatches=0
    for _,n,s,a,b,c in commands:
        require(lo<=s<hi and s<=a<=b<=c and a>0 and (a<b or n==0),"unexpected command clocks")
        equal+=int(a==b)
        zero+=int(n==0)
        dispatches+=n
    require((zero,dispatches)==(29,967) and equal==obs["incomplete_gpu"],"changed work or clock class")
    ordered=sorted(commands,key=lambda v:v[2])
    first=ordered[0][2]
    envelopes=[(s,c) for _,_,s,_,_,c in ordered]
    # Use all submission-to-callback envelopes, including those with incomplete clocks.
    calls=trace["calls"]
    require(all(op!=4 for _,op,*_ in calls),"unexpected cache erase")
    setup=[(a,b) for t,op,_,a,b in calls if t==2 and op<4]
    require(setup and all(lo<=a<=b<=first for a,b in setup),"creation outside pre-submit window")
    charged=union(setup,lo,hi)
    occupied=union(envelopes,lo,hi)
    intersect=occupied+charged-union(envelopes+setup,lo,hi)
    require(intersect==0 and charged==obs["creation_union_ns"]==union(setup,lo,first),
            "host interval disagreement")
    # The inner driver API is unlabelled. Assign only when nested unambiguously.
    builds=[(f,a,b) for t,op,f,a,b in calls if t==2 and op==1]
    require(sorted(f for f,_,_ in builds)==sorted(FAMILIES),"unexpected library set")
    direct={f:[] for f in FAMILIES}
    for t,op,f,a,b in calls:
        if t!=2:
            continue
        if op==5:
            owners=[k for k,start,end in builds if start<=a<=b<=end]
            require(len(owners)==1 and f==0,"ambiguous driver interval")
            direct[owners[0]].append((a,b))
        else:
            require(f in FAMILIES and op in (1,2,3),"unattributed setup")
            if op!=1:
                direct[f].append((a,b))
    for f,spans in direct.items():
        require(len(spans)==3 and all(trace["requests"][t][f]==0 for t in (0,1)) and
                sorted((t,op) for t,op,k,*_ in calls if k==f)==[(2,1),(2,2),(2,3)],
                "unverified first-use family")
    by={FAMILIES[f]:union(spans,lo,first) for f,spans in direct.items()}
    total=union([span for spans in direct.values() for span in spans],lo,first)
    require(sum(by.values())==total<=charged,"ambiguous parallel direct intervals")
    return dict(visible_ns=obs["visible_ns"],commands=len(ordered),counted_dispatches=dispatches,
                zero_dispatch_commands=zero,equal_gpu_stamps_incomplete=equal,
                graph_ns=lo,first_submit_stamp_ns=first,last_creation_end_ns=max(b for _,b in setup),
                graph_to_submit_ns=first-lo,creation_before_submit_ns=charged,
                creation_vs_envelope_intersection_ns=intersect,command_envelope_union_in_prediction_ns=occupied,
                direct_before_submit_ns=total,direct_by_family_ns=by)


def replay(folder=None):
    folder=PUBLISHED/"data" if folder is None else Path(folder).absolute()
    require(folder.resolve()==folder and folder.is_dir(),"unsafe folder")
    parent=P["replay"](folder,PIN,SEAL)
    plan=json.loads(checked(folder/"plan.json",PIN))
    require(plan["scripts"]==SCRIPTS and parent["threshold_crossed"] is None and
            parent["uncovered_difference_ns"] is None and not parent["promotion"] and
            not parent["aligned_pass"],"original verdict")
    if folder==PUBLISHED/"data":
        index=json.loads(checked(PUBLISHED/"index.json",INDEX))
        require(index["study"]==dict(kind="follow-compile",pin=PIN,evidence=SEAL,stopped=False)
                and checked(PUBLISHED/"verified.json",index["report_sha256"])==P["compact"](parent)+b"\n",
                "published replay disagrees")
    rows=list(map(json.loads,checked(folder/"rows.jsonl",SEAL).splitlines()))
    first,middle,last=rows
    require([r["arm"] for r in rows]==["phase","stock","phase"] and middle["trace"] is None and
            first["trace"]["requests"]==last["trace"]["requests"],"cohort mismatch")
    a,b=host(first),host(last)
    diff={k:a[k]-b[k] for k in ("visible_ns","graph_to_submit_ns","creation_before_submit_ns",
                                 "direct_before_submit_ns")}
    diff["direct_by_family_ns"]={k:a["direct_by_family_ns"][k]-b["direct_by_family_ns"][k]
                                 for k in FAMILIES.values()}
    require([a["equal_gpu_stamps_incomplete"],b["equal_gpu_stamps_incomplete"]]==[10,19] and
            diff["visible_ns"]==parent["visible_difference_ns"],"clock census")
    return dict(schema=1,scope="compile-02_26_new_rows_16388_reused_host_only",
                pin=PIN,evidence_sha256=SEAL,first=a,
                stock_visible_ns=round(middle["result"]["warm"]["first_text_s"]*1e9),last=b,
                first_minus_last=diff,original_gap_ns=parent["missing_gate_ns"],
                original_threshold_crossed=parent["threshold_crossed"],original_aligned_pass=False,
                gpu_overlap_ns=None,causal_savings_ns=None,zero_reuse_8192_or_32704_credit=False,
                priming_eligible=False,promotion=False)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=Path,help="optional identical sealed compile-02 data directory")
    print(json.dumps(replay(cli.parse_args().folder),sort_keys=True,indent=2,allow_nan=False))

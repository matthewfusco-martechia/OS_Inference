"""Secondary checks on a future independently authenticated pilot. Offline only."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
SRC="df33d826032ac0ceaa5eed59b79b3d0db63f092cdfc7da85848f5790431ce3b7"
stage=HERE/"stage.py"
if stage.resolve()!=stage or sha256(stage.read_bytes()).hexdigest()!=SRC:
    raise ValueError("source generator changed")
D=runpy.run_path(str(stage))
A,B,check=D["A"],D["B"],D["require"]
same,NS=A["same"],A["NS"]
# Keep the very first physical attempt. Direct audits run afterwards to
# avoid turning state verification into an implicit shader warm-up.
JOBS=[dict(index=i,on=False,ready=bool(flag),audit=i>=4,challenge=False,
           pair=1+i//2 if i<4 else 0) for i,flag in enumerate((0,1,1,0,0,1))]
GAP=124070542
TARGET=300000000


def proposal():
    return dict(scope="first-turn-ready-16k",stage=D["STAGE"],source=SRC,
        review=D["sha"](Path(__file__).read_bytes()),parent=D["context"](),
        input_parent=A["W"]["PLAN"],input_evidence=A["W"]["DATA"],jobs=JOBS,
        flags=[D["options"](j["ready"],j["audit"]) for j in JOBS],target_exclusive_ns=TARGET,
        direct_min_ns=GAP,worker_ns=2*NS,child_s=120,series_s=1200,
        sampled_exclusive_bytes=A["LIMIT"],launch=False,release=False)


def setup(calls,family,turn,start,end):
    named=[(t,op,a,b) for t,op,f,a,b in calls if f==family]
    check([t for t,_,_,_ in named]==[turn]*3 and [op for _,op,_,_ in named]==[1,2,3],
          "wrong creation phase or family")
    (_,_,a,b),(_,_,c,d),(_,_,e,f)=named
    check(start<=a<b<=c<d<=e<f<=end,"wrong creation bounds")
    nested=[(x,y) for t,op,h,x,y in calls if t==turn and op==5 and h==0 and a<=x<y<=b]
    check(len(nested)==1,"missing or duplicate source API")
    return [*nested,(c,d),(e,f)]


def event(record,job,document,origin,previous,previous_end,anchor):
    """Consume the TurnCommitTrial event schema with only two extra warm phase keys."""
    raw=deepcopy(record)
    t=raw["result"]
    first,follow=t,t["warm"]
    phase=follow["phase"]
    r,g=phase.pop("ready"),phase.pop("metal")
    v,state,_=A["validate"](raw,job,document,origin,previous,previous_end,anchor)
    f,w=v["times"]
    active=job["ready"]
    inspected=B["P"]["inspect"](dict(raw,trace=g,arm="phase"))
    check(inspected["expected_families"],"missing requests")
    expected=deepcopy(D["REQUESTS"])
    expected[1][3]=int(active)
    same(g["requests"],expected,"changed MLX calls")
    keys="enabled startup_ns offer_ns begin_ns end_ns join_begin_ns joined_ns until_ns jobs calls hits same stray cpu_ns"
    check(set(r)==set(keys.split()) and r["enabled"] is active and
          all(type(x) is int and x>=0 for k,x in r.items() if k not in ("enabled","cpu_ns")),
          "worker schema")
    same([r[k] for k in ("jobs","calls","hits","same","stray")],
         [1,81,81,81,0] if active else [0,81,80,0,0],"lookup or submit changed")
    cpu=r["cpu_ns"]
    check(B["P"]["vector"](cpu,6) and cpu[0]==0 and cpu==sorted(cpu) and cpu[-1]>0,
          "process work")
    sep=g["between_ns"]
    offer,lo,hi,j,k=(r[a+"_ns"] for a in ("offer","begin","end","join_begin","joined"))
    check(sep==follow["window"]["start_offset_ns"] and
          0<r["startup_ns"]<=v["launch_to_entry_ns"]+10_000_000 and
          f["visible_ns"]<=offer<=f["stop_ns"]<=f["native_ns"]<=f["api_ns"]<=sep and
          sep<=j<=k<=sep+g["calibration_ns"][1] and
          v["post_end_ns"]<=r["until_ns"]<=sep+g["stop_ns"] and
          g["stop_ns"]+sep+v["launch_to_entry_ns"]<=v["child_ns"]+10_000_000,
          "uncharged preparation or inconsistent turns")
    check((offer<=lo<hi<=k and hi-offer<=2*NS) if active else lo==hi==0,"worker deadline")
    commands=g["commands"]
    mark=phase["elapsed_ns"]
    check(len(commands)==69 and sum(x[1] for x in commands)==967 and
          sum(x[1]==0 for x in commands)==29 and
          all(status==1 and mark["graph"]<=s<=mark["predicted"] and
              ((op==0 and a==b==0) or s<=a<=b<=c and a>0 and (a<b or op==0))
              for status,op,s,a,b,c in commands),"host submission evidence")
    stamp=min(x[2] for x in commands)
    calls=g["calls"]
    check(not any(op==4 for _,op,*_ in calls),"cache erased")
    # No second unrelated MLX compiler request while the GPU decoder owns KV.
    check(all(b<=offer or (active and a>=lo and b<=hi) for t,op,h,a,b in calls if t==1),
          "unbound first-turn work")
    check(sum(t==1 and b>offer for t,op,h,a,b in calls)==4*int(active) and
          sum(t==2 for t,op,h,a,b in calls)==12-4*int(active),"changed creation count")
    intervals=[setup(calls,i,2,mark["graph"],stamp) for i in (1,2)]
    op=setup(calls,3,1,lo,hi) if active else setup(calls,3,2,mark["graph"],stamp)
    direct=sum(b-a for a,b in op)
    merged=sum(intervals,[]) + ([] if active else op)
    check(B["union"](merged,mark["graph"],stamp)==sum(b-a for a,b in merged),
          "ambiguous driver times")
    covered=B["union"](op,offer,f["native_ns"]) if active else 0
    left=r["startup_ns"]
    view=dict(index=job["index"],ready=active,audit=job["audit"],startup_ns=left,
        first_id_ns=round(first["ttft_s"]*NS),first_text_ns=f["visible_ns"],first_stop_ns=f["stop_ns"],
        first_api_ns=f["api_ns"],idle_ns=sep-f["api_ns"],until_follow_ns=sep,
        worker_ns=hi-lo,worker_direct_ns=direct if active else 0,native_window_direct_ns=covered,
        wait_ns=k-j,follow_direct_ns=0 if active else direct,
        submit_ns=stamp,follow_id_ns=round(follow["ttft_s"]*NS),follow_text_ns=w["visible_ns"],
        follow_stop_ns=w["stop_ns"],follow_native_ns=w["native_ns"],follow_api_ns=w["api_ns"],
        full_first_text_ns=left+f["visible_ns"],full_first_api_ns=left+f["api_ns"],
        full_visible_ns=left+sep+w["visible_ns"],full_stop_ns=left+sep+w["stop_ns"],
        full_api_ns=left+v["series_api_ns"],hash_ns=v["hash_ns"],post_to_reap_ns=v["post_to_reap_ns"],
        launch_to_entry_ns=v["launch_to_entry_ns"],launch_to_stop_ns=v["launch_to_entry_ns"]+sep+w["stop_ns"],
        child_ns=v["child_ns"],process_cpu_ns=cpu[-1],sampled_peak_bytes=v["sampled_peak_bytes"],
        lifetime_bytes=max(first["phys_footprint_peak_bytes"],follow["phys_footprint_peak_bytes"]),
        rss_bytes=raw["peak_rss"],incomplete_gpu=inspected["incomplete_gpu"],gpu_overlap_ns=None)
    return view,state


def compare(a,b):
    check(a["ready"] is False and b["ready"] is True and not (a["audit"] or b["audit"]),
          "mismatched timing arms")
    # Candidate overlap gets credit only for direct host calls inside the
    # first native window, and only up to the control's actual direct cost.
    cut=("submit_ns","follow_text_ns","full_visible_ns","full_stop_ns","full_api_ns","launch_to_stop_ns")
    guard=("first_id_ns","first_text_ns","first_stop_ns","first_api_ns","full_first_text_ns",
           "full_first_api_ns","idle_ns","follow_stop_ns","follow_api_ns","child_ns","process_cpu_ns",
           "sampled_peak_bytes","lifetime_bytes","rss_bytes")
    savings={k:a[k]-b[k] for k in cut+guard}
    limited=min(a["follow_direct_ns"],b["native_window_direct_ns"],*(savings[k] for k in cut))
    misses=a["follow_text_ns"]>=TARGET
    pass_pair=misses and b["follow_text_ns"]<TARGET and limited>=GAP and all(savings[k]>=0 for k in guard)
    return dict(stock=a["index"],candidate=b["index"],control_miss=misses,
                protected_delta=savings,signal_bound_ns=limited,pair_signal=pass_pair)


def evaluate(records,document,origin):
    """Require independently authenticated complete exported events and proposal.
    The collector is responsible for its own external seal, build and terminal.
    """
    same(document["proposal"],proposal(),"proposal changed")
    check(type(records) is list and len(records)==len(JOBS),"incomplete fixed series")
    A["clock"](origin)
    last=origin["monotonic_ns"]
    previous=A["sha"](A["enc"](origin))
    anchor=None
    views=[]
    for raw,job in zip(records,JOBS):
        view,anchor=event(raw,job,document,origin,previous,last,anchor)
        views.append(view)
        previous=A["sha"](A["enc"](raw))
        last=raw["end"]["monotonic_ns"]
    pairs=[compare(views[i],views[j]) for i,j in ((0,1),(3,2))]
    return dict(attempts=views,pairs=pairs,covered_signal=all(x["pair_signal"] for x in pairs),
                causal_gain_ns=None,original_pass=False,dispatch=False,fresh_credit=False,release=False)

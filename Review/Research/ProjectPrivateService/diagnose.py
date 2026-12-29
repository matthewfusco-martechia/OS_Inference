"""Synthetic published evidence and source-level physical geometry only."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent
BANK=HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
S=runpy.run_path(str(HERE/"study.py"))
check=S["check"]
PINS={"w-screen-8192-02":"fc92438d120e6f797efa71448b9c757e73a1937ac2cc136d56b2ace3e9f21ff4",
      "w-screen-32704-01":"1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba",
      "s-screen-8192-01":"342ac039965dcd3407d09560e0c22705598a735d56d02141f8ef54306c3ed39a"}


def pinned(f,pin):
    raw=f.read_bytes()
    check(f.resolve()==f and sha256(raw).hexdigest()==pin,"wrong published input")
    return json.loads(raw)


def panel(name):
    path=BANK/name
    index=pinned(path/"index.json",PINS[name])
    pins=index["files"]
    def load(k):
        return pinned(path/"data"/k,pins[k])
    p=load("plan.json")
    report=load("verified.json")
    check(report["summary"]["complete"] and not index["study"]["stopped"] and
          pins["verified.json"]==index["report_sha256"] and
          report["pin"]==pins["plan.json"]==index["study"]["pin"] and
          load("registry.json")==dict(schema=1,pin=report["pin"],report_sha256=pins["verified.json"],
              files={f"{i:02}.json":pins[f"{i:02}.json"] for i in range(16)}),"incomplete archive")
    ref=p["controls"][2]
    n=p["n"]
    rows=S["NROWS"][n]
    check(p["host"]["device"]=="Apple M5 Pro" and len(report["runs"])==16,"wrong host")
    idle,loaded,delta,evals=[],[],[],[]
    for i,verified in enumerate(report["runs"]):
        raw=load(f"{i:02}.json")
        e,=raw["events"]
        c=e["chat"]
        prior=raw["marker"]["preload"]
        expected=dict(allocated_bytes=512*46080,reused=0,**ref)
        check(raw["pin"]==report["pin"] and raw["index"]==i and
              raw["arm"]==verified["arm"]==p["arms"][i] and
              verified["command"]==p["commands"][i]==raw["trace"]["command"] and
              e["n"]==n and e["owner_denied"] and c["status"]=="served" and
              c["active_tokens"]==rows+6 and prior["retained_bytes"]==0 and
              all(c[k]==prior[k]==v for k,v in expected.items()) and
              c["admission"]["tail"]==512*46080 and c["admission"]["shared_rows"]==0
              and c["admission"]["limit"]==2560<<20,"ticket identity or ownership")
        private=c["visible_ns"]-c["begin_ns"]
        check(private==verified["submit_ns"]-verified["queue_ns"],"changed service time")
        if e["mode"]=="alone":
            check(c["admission"]["held"]==c["admission"]["paused"]==0,"nonempty direct request")
            idle.append(private)
        else:
            loaded.append(private)
        if name.startswith("s-"):
            detail=raw["marker"]["service"]
            stages=S["S"]["stages"](e,detail,raw["arm"])
            check(stages["private_ns"]==private,"changed stage costs")
            delta.append(detail["mlx_after_bytes"][0]-detail["mlx_before_bytes"][0])
            if e["mode"]=="alone" and raw["arm"]=="conventional":
                evals.append(stages["private_stages_ns"]["eval"])
    result=dict(binary=p["binary"],host=p["host"],prompt=ref["prompt_sha256"],
                active_sha256=ref["cache_sha256"],ids=ref["ids"],rows=rows,
                idle_private_ms=[v/1e6 for v in idle],mean_idle_ms=mean(idle)/1e6,
                mean_loaded_ms=mean(loaded)/1e6)
    if delta:
        expected=512*46080+rows*S["VOCAB"]*2+4
        check(len(delta)==16 and set(delta)=={expected},"unexplained MLX difference")
        result.update(admission_to_buffers_active_bytes=expected,snapshots=len(delta),
                      mean_full_idle_eval_ms=mean(evals)/1e6)
    return result


def qmm(rows):
    """Qwen head only, using the registered M5 NAX, BF16, affine4 shape."""
    check(type(rows) is int and 1<=rows<=2048,"bad rows")
    if rows<13:
        return {"route":"vector"}
    n,k=S["VOCAB"],5120
    split=max(1,512//(((n+31)//32)*((rows+31)//32)))
    check(split==1 and n%64==k%64==0,"unsafe head")
    bm=32 if rows<=32 else 64
    tiles=(rows+bm-1)//bm
    return dict(route="nax",split=split,bm=bm,tiles=tiles,groups=tiles*(n//64),
                slots=tiles*bm,logical_rows=rows,nominal_bf16_bytes=rows*n*2)


def geometry(rows):
    check(rows in (128,160),"unexpected ticket width")
    head=S["VOCAB"]*5120
    per_layer=5120*(2*5120+2*1024+3*17408)
    return dict(original=qmm(rows),tail32=qmm(32),
                omitted_logits_bytes=(rows-32)*S["VOCAB"]*2,
                omitted_head_ops=2*head*(rows-32),
                fraction_of_linear_ops_omitted=(rows-32)*head/(rows*(40*per_layer+head)),
                kv_reserved_bytes=512*46080,active_after_seven=(rows+6)*46080)


def report():
    a,b,c=[panel(name) for name in PINS]
    check(a["host"]==b["host"]==c["host"] and a["binary"]==b["binary"] and
          a["ids"]==b["ids"]==c["ids"] and a["prompt"]==c["prompt"]!=b["prompt"] and
          a["active_sha256"]==c["active_sha256"]!=b["active_sha256"],"unmatched warm evidence")
    return dict(warm_short=a,warm_long=b,service_short=c,
                service_ratio=b["mean_idle_ms"]/a["mean_idle_ms"],
                input_ratio=b["rows"]/a["rows"],geometry={str(n):geometry(n) for n in [128,160]},
                gpu_dispatch_observed=False,physical_gain_measured=False)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))

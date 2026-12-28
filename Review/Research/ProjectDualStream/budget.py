"""CPU estimate for one FFN / next-chunk attention pair per two chunks."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EV = "docs/prefill/project-cycle/evidence/"
PINS = {
    EV+"tail-8192/records/dictionary-gpu-8192.metal.json":
        "cbe71362e78b5027d2900c8fb8f16ce2ac741eb7fce25b5cbacbfb11f78bbfcf",
    EV+"tail-32704/records/dictionary-gpu-32704.metal.json":
        "bf67af6f0b51126d654165b5af3e5135bde618fa340bb93788d71370941fadd0",
    EV+"tail-8192/verified.json":"94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    EV+"tail-32704/verified.json":"5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    EV+"square-01/verified.json":"38b658d5ac77b1d6906689d45b7d9e37f86a88d0c8ae0d5b5f54955feb0fdd1b",
    "docs/prefill/stream/streamprobe/verified.json":"37a5b7921b60216aa1482ca59cbef1728c7166bea650896532bd1b186a0cedbb",
    "Research/ProjectDeviceMatrix/evidence/mtx-02/verified.json":
        "7c1114b383d50e1d51ca842d023d53e9a2e6c822922ddbb3dd863488bb1b18c5",
}
SHAPES = {8192:2048,32704:2044}
LAYERS = [0,19,38]


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(repo,name):
    blob = (repo/name).read_bytes()
    check(sha256(blob).hexdigest()==PINS[name],"Changed input "+name)
    return json.loads(blob)


def union(rows):
    end = total = 0
    for a,b in sorted((r[7],r[8]) for r in rows):
        check(0<=a<b,"Nonpositive command")
        total += max(0,b-max(end,a))
        end = max(end,b)
    return total


def ops(n,j):
    # One full even FFN, next odd conversion + attention. Affine work,
    # softmax and padding are charged in the timing only.
    w = SHAPES[n]
    m = min(w,n-1-j*w)
    check(j%2==1 and j>0 and m>0,"Unexpected boundary")
    return 6*w*5120*17408 + 4*40*128*(j*w*m + m*(m+1)//2)


def estimate(n,trace,clean,proxy,real,stream):
    w = SHAPES[n]
    rows,win = trace["rows"],trace["window_ns"]
    check(trace["n"]==n and clean["power"]=="AC Power" and clean["matched_predictions"]==64
          and clean["n"]==n and round(clean["prompt_window_s"]*10**9)==win
          and not trace["dispatch_sampling"] and trace["traffic_counter_names"]==0,"Profile")
    groups,selected,fixed = {},[],[]
    for r in rows:
        j,l,s,m = r[:4]
        check(0<=l<39 and 0<=j<n//w and m==min(w,n-1-j*w),"Command shape")
        choose = s in ({7,8,9} if j%2==0 else {3,4})
        (selected if choose else fixed).append(r)
        if choose:
            groups.setdefault((j,l),[]).append(r)
    check(len(groups)==39*(n//w),"Schedule coverage")
    pairs=[]
    for j in range(1,n//w,2):
        for l in range(39):
            f,a = groups[j-1,l],groups[j,l]
            check([r[2] for r in f]==([7,8,9] if n==8192 else [7,9]) and
                  [r[2] for r in a]==[3,4],"Pair roles")
            pairs.append((union(f),union(a),ops(n,j)))
    inc = union(selected)
    exc = union(rows)-union(fixed)
    check(round(clean["gpu"]["covered_s"]*1e9)==union(rows)
          and 0<exc<=inc<=win,"Coverage")
    raw = sum(f+a for f,a,_ in pairs)
    work = sum(o for _,_,o in pairs)
    required = 0.03*win/exc
    def scenario(rate,us=0):
        # Pair duration is no shorter than the longer original task or
        # the combined arithmetic at this assumed shared rate. A lower
        # assumed rate can be slower than measured serial execution.
        saving = sum(min(f,a,f+a-(o/(rate*1000) if rate else 0)) for f,a,o in pairs)
        fraction = (saving-len(pairs)*us*1000)/raw
        return dict(shared_tops=rate,extra_us_per_pair=us,paired_saved_pct=100*fraction,
                    exclusive_wait_saved_pct=100*fraction*exc/win,union_wait_saved_pct=100*fraction*inc/win,
                    exclusive_wait_s=clean["clean_s"]*(1-fraction*exc/win))
    # Budget half the gap to a 12 GiB limit. Count the incremental earlier
    # hidden, FFN input, later hidden, Q/K/V and output separately. A live
    # estimate of the building blocks cannot replace process sampling.
    headroom = int((12-clean["clean_peak_gib"])*(1<<30))
    extra = w*(4*5120+5120+2*1024)*2
    limit = headroom//2-extra
    check(limit>0,"Memory allowance")
    free = scenario(None)
    return dict(pairs=len(pairs),clean_s=clean["clean_s"],profile_s=clean["profile_s"],window_ns=win,
                ffn_ns=union([r for r in selected if r[2] in (7,8,9)]),
                history_ns=union([r for r in selected if r[2] in (3,4)]),
                conversion_ns=union([r for r in selected if r[2]==3]),
                selected_union_ns=inc,selected_exclusive_ns=exc,work_ops=work,
                serial_pair_useful_tops=work/raw/1000,required_pair_tops=work/(raw*(1-required))/1000,
                min_paired_saving_pct=100*required,perfect_overlap=free,
                rate_sensitivity=[scenario(real),scenario(30),scenario(proxy),scenario(proxy,500)],
                historical_target_reachable={str(p):free["exclusive_wait_s"]<=
                    clean["prior_goal_s"]*(100-p)/40 for p in [30,60]},
                live_bf16_dense_pair_max_bytes=4096*(n-1),
                clean_peak_gib=clean["clean_peak_gib"],calibration_stream2_peak_gib=stream["peak_gib"],
                observed_headroom_bytes=headroom,reserved_live_state_bytes=extra,max_mlx_growth_bytes=limit)


def report(repo=ROOT):
    square = read(repo,EV+"square-01/verified.json")
    device = read(repo,"Research/ProjectDeviceMatrix/evidence/mtx-02/verified.json")
    stream = read(repo,"docs/prefill/stream/streamprobe/verified.json")
    result = {}
    for n in SHAPES:
        folder = EV+f"tail-{n}/"
        result[str(n)] = estimate(n,read(repo,folder+f"records/dictionary-gpu-{n}.metal.json"),
            read(repo,folder+"verified.json"),square["lengths"][str(n)]["weighted_tops"]["square"],
            device["lengths"][str(n)]["stats"]["block"]["useful_control_tops"],
            stream["diagnostics"][str(n)]["stream2"])
    return result


if __name__=="__main__":
    print(json.dumps(report(),indent=2,sort_keys=True,allow_nan=False))

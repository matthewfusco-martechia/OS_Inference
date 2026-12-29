"""CPU replay only. This module cannot grant an execution route."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE=Path(__file__).resolve().parent
BANK=HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
SOURCES={
    "ProjectSpeedFrontier/frontier.py":"dd1f61c99c833121f969244d42b307c785c0814a15384badce41a51520b66bc6",
    "ProjectArithmeticRates/rates.py":"91b01b3df6b34d0da49e90e880d946a04248639e3980acaa76297901664493e2",
    "ProjectDeviceMatrixPlan/probe.py":"fddb4c1d56f8e459df027024c1a7c390a01e0424c68ba74e2ef65356838b25cd",
}
PLAN="9dfdbc7a757a664e154a9ed058247d4213ee050a07a2bc96148781fe4246d9ca"
EVIDENCE="7e42becb3030fbdaa556eea984f36c3d97a48ba01082c4a5ed99392d382ffab8"
T=10**12
MIB=2**20
STAGES=(1,4,5,7,9)  # QKV, attention, O, gate+up, down


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def module(path,pin):
    check(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin,"source drift")
    return runpy.run_path(str(path))


FRT,HOT,OP=(module(HERE.parent/k,p) for k,p in SOURCES.items())


def r(value):
    return round(float(value),6)


def traffic(n,groups):
    """One private copy of each distinct BF16 operand crossing each join."""
    check(type(n) is type(groups) is int and n in (8192,32704) and 1<=groups<=7,"split")
    w=2048 if n==8192 else 2044
    rows=[(min(w,n-1-i),min(n-1,i+w)) for i in range(0,n-1,w)]
    def chunk(m,end):
        g=groups
        return (2*m*(5120+896*g),                    # one X, Q+K+V
                2*(m*1280*g+end*256*g),              # Q in, context out, full K+V
                2*m*(5120+640*g),                    # O needs the complete context row
                2*m*(5120+2176*g*(2 if n==8192 else 1)),
                2*m*(17408+640*g))                   # down needs the complete hidden row
    legs=[chunk(*row) for row in rows]
    elements=39*5120*64512*groups//8
    return dict(groups=groups,joins=5*39*len(rows),packed_private_bytes=elements*9//16,
                bf16_private_bytes=2*elements,staged_bytes=39*sum(map(sum,legs)),
                staged_max_one_join_bytes=max(map(max,legs)),
                attention_history_bytes=39*2*256*groups*sum(end-m for m,end in rows))


def minimum(completion,goal):
    """Monotone inverse on a 0.001 useful TOP/s grid. None means no feasible rate."""
    if completion(None)>goal:
        return None
    lo,hi=0,1
    while completion(F(hi,1000))>goal:
        hi*=2
        if hi>10**12:
            return None
    while hi-lo>1:
        mid=(lo+hi)//2
        if completion(F(mid,1000))<=goal:
            hi=mid
        else:
            lo=mid
    return hi


def continuous(prices,work,goal):
    # For stage i, minimize max(c*(1-x), w*x/rate) at the crossover.
    check(len(prices)==len(work)>0 and min(*prices,*work)>0, "bad role prices")
    if goal>=sum(prices):
        return 0
    if goal<=0:
        return None
    return minimum(lambda rate: 0 if rate is None else
                   sum(c*w/(w+c*rate) for c,w in zip(prices,work,strict=True)),goal)


def charge(gpu,other,overlap):
    check(0<=overlap<=1 and min(*gpu,*other)>=0,"resource time")
    return sum(a+b-overlap*min(a,b) for a,b in zip(gpu,other,strict=True))


def evaluate(n,groups,prices,work,available,reference,overlap=F(1),delay=F(0),us=50,gbps=None):
    check(len(prices)==len(work)==len(reference)==5 and min(*prices,*work,*reference)>0
          and us>=0 and delay>=0 and 0<=overlap<=1 and (gbps is None or gbps>0),"scenario")
    payload=traffic(n,groups)
    share=F(groups,8)
    gpu=[c*(1-share)*(1+delay) for c in prices]
    join=F(us*payload["joins"],10**6)
    slack=available-join-sum(gpu)
    boundary=0 if gbps is None else F(payload["staged_bytes"],10**9*gbps)
    def cost(rate):
        other=[w*share/rate if rate else 0 for w in work]
        return join+boundary+charge(gpu,other,overlap)
    needed=minimum(cost,available)
    if needed is None:
        return None
    # For illustration only: assist as fast as measured GPU bundles and hot attention.
    helper=[duration*share for duration in reference]
    possible=sum(min(a,b) for a,b in zip(gpu,helper,strict=True))
    hide=max(0,sum(gpu)+sum(helper)+join+boundary-available)
    return dict(groups=groups,minimum_tops=needed/1000,join_ms=r(join*1000),
                staged_ms=r(boundary*1000),minimum_hidden_s_at_proxy=r(hide),
                possible_overlap_s_at_proxy=r(possible),overlap_needed_at_proxy_pct=r(100*hide/possible),
                bandwidth_gbs_if_instant_assist=r(F(payload["staged_bytes"],10**9)/slack) if slack>0 else None)


def analyze(n,ac,hot,bundle):
    nkey=str(n)
    prof=FRT["read"](FRT["PROFILE"].format(n))
    hist,ops,_=FRT["profile"](n,FRT["read"](FRT["TRACE"].format(n)),prof)
    data=ac["lengths"][nkey]
    clocks=data["per_document_s"]
    check(len(clocks["original"])==4 and clocks["current"].keys()==clocks["original"].keys(),"AC pairs")
    def mean(arm):
        return sum(F(str(x)) for x in clocks[arm].values())/4
    original,current=mean("original"),mean("current")
    observed=FRT["assign"](hist,STAGES,True)
    prices=[observed[i]*current/F(str(prof["profile_s"]))/10**9 for i in STAGES]
    work=[F(ops[i],T) for i in STAGES]
    residual=current-sum(prices)
    counts=HOT["work"](n)
    check(residual>0 and sum(ops.values())==sum(counts.values()) and
          2*counts["pv_chain4096"]==ops[4],"charged operation count")
    # The hot QK and PV medians omit the rest of attention. No hot work is added
    # to a price. These independent counterfactuals price only the second resource.
    a,b=bundle["lengths"][nkey]["all_roles"]["twice_median_sum_ns"]
    projections=sum(work)-work[1]
    incumbent=projections*6*10**9/(39*a)
    reference=[w/incumbent for w in work]
    reference[1]=sum(F(counts[k],T)/hot[k][0] for k in ("qk_chain4096","pv_chain4096"))
    joins=39*(n//FRT["WIDTH"][n])
    fee=F(5*joins*50,10**6)
    def proxy(groups):
        share=F(groups,8)
        return residual+fee+charge([p*(1-share) for p in prices],[t*share for t in reference],1)
    duration,groups=min((proxy(i),i) for i in range(1,8))
    result=dict(ac_current_s=r(current),ac_original_s=r(original),unchanged_s=r(residual),
                charged_s=[r(c) for c in prices],trillion_ops=[r(w) for w in work],
                matrix_control_tops=r(incumbent),matrix_k64_tops=r(incumbent*a/b),
                hypothetical_second_at_gpu_rates=dict(groups=groups,seconds=r(duration),
                    pct_below_original=r(100*(1-duration/original))),
                reported_peak_gib=data["peak_gib"]["current"],targets={})
    for name,goal in (("current3",current*97/100),("original30",original*7/10),("original60",original*4/10)):
        available=goal-residual
        lower=continuous(prices,work,available)
        item=dict(goal_s=r(goal),minimum_saved_s=r(current-goal),
                  ideal_arbitrary_fraction_tops=None if lower is None else lower/1000)
        for label,params in (
            ("aliased",{}),
            ("partial",dict(overlap=F(3,4),delay=F(2,100))),
            ("copied",dict(overlap=F(3,4),delay=F(2,100),gbps=200))):
            options=[evaluate(n,g,prices,work,available,reference,**params) for g in range(1,8)]
            item[label]=min((t for t in options if t),key=lambda t:t["minimum_tops"],default=None)
        best=item["aliased"]
        if best:
            transfer=traffic(n,best["groups"])
            # Even with instantaneous offloaded attention, QKV and O there must
            # be enough time for every assigned FFN product on the second unit.
            f=F(best["groups"],8)
            budget=available-fee-(1-f)*sum(prices[:3])
            check(budget>0,"impossible FFN window")
            item["ffn_only_necessary"]=dict(groups=best["groups"],
                minimum_tops=r(f*sum(work[3:])/budget),
                maximum_mean_ms_per_layer_chunk=r(1000*budget/joins))
            peak=F(str(data["peak_gib"]["current"]))*1024
            item["capacity_sensitivity"]=dict(transfer,observed_room_mib=r(12288-peak),
                room_after_private_packed_copy_mib=r(12288-peak-F(transfer["packed_private_bytes"],MIB)))
        result["targets"][name]=item
    return result


def cancellation():
    """Valid BF16 inputs. A hypothetical FP32 K-pair rounding is observably different."""
    def f(x):
        return struct.unpack("<f",struct.pack("<f",x))[0]
    def bits(x):
        return struct.unpack("<I",struct.pack("<f",x))[0]
    a=[2**26,1,-(2**26),1]+[0]*60
    codes=[1]*4+[15,0]+[0]*58  # unit scale, zero bias
    products=[f(x*c) for x,c in zip(a,codes,strict=True)]
    check(all(bits(x)&65535==0 for x in a+codes),"BF16 representability")
    sequential=pairs=0
    for p in products:
        sequential=f(sequential+p)
    for i in range(0,64,2):
        pairs=f(pairs+f(products[i]+products[i+1]))
    return {mode:dict(fp32=f"{bits(x):08x}",bf16=f"{bits(x)>>16:04x}") for mode,x in
            (("ordered_scalar",sequential),("ordered_pairs",pairs))}


def report():
    bundle=OP["replay"](BANK/"matrix-plan-01/data",PLAN,EVIDENCE)
    check(bundle["all_exact"] and not bundle["review_only_if_both_pass"] and
          bundle["power"]=="AC Power" and not bundle["swapouts"],"matrix control")
    ac=FRT["read"](FRT["AC"])
    check(ac["plan"]==HOT["AC_PLAN"] and ac["timed_predictions"]==1024 and ac["cache_audits"]==4,"AC")
    split=FRT["read"](FRT["BALANCE"])["diagnostics"]["totals"]
    check(split["cpu_split_exact"]==0 and split["gpu_split_exact"]==split["cases"]==120,"prior split")
    hot=HOT["choose"]()
    return dict(schema=1,inputs=SOURCES,ac=ac["plan"],matrix_plan=PLAN,matrix_evidence=EVIDENCE,
                role_order=["qkv","attention","o","gate_up","down"],
                hot_tops={k:r(rate) for k,(rate,_) in hot.items()},
                lengths={str(n):analyze(n,ac,hot,bundle) for n in (8192,32704)},
                counterexample=cancellation(),cpu_split_exact=split["cpu_split_exact"],
                previous_cpu_cases=split["cases"],independent_resource_tops=None,
                measured_overlap=None,allocation_bound=None,dispatch_allowed=False,
                decision="retain_current_controls")


if __name__=="__main__":
    print(json.dumps(report(),indent=2,sort_keys=True,allow_nan=False))

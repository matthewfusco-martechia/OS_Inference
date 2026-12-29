"""Offline shape proof and break-even estimates from published aggregates."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE=Path(__file__).resolve().parent
GENERATOR="a0b7103ac7c35996c2a21de9890a4cb8801eb5068702894b2cede0a0532f6079"
if sha256((HERE/"relay.py").read_bytes()).hexdigest()!=GENERATOR:
    raise ValueError("generator")
M=runpy.run_path(str(HERE/"relay.py"))
ROOT=M["ROOT"]
require=M["require"]
AC="docs/prefill/project-cycle2/evidence/{}/verified.json"
HISTORY="Research/ProjectHistoryBudget/report.json"
PRIOR="Research/ProjectAttentionBudget/report.json"
PRODUCTS={
    "M5RelaySource.swift":(166215,"f622b1b2f49118004f51e033811689f077df16de6cdc6eb0bcbfaa4c3f389db6"),
    "M5Relay.swift":(8599,"4b095d052966ee200195156c06b9ae6936aa2d78f2414f84f73bb41c0eae8c0b"),
}
PINS={
    "Research/ProjectStaggeredAttention/Trace.swift.in":M["TRACE"],
    "Research/ProjectStaggeredAttention/sources.py":"4fabca92186c4dfa3f85a61ddc235a3ab1eb5d9ccc931058e58b7e46a12aea0d",
    "Research/ProjectAdjacent/sources.py":"04aca0d9fd841bc48d3947b115438dc36d9a6475137ff4491e1464083107a61b",
    "scripts/first_read/M5AttentionNext.swift":M["BRIDGE"],
    "scripts/first_read/M5AttentionNextBench.swift":"8b195731cd16105ad11fe36719306ac0155d6cd270322bb90ed3f090fe2699cf",
    "scripts/first_read/m5_attention_next_source.py":"d39e20e8f7ad1adde849eb37eec3fc1988e74960a250a8a18a2c89d2523f7b74",
    "scripts/first_read/m5_core_stage.py":"c80f0f8d8273ef279dc43107b2d8bb859c4deefa0d7fe163c9bf66e695c989a6",
    PRIOR:"4fc8fa1ac651faafb2c5abbcde1ee3626e71e80530241186263f2a80a2401b27",
    HISTORY:"d7f5093149b181e309c9c50adb43f3c7f9eebae382879bc619c28c9bced24f3e",
    AC.format("ac-02"):"5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    AC.format("slabs-01"):"ad60547e7fd9fe9af0aaa2e351231885af1f58da241e5b79c166ce58b6f3b40f",
    AC.format("pairedattn-01"):"ffbe67ef0e1410592bf11c3833efed8fe24e6ba69649d5e0fe9d352efbf57f14",
    AC.format("fragments-01"):"6085611596a1d3eedfe0ba3e07ec2268b227c0900b4ee487133823806bd44f2f",
    AC.format("stag-01"):"b014a224bd530d6de7e298ad5f97c5d3e4a1f1f57655729c5c6385e5086a5f9e",
}


def shapes(n):
    width={8192:2048,32704:2044}[n]
    return tuple((s,min(width,n-1-s)) for s in range(width,n-1,width))


def products(files):
    require(type(files) is dict and files.keys()==PRODUCTS.keys(),"source list")
    for name,(length,pin) in PRODUCTS.items():
        require(type(files[name]) is bytes and len(files[name])==length and
                sha256(files[name]).hexdigest()==pin,"generated source")
    return files


def compose(header_bytes,bridge_bytes,root=ROOT):
    return products(M["compose"](header_bytes,bridge_bytes,root))


def enabled(n,start,m,pitch,flag=False):
    return (flag is True and all(type(k) is int for k in (n,start,m,pitch)) and
            n==32704 and pitch==33792 and (start,m) in shapes(n))


def index(gx,sg):
    require(0<=gx<64 and 0<=sg<4,"physical")
    return gx//2,2*(gx&1)+(sg&1),sg<2


def limits(start,m,block):
    require((start,m) in shapes(32704)+shapes(8192) and 0<=block<32,"shape")
    row=start+64*block
    limit=(min(row+64,start+m)+31)//32
    return row//32,limit


def slot(bank,sg,lane,word):
    require(0<=bank<2 and 0<=sg<4 and 0<=lane<32 and 0<=word<18,"index")
    return bank*1152+64*word+32*(sg&1)+lane


def proof():
    # Every physical producer slot has one corresponding consumer and vice
    # versa. At any steady tick the two roles touch opposite banks.
    occupied=set()
    for bank in range(2):
        for sg in range(2):
            for lane in range(32):
                for word in range(18):
                    a=slot(bank,sg,lane,word)
                    require(a==slot(bank,sg+2,lane,word) and a not in occupied,"alias")
                    occupied.add(a)
    require(occupied==set(range(2304)),"coverage")
    for gx in range(64):
        for sg in range(2):
            b,i,send=index(gx,sg)
            require(send and index(gx,sg+2)==(b,i,False) and
                    64*b+16*i==32*gx+16*sg,"rows")
    for n in (8192,32704):
        for start,m in shapes(n):
            written=[]
            for b in range(32):
                q=start+64*b
                fast,limit=limits(start,m,b)
                require(fast*32<=q<(fast+1)*32 and 0<fast<limit,"full")
                # Check every unmasked interval and the actual final mask
                # against a separate absolute-index inclusive oracle.
                for group in range(4):
                    first=q+16*group
                    stop=min(first+16,start+m)
                    require(11<=stop-first<=16,"remainder")
                    for row in range(first,stop):
                        written.append(row)
                        attended=fast*32+sum(min(32,max(0,row+1-32*j))
                                            for j in range(fast,limit))
                        require(attended==row+1,"future dependency")
            require(written==list(range(start,start+m)),"missing row")
    return True


def geometry(n):
    visits=edge=total=groups=direct=traces=tags=0
    for start,m in shapes(n):
        for b in range(32):
            fast,lim=limits(start,m,b)
            visits+=lim
            edge+=lim-fast
            groups+=1
            direct+=sum(min(32,start+m-32*j) for j in range(lim))
        total+=m*start+m*(m+1)//2
        if n==32704:
            traces+=128*(lim*378+66)
            tags+=128*lim*2
    d=40*39
    calls=d*visits
    return dict(active=n==32704,operator_shapes=len(shapes(n)),useful_ops=total*d*4*128,
                padded_ops=calls*64*32*4*128,original_groups=groups*d,
                slab_visits=calls,edge_slabs=edge*d,relay_barriers=2*(calls+groups*d),
                added_group_barriers=calls+groups*d,
                dense_kv_load_bytes=direct*d*4*2*128*2,
                shared_exchange_bytes=calls*4*32*18*4*2,local_scratch_bytes=9216,
                trace_fp32=traces,trace_tags=tags)


def trace_fields(start,m):
    """Expected long audit values, in physical slot order from the parent."""
    require(enabled(32704,start,m,33792,True),"unregistered trace")
    fast,lim=limits(start,m,31)
    return dict(event="trace",head=(7*(start//2044))%40,slabs=lim,visible=fast,
        fp32_words=128*(lim*378+66),route_words=128*lim*2,tile_bf16=(m-1984)*128,
        resident_diff=0,relay_diff=0,bad32=0,nonfinite=0,bad_route=0)


def validate_traces(rows):
    """Reject on any sampled discrepancy. Cannot establish custody or allow timing."""
    require(type(rows) is list and len(rows)==15,"incomplete traces")
    for r,shape in zip(rows,shapes(32704),strict=True):
        expected=trace_fields(*shape)
        require(type(r) is dict and set(r)==set(expected)|{"peak"} and
                all(type(r[k]) is type(v) and r[k]==v for k,v in expected.items()) and
                type(r["peak"]) is int and 0<r["peak"]<12<<30,"trace")
    return dict(sampled_words=sum(r["fp32_words"] for r in rows),
                tags=sum(r["route_words"] for r in rows),timing_authorized=False)


def rounded(x):
    return round(float(x),6)


def estimates(geom,profile,measured,means,hot):
    """Transfer separate command fractions only. No time allocated twice."""
    a,b=means["original"],means["current"]
    out={}
    for role,tag in (("exclusive","command_exclusive_ns"),("union","command_union_ns")):
        att=F(measured["attention"][tag],10**9)
        combined=F(measured["combined"][tag],10**9)
        require(0<att<=combined<profile,"command time")
        prices={"operator_10pct":combined/10,"current_3pct":profile*3/100,
                "original_30pct":profile*(b-a*7/10)/b,"original_60pct":profile*(b-a*4/10)/b}
        need=max(prices["operator_10pct"],prices["current_3pct"])
        maximum=att-need-hot
        # Disjoint-only scenario. Model the price of overlapping part as zero
        # while leaving all padded operations charged for the throughput check.
        out[role]=dict(profile_attention_s=rounded(att),profile_with_converter_s=rounded(combined),
            modeled_current_charge_s=rounded(b*att/profile),
            modeled_free_attention_floor_s=rounded(b*(1-att/profile)),
            required_operator_cut_pct=rounded(100*need/combined),
            three_pct_of_current_s=rounded(3*b/100),
            remaining_attention_s_after_gate=rounded(att-need),
            required_useful_tops=rounded(geom["useful_ops"]/(att-need)/10**12) if att>need else None,
            proxy_other_time_budget_s=rounded(maximum),
            if_exchange_serial_min_logical_TBps=(
                rounded(geom["shared_exchange_bytes"]/maximum/10**12) if maximum>0 else None),
            max_if_helper_rates_and_other_costs_free_pct=rounded(100*(att-hot)/profile),
            seconds_needed_current_scale={k:rounded(v*b/profile) for k,v in prices.items()},
            sufficient_if_free={k:att>=v for k,v in prices.items()})
    return out


def report(root=ROOT):
    raw={k:M["unpack"]((root/k).read_bytes(),d) for k,d in PINS.items()}
    require(M["HEADER"] in raw["Research/ProjectAdjacent/sources.py"],"operator pin")
    bridge=M["host"](raw["scripts/first_read/M5AttentionNext.swift"])
    audit=M["trace"](raw["Research/ProjectStaggeredAttention/Trace.swift.in"])
    host=(bridge+"\n"+audit).encode()
    require((len(host),sha256(host).hexdigest())==PRODUCTS["M5Relay.swift"],"bridge pin")
    reports={k:json.loads(v,parse_float=F) for k,v in raw.items() if k.endswith(".json")}
    h=reports[HISTORY]["lengths"]
    helper=reports[PRIOR]["hot_chain_tops"]
    ac=reports[AC.format("ac-02")]
    require(proof() and ac["cache_audits"]==4 and ac["timed_predictions"]==1024,"basis")
    old={}
    for name in ("slabs-01","pairedattn-01","fragments-01","stag-01"):
        r=reports[AC.format(name)]
        require(r["advance_to_first_reads"] is False and r["synthetic"] is True,"prior status")
        old[name]=rounded(r["long_totals"]["saved_pct"])
    lengths={}
    for n in (8192,32704):
        geom=geometry(n)
        hist=h[str(n)]
        require(geom["useful_ops"]==hist["logical_counts"]["useful_qk_pv_ops"],"causal ops")
        if n==32704:
            res=hist["resident_only"]
            require(geom["slab_visits"]==res["tile_visits"] and
                    geom["original_groups"]==res["groups"] and
                    geom["edge_slabs"]==res["edge_loop_visits"] and
                    geom["padded_ops"]==res["padded_qk_pv_ops"] and
                    geom["dense_kv_load_bytes"]==res["historical_kv_load_bytes"]+
                    res["current_kv_load_bytes"],"resident count")
        m=ac["lengths"][str(n)]["mean_s"]
        hot=sum(F(geom["padded_ops"],2*10**12)/helper[k] for k in ("pv","qk"))
        lengths[str(n)]=dict(operator="hypothetical only, leave stock MLX" if n==8192 else
            "resident with split recurrence, source only",geometry=geom,
            ac_observed_first_id_s={k:rounded(v) for k,v in m.items()},
            proxy_padded_helper_only_s=rounded(hot),
            scenarios=estimates(geom,hist["profile_s"],hist["measured"],m,hot))
    return dict(eligible=False,trial_authorized=False,measured_candidate=False,
                prior_synthetic_saved_pct=old,lengths=lengths,source_sha256=PINS,
                external_header=M["HEADER"],uncompiled_products=PRODUCTS,generator_sha256=GENERATOR)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2,allow_nan=False))

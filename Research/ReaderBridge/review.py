"""Necessary conditions only. No launch permission, score or timing credit."""
from argparse import ArgumentParser
from fractions import Fraction as F
import json
from math import prod
from pathlib import Path
import runpy

S = runpy.run_path(str(Path(__file__).with_name("stage.py")))
need, sha = S["need"], S["sha"]
ROUTE = "M5MORE "+S["CSV"]+" 1092 273\n"
FIXED = dict(schema=1,route="m5extended",n=8192,count=64,reused=0,key_group=64,value_group=64,
             pitch=9728,allocated_bytes=9728*46080,prompt_bytes=8192*46080,
             active_rows=8255,active_bytes=8255*46080)
HASHES = ("prompt_sha256","prompt_after_sha256","active_sha256","tokens_sha256")
TIMES = "setup_ns ready_ns turn_ns first_ns visible_ns last_ns drained_ns returned_ns audit_start_ns audit_end_ns".split()


def expected(mode):
    need(mode in ("off","full","stride"),"mode")
    if mode=="off":
        return ROUTE.encode()
    # The singleton uses the original model after schedule.finish disables packing.
    bands = [range(i,min(8191,i+2048)) for i in range(0,8191,2048)]
    checks = 39*len(bands[1:]) if mode=="stride" else 0
    words = 39*2*8*128*sum(map(len,bands[1:])) if checks else 0
    return (ROUTE+f"BRIDGE8 {mode} {40*len(bands)} {39*len(bands)} 117 {checks} {words}\n").encode()


def compare(reference, trial, mode):
    """Two (raw_stderr, predicted_ID_list) pairs from independently checked invocations.

    'reference' is the matching original m5extended TimedState arm. The caller
    must have verified its AC parent, actual process and input identity first.
    This function only compares these two observations for numerical drift.
    """
    def decode(pair, label):
        raw,ids = pair
        prefix = expected(label)+b"TIMED_STATE "
        need(type(raw) is bytes and len(raw)<4096 and raw.startswith(prefix) and raw.endswith(b"\n"),
             "wrong control or producer proof")
        line = raw[len(prefix):-1]
        stamp = json.loads(line)
        need(type(stamp) is dict and set(stamp)==set(FIXED)|set(HASHES)|set(TIMES) and
             json.dumps(stamp,separators=(",",":"),allow_nan=False).encode()==line,"receipt syntax")
        need(all(type(stamp[k]) is type(v) and stamp[k]==v for k,v in FIXED.items()),"state")
        need(all(type(stamp[k]) is str and len(stamp[k])==64 and stamp[k]!="0"*64 and
                 set(stamp[k])<=set("0123456789abcdef") for k in HASHES) and
             stamp["prompt_after_sha256"]!=stamp["active_sha256"],"digests")
        ticks = [stamp[k] for k in TIMES]
        need(all(type(t) is int and 0<t<2**63 for t in ticks) and
             ticks[0]<ticks[1]<=ticks[2] and ticks[3:]==sorted(ticks[3:]) and
             ticks[-2]<ticks[-1] and ticks[5]<360*10**9,"clock domains")
        need(type(ids) is list and len(ids)==64 and
             all(type(i) is int and 0<=i<151936 for i in ids) and
             sha(json.dumps(ids,separators=(",",":")).encode())==stamp["tokens_sha256"],"IDs")
        return tuple(stamp[k] for k in HASHES)
    need(decode(reference,"off")==decode(trial,mode) and reference[1]==trial[1],"parity")
    return dict(mode=mode,paired_words_checked=(490653696 if mode=="stride" else 0),
                ids=64,postdrain_digests=2,dispatch=False,timing=False)


def specs(start):
    """CPU translation of the logical last-axis contracts for history blocks."""
    need(type(start) is int and start in (2048,4096,6144),"history")
    end = min(start+2048,8191)
    m = end-start
    s = {name:((1,40,m,128),(128,5120,1),"bf16") for name in ("q","heads")}
    s.update({name:((1,8,end,128),(128*end,128,1),"bf16") for name in ("k","v")})
    s.update({name:((1,m,5120),(5120,1),"bf16") for name in ("hidden","post")})
    for role,k,n in (("o",5120,5120),("g",5120,17408),("u",5120,17408),("d",17408,5120)):
        for field,width,kind in (("w",k//8,"u32"),("s",k//64,"bf16"),("b",k//64,"bf16")):
            s[role+field] = ((n,width),(width,1),kind)
    return s


def verify_layout(start, buffers, posts):
    """Symbolic (shape, nonbatch strides, dtype, byte count, address) views."""
    expect = specs(start)
    need(set(expect)==set(buffers) and len(posts)==4,"producer set")
    def interval(view, wanted):
        shape,strides,dtype,length,base = view
        need((shape,strides,dtype)==wanted and
             all(type(v) is int for v in (*shape,*strides,length,base)) and
             length==prod(shape)*(4 if dtype=="u32" else 2) and base>0 and
             base%16==0 and base+length<2**64,"producer shape or address")
        return base,base+length
    ranges = sorted(interval(buffers[k],spec) for k,spec in expect.items())
    need(all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])),"alias")
    cursor,stop = interval(buffers["post"],expect["post"])
    for band,view in enumerate(posts):
        m = min(512,8191-start-512*band)
        begin,end = interval(view,((1,m,5120),(5120,1),"bf16"))
        need(cursor==begin and end<=stop,"post partition")
        cursor = end
    need(cursor==stop,"dropped rows")
    return 2*1024*min(2048,8191-start)


def bounds(root):
    """The five command classes share GPU resources. Never sum measured elapsed intervals."""
    w = runpy.run_path(str(S["WAVE"]/"budget.py"))
    path = root/"Research/BlockCost/plan.py"
    S["pinned"](path,w["PIN"])
    p = runpy.run_path(str(path))
    prior = p["read"](p["RATES"],root/"Review")
    out = {}
    for x in w["inputs"](root):
        n,t,o=x["n"],x["current"],x["original"]
        r=prior["lengths"][str(n)]
        need(t==r["ac_s"]["current"] and o==r["ac_s"]["original"],"unmatched controls")
        ops = sum(row["useful_ops"] for row in r["measured"].values())
        live = n-1
        need(ops==39*(2*5120*64512*live + 2*5120*live*(live+1)),"useful work")
        rate = F(ops,10**12)
        model = x["parent"]["saved_pct_current"]
        def numbers(original, frac):
            goal = original*frac
            held = [t-r["scenarios"][kind]["joint"]["assigned_s"] for kind in ("inclusive","exclusive")]
            need(0<held[0]<=held[1]<goal,"transferred remainder")
            return dict(goal_s=round(float(goal),6), required_current_cut_pct=round(float(100*(1-goal/t)),4),
                        with_transferred_remainder_tops=[round(float(rate/(goal-v)),4) for v in held],
                        min_effective_tops_free_other_work=round(float(rate/goal),4))
        out[n] = dict(observed_ac_means_s=dict(current=float(t),original=float(o)),
                      useful_top=float(rate), proxy_effective_tops=round(float(rate/r["hot_only_s"]),4),
                      conditional_only_pct={k:float(model[k]) for k in ("independent_raw","hot","dual")},
                      hot_room_for_all_extra_ms_at_3pct=round(float(t*(model["hot"]-3)*10),3),
                      old30=numbers(o,F(7,10)),old60=numbers(o,F(4,10)),current30=numbers(t,F(7,10)),
                      candidate_measured=False)
    return out


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=S["ROOT"])
    print(json.dumps(bounds(p.parse_args().repo.resolve(strict=True)),sort_keys=True,indent=2))

"""Price the changed block and its one-shot handoff. No plan or launch authority."""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import permutations
import json
from pathlib import Path
import runpy
from statistics import median

S = runpy.run_path(str(Path(__file__).with_name("source.py")))
need = S["need"]
ROOT = S["ROOT"]
PIN = "9dc1f12b71a9790c29dd5d371c3fbd89970309b7d559da286b7d15c4cd4a91df"
ORDERS = ("USM","MSU","SMU","UMS","MUS","SUM")
LAYERS = (0,19,38)
GOAL = F(3,100)
NS = 10**9


def inputs(root):
    f = root/"Research/BlockCost/plan.py"
    S["read"](f,PIN)
    p = runpy.run_path(str(f))
    report = p["report"]()
    prior = p["read"](p["SCHEDULE"],p["ROOT"])
    ac = p["read"](p["AC"],p["ROOT"])
    for n,x in zip((8192,32704),prior["rows"],strict=True):
        rows = p["read"](p["COMMANDS"].format(n),p["ROOT"])["rows"]
        f = p["fraction"](p["partitions"](rows),x["profile_s"]*NS,set(range(4,10)),True)
        durations = ac["lengths"][str(n)]["per_document_s"]
        orig,current = (sum(durations[k].values())/4 for k in ("original","current"))
        need(n==x["n"] and report["lengths"][str(n)]["band_screen"][
            "required_mixed_saving_vs_full_pct"]==round(float(100*GOAL/f[0]),6),"time denominator")
        yield dict(n=n,original=orig,current=current,coverage=f[0],upper=f[1],
                   parent=x["fixed_512"],windows=x["mixed_windows"])


def outline(n):
    """Order of dependencies of one fresh request. No output or cache values."""
    need(type(n) is int and n in (8192,32704),"profile")
    width = 2048 if n==8192 else 2044
    for chunk in range(1,n//width):
        past = chunk*width
        m = min(n-1-past,width)
        for layer in range(39):
            bands = tuple(min(512,m-b*512) for b in range(4))
            need(sum(bands)==m and bands[:3]==(512,)*3 and bands[3] in
                 ((511,512) if n==8192 else (507,508)),"tail")
            yield (layer,past,m,bands)


def estimate(x,extra_ns=0):
    """extra_ns is an unpriced one-time difference outside the measured block."""
    need(type(extra_ns) is int and extra_ns>=0,"unpriced overhead")
    n,t,f = x["n"],x["current"],x["coverage"]
    jobs = list(outline(n))
    rows = sum(m for _,_,m,_ in jobs)
    blocks = len(jobs)
    first = len([1 for i,*_ in jobs if i==0])
    need(3*blocks==x["windows"] and first*39==blocks,"window count")
    # Count requested matrix and attention grids, not driver commands.
    u = 5 if n==8192 else 4
    serial = 4*u
    mixed = serial-(6 if n==8192 else 3)
    additional = (mixed-u)*blocks
    revisit = rows*5120*2*2
    sc = x["parent"]["saved_pct_current"]
    hold = F(extra_ns,NS)
    # BlockCost transfers the same fraction of the independent profiled wait.
    # Charge the join in the block comparison, and only once in the scenario.
    req = (GOAL+hold/t)/f
    margin = (sc["hot"]/100-GOAL)*t-hold
    join = F(revisit,200*10**9)
    ms = lambda x: round(float(x*1000),3)
    pc = lambda x: round(float(x*100),6)
    return dict(n=n,history_blocks=blocks,joined_rows=rows,mixed_windows=3*blocks,
        projection_attention_grid_requests=dict(U=u*blocks,S=serial*blocks,M=mixed*blocks),
        delta_grids=additional,additional_join_logical_bytes=revisit,
        observer_fp32_payload_bytes=rows*4*(5120*2+17408*2),current_ms=ms(t),original_ms=ms(x["original"]),
        exclusive_history_pct=pc(f),target_ms=ms(t*GOAL),extra_setup_ms=ms(hold),
        required_cut_u_pct=pc(req),at_three_pct_split_required_cut_s_pct=pc(1-(1-req)/F(103,100)),
        prior_hot_margin_ms=ms(margin),prior_hot_only_us_per_extra_grid=round(float(margin*10**6/additional),3),
        exposed_join_at_200GBs_ms=ms(join),
        prior_hot_us_per_extra_grid_after_join=round(float((margin-join)*10**6/additional),3),
        after_three_pct_split_whole_pct=pc(sc["hot"]/100-F(3,100)*x["upper"]-hold/t),
        free_independent_branch_pct=pc(sc["independent_raw"]/100),
        gap_for_sixty_after_free_overlap_ms=ms(t*(1-sc["independent_raw"]/100)-F(2,5)*x["original"]),
        dispatch=False,measured_candidate=False)


def screen(x,rows,extra_ns):
    """Conditional arithmetic only. The supervisor must authenticate all inputs.

    Each future row is (layer, history_start, order, (elapsed_ns_in_that_order)).
    Count whole-block elapsed, including any join or materialization at the exit.
    One full shape set per length. Missing or failed samples are ineligible.
    """
    need(type(rows) is list and type(extra_ns) is int and extra_ns>=0,"costs")
    groups = {}
    expected = [(l,p,c) for l,p,_,_ in outline(x["n"]) if l in LAYERS for c in ORDERS]
    need(len(rows)==len(expected) and set(ORDERS)==set(map("".join,permutations("USM"))),"sample count")
    for event,(l,p,c) in zip(rows,expected):
        need(type(event) is tuple and len(event)==4 and event[:3]==(l,p,c)
             and all(type(i) is int for i in event[:2]) and type(event[3]) is tuple
             and len(event[3])==3 and all(type(t) is int and t>0 for t in event[3]),"sample")
        groups.setdefault((l,p),{})[c] = dict(zip(c,map(F,event[3])))
    out = {}
    for arm in ("U","S"):
        for first in ("all",arm,"M"):
            orders = [c for c in ORDERS if first=="all" or c.index(first)<c.index("M" if first==arm else arm)]
            ns = {a:sum(median(g[c][a] for c in orders) for g in groups.values()) for a in "USM"}
            # Use full U elapsed for every estimate, even in S-order strata.
            # Debit losses at the inclusive share, never grant negative setup.
            diff = 1-ns["M"]/ns["U"]
            saved = diff*(x["coverage"] if diff>=0 else x["upper"])-F(extra_ns,NS)/x["current"]
            out[arm+"/"+first] = dict(M_faster_than_S=ns["M"]<ns["S"],
                                     conditional_pct=round(100*float(saved),6),
                                     clears=saved>=GOAL and ns["M"]<ns["S"])
    return dict(sensitivity=out,clears_cost_only=all(r["clears"] for r in out.values()),
                authorized=False,timing_claim=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    p.add_argument("--extra-ns",type=int,default=0)
    args = p.parse_args()
    print(json.dumps([estimate(x,args.extra_ns) for x in inputs(args.repo.resolve(strict=True))],
                     sort_keys=True,indent=2,allow_nan=False))

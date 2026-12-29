"""Windowed gate/up expansion plus causal attention. Public CPU sensitivity only."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parents[2]
BLOCK = "9dc1f12b71a9790c29dd5d371c3fbd89970309b7d559da286b7d15c4cd4a91df"
PINS = {
    "ProjectFreshPipeline/report.json":"b575150644bf79124ab424caa2b9788378af159a775158cf9b5de2cabe9ad5a7",
    "ProjectArithmeticRates/report.json":"5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146",
    "ProjectDeviceMatrix/evidence/mtx-02/verified.json":"7c1114b383d50e1d51ca842d023d53e9a2e6c822922ddbb3dd863488bb1b18c5",
    "ProjectDualStream/evidence/dual-01/verified.json":"8d02fde1deed7222964f9bdd1a23e36eda6ddc330c3cba2f47975ec244ea98b4",
}
WIDTH = {8192:2048,32704:2044}
H,INTER,L = 5120,17408,39
WORDS = 2*H*INTER
PACK,PAIR = WORDS*9//16, WORDS*2
MIB,CAP = 1<<20,12<<30


def require(value):
    if not value:
        raise ValueError("unsupported source, record or schedule")


def pin(file, digest):
    require(file.is_file() and file.resolve()==file)
    raw = file.read_bytes()
    require(sha256(raw).hexdigest()==digest)
    return raw


def geometry(n):
    """(live rows, causal live positions, priced 64x32 issue slots) per chunk."""
    require(type(n) is int and n in WIDTH)
    w = WIDTH[n]
    jobs = []
    for past in range(0,n-1,w):
        m = min(w,n-1-past)
        slots = sum((past+min(m,i+64)+31)//32 for i in range(0,m,64))*64*32
        jobs.append((m,past*m+m*(m+1)//2,slots))
    require(sum(j[1] for j in jobs)==n*(n-1)//2 and
            all((m+63)//64==32 and slots>=live for m,live,slots in jobs))
    return jobs


def path(work, window):
    """Earliest completion with two independent engines, fixed chunk order and window join."""
    require(type(window) is int and 1<=window<=len(work) and len(work)%window==0)
    elapsed = retained = 0
    for i in range(0,len(work),window):
        a = g = 0
        live = []
        for att,gate in work[i:i+window]:
            require(att>0 and gate>0)
            a += att
            g = max(a,g)+gate
            live = [t for t in live if t>a]+[g]
            retained = max(retained,len(live))
        elapsed += g
    return elapsed, retained


def payload(n, window, retained):
    chunks = n//WIDTH[n]
    require(type(window) is int and type(retained) is int and 1<=retained<=window<=chunks
            and chunks%window==0)
    # Dedicated, maximum-width BF16 buffers. Recycle one hidden and one post
    # from the unmodified chain. The rest of that chain is outside this payload.
    live = PAIR + 2*WIDTH[n]*H*(window-1 + retained-1)
    return dict(expansion_count=L*chunks//window, prep_bytes=L*(chunks//window)*(PAIR+PACK),
                old_packed_rhs_bytes=L*chunks*32*PACK, dense_rhs_bytes=L*chunks*32*PAIR,
                staging_delta_bytes=live, queued_post_buffers=retained)


def rnd(x):
    return round(float(x),6)


def estimate(n, arms, hot, dense_ns, fractions, peak):
    jobs=geometry(n)
    t,o=arms["current"],arms["original"]
    target=o*F(7,10)
    require(0<fractions[0]<=fractions[1]<1 and t>target and 0<peak<12)
    # Both bounds retain work outside the union of classes 4 and 7.
    # The favorable one additionally credits overlap with unrelated work.
    rest = [t*(1-s) for s in reversed(fractions)]
    def price(key,ops):
        r=hot[key]
        return F(ops,r["ops_per_dispatch"])*r["median_gpu_ns"]/10**9
    padded = 2*2048*WORDS
    g = price("proj5120",padded)
    a = [sum(price(k,2*H*slots) for k in ("qk_chain4096","pv_chain4096")) for _,_,slots in jobs]
    useful = L*(2*WORDS*(n-1)+2*H*n*(n-1))
    issued = L*(padded*len(jobs)+sum(4*H*slots for _,_,slots in jobs))
    require(issued>useful)
    out = dict(original_target30_s=rnd(target),unmodified_s=list(map(rnd,rest)),
               useful_ops=useful,issued_equivalents=issued,
               required_useful_tops_30=[rnd(useful/10**12/(target-r)) for r in rest],
               required_useful_tops_60=[rnd(useful/10**12/(o*F(2,5)-r)) for r in rest],
               windows={})
    for w in (1,2,4,8,16):
        if w>len(jobs):
            continue
        records={}
        for key,consumer in (("hot",g),("prior_dense",F(dense_ns,10**9))):
            work=[(att,consumer) for att in a]
            parallel,pending = path(work,w)
            cost=L*path(work,1)[0]
            hide=cost-L*parallel
            extra=payload(n,w,pending)
            margin=[target-r-L*parallel for r in rest]
            records[key]=dict(
                saved_pct_single=[rnd(100*(t-r-cost)/t) for r in rest],
                saved_pct_independent=[rnd(100*(t-r-L*parallel)/t) for r in rest],
                needed_overlap_pct_30=[rnd(100*(cost+r-target)/hide) if hide else None for r in rest],
                margin_ms_30=[rnd(1000*s) for s in margin],
                exposed_prep_GBs_30=[rnd(extra["prep_bytes"]/10**9/s) if s>0 else None for s in margin],
                remaining_after_sample_stress_MiB=rnd(((12-peak)*(1<<30)-extra["staging_delta_bytes"])/MIB),
                **extra)
        out["windows"][w]=records
    return out


def report(repo):
    plan=repo/"Research/BlockCost/plan.py"
    pin(plan,BLOCK)
    p=runpy.run_path(str(plan))
    root=repo/"Review"
    ac=p["read"](p["AC"],root)
    # Recheck measured union coverage and all source pins of the public plan.
    verified=p["report"](root)
    old,rates,mtx,dual=[json.loads(pin(root/"Research"/k,h),parse_float=F) for k,h in PINS.items()]
    for file in ("m5_packed_source.py","m5_unified_fusion_source.py"):
        source="scripts/first_read/"+file
        pin(root/source,old["sources"][source])
    require(verified["controls"]==ac["plan"]==rates["ac_plan"] and
            mtx["all_exact"] and not mtx["advance_primary"] and dual["exact"] and not dual["advance"])
    lengths={}
    for n in WIDTH:
        s=str(n)
        records=ac["lengths"][s]
        arms={k:sum(records["per_document_s"][k].values())/4 for k in ("original","current")}
        hot=rates["lengths"][s]
        prior=old["lengths"][s]
        require(hot["ac_means_s"]==arms and prior["consumers"]==L*(n//WIDTH[n]))
        rows=p["read"](p["COMMANDS"].format(n),root)["rows"]
        clock=p["read"](p["PROFILE"].format(n),root)["profile_s"]*10**9
        shares=p["fraction"](p["partitions"](rows),clock,{4,7})
        bundle=prior["bundles_ns"]
        model=estimate(n,arms,rates["fastest_by_class"],bundle["bare"],shares,records["peak_gib"]["current"])
        require(prior["bytes"]["gpu_rhs_dense"]==model["windows"][1]["hot"]["dense_rhs_bytes"])
        lengths[n]=dict(observed_ac_s={k:float(v) for k,v in arms.items()},
                        prior_pair_ns=dict(preexpanded=bundle["bare"],
                                           separate_or_fused=bundle["local" if n==8192 else "fused"]),
                        prior_full_k_producer_saved_pct=rnd(mtx["lengths"][s]["stats"]["producer"]["saved_pct"]),
                        prior_dual_saved_pct=rnd(dual["lengths"][s]["saved_pct"]),conditional=model)
    return dict(records=PINS,block=BLOCK,one_pair_bytes=PAIR,all_layers_pair_bytes=L*PAIR,
                cap_bytes=CAP,lengths=lengths,measured_reader=False,dispatch=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo",type=Path,default=BASE)
    print(json.dumps(report(cli.parse_args().repo.resolve(strict=True)),indent=2,sort_keys=True))

"""Verify only the sealed matrix-plan-01 refusal. There is no launch or build path."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
DRIVER = HERE.parent/"ProjectDeviceMatrixPlan/probe.py"
PIN = "9dfdbc7a757a664e154a9ed058247d4213ee050a07a2bc96148781fe4246d9ca"
EVIDENCE = "7e42becb3030fbdaa556eea984f36c3d97a48ba01082c4a5ed99392d382ffab8"
SAMPLES = "0d61bc1e0ba5a4704c423d971ad0e100fce64645b03b204dac8f549a34cadd0a"
STAGE = "522ed978ec042b61a602fe6a388ba5ce7088fde9d4d9e71e368ea4604256be86"
if DRIVER.resolve()!=DRIVER or sha256(DRIVER.read_bytes()).hexdigest()!=(
        "fddb4c1d56f8e459df027024c1a7c390a01e0424c68ba74e2ef65356838b25cd"):
    raise ValueError("Unrecognized matrix operator")
P = runpy.run_path(str(DRIVER))
check = P["check"]


def totals(rows,width,full,scope):
    """Recompute integer medians and paired order sums independently of the driver."""
    selected=[r for r in rows if r["m"] in (width,width-1)]
    check([(r["layer"],r["m"]) for r in selected]==
          [(layer,m) for layer in (0,19,38) for m in (width,width-1)],"Shape coverage")
    sums=[0,0]
    ab,ba=[0,0],[0,0]
    for r in selected:
        w=full if r["m"]==width else 1
        trial=r["times"][scope]
        check([a for a,_,_ in trial]==[0,1,0,1,1,0,1,0,0,1],"Unbalanced trial")
        medians=[]
        for arm in (0,1):
            order=sorted(t for a,t,_ in trial[2:] if a==arm)
            medians.append(order[1]+order[2])
            sums[arm]+=w*medians[-1]
        check(medians[1]>medians[0]>0,"Expected six slower shapes")
        for i,pool in ((2,ab),(4,ba),(6,ba),(8,ab)):
            for a,t,_ in trial[i:i+2]:
                pool[a]+=w*t
    check(all(b>a>0 for a,b in (ab,ba,sums)),"Unexpected timing direction")
    return sums,ab,ba


def replay(folder):
    folder=Path(folder)
    check(P["digest"](P["encode"](P["manifest"]()))==STAGE,"Changed comparator")
    report=P["replay"](folder,PIN,EVIDENCE)
    check(report["all_exact"] is True and report["fp32_products"]==84 and
          report["checked_bf16_outputs"]==1200 and report["review_only_if_both_pass"] is False
          and report["reader_test_authorized"] is False,"Not the sealed refusal")
    raw=P["read"](folder/"records/samples.jsonl",SAMPLES).splitlines()
    check(len(raw)==13,"Missing witness or shape")
    rows=[json.loads(x) for x in raw[1:]]
    out={}
    for n,width,full,bps in ((8192,2048,3,372),(32704,2044,15,499)):
        length=report["lengths"][str(n)]
        check(length["screen_pass"] is False and length["minimum_bps"]==bps,"Gate drift")
        item=dict(required_cut_bps=bps)
        for scope,key in (("all","all_roles"),("ffn","ffn_only")):
            scores=length[key]
            sums,ab,ba=totals(rows,width,full,scope)
            check(sums==scores["twice_median_sum_ns"] and scores["wins"]==scores["full_wins"]==0
                  and scores["ab_saved_pct"]<0 and scores["ba_saved_pct"]<0,"Summary drift")
            a,b=sums
            item[key]=dict(twice_median_sum_ns=sums,ab_ns=ab,ba_ns=ba,shape_wins=0,
                           extra_time_pct=round(100*(b-a)/a,4))
            if scope=="all":
                check((a-b)*10000<a*bps,"Unexpected advancement")
                # Average three layers, undo the doubled median. Useful work only.
                work=2*(n-1)*5120*(17408*3+5120*2+1024*2)
                item["useful_tops"]=[round(6*work/(t*1000),4) for t in sums]
                item["rate_for_gate_tops"]=round(6*work*10000/(a*1000*(10000-bps)),4)
        out[str(n)]=item
    return dict(pin=PIN,evidence=EVIDENCE,exact_operator=True,lengths=out,
                disposition="retire_k64",stage_allowed=False,reader_measured=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path,help="directory containing records/")
    print(json.dumps(replay(p.parse_args().folder),sort_keys=True,indent=2))

"""Offline falsifier for a byte matrix plus exceptional K-lanes.
Reads reviewed, digest-bound source and published metadata only.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from struct import unpack_from

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]/"Review"
E="docs/prefill/project-cycle2/evidence/"
CASES="Research/ProjectK16Cases/cases.py"
COST="Research/ProjectBulkCritical/report.json"
PARITY=E+"parity-01/verified.json"
PLAN=E+"parity-01/data/records/plan.json"
PINS={
    CASES:"f88559e84cef1ba8790e9472f51541b33539d154ebfb5f07f06dadace44a58cc",
    COST:"71e6c161f27c7849943e1de65ae41fc64b7a78cd69ebb66bd560b22579ed040c",
    PLAN:"0b6f9c3faff040dac693dd671e004303c5e01d89e75deec099078a968904484d",
    PARITY:"f034b56773f4088f1e0dd3850223684227f5df0c87cbc97ce06dbe5de57c4a80",
    E+"mixed-01/verified.json":"e7e12396ae270fd7847160b2a91eb98e613042182059ada16251531d430503ce",
    E+"contiguous-01/verified.json":"ec92b6dbeae756ad23ef89e1d29a1e397e4b66c7ef1794f6a8206f0157339e24",
    "scripts/first_read/M5Packed.swift":"85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367",
    "scripts/first_read/m5_packed_source.py":"3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
    "docs/prefill/low-precision/README.md":"b86161210722329ac49889d011cf9e5efde80c7f40139bd7cae4378f68c7ce69",
    "Research/ProjectGateWork/README.md":"bd06cc041817ac981c7f5e5eda41e54f29853c79bf0705d4a33a3854800ba7a8",
}


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(file,pin):
    require(file.resolve(strict=True)==file and file.is_file(),"unexpected source")
    raw=file.read_bytes()
    require(sha256(raw).hexdigest()==pin,"input digest")
    return raw


PACK="351130efbecbbf812cc98cbf6a1c419c9837e76b3b458fc4cee7b0f908c929e1"
read(HERE/"packets.py",PACK)
P=runpy.run_path(str(HERE/"packets.py"))


def load():
    data={k:read(REPO/k,pin) for k,pin in PINS.items()}
    obj={k:json.loads(raw) for k,raw in data.items() if k.endswith(".json")}
    cases=runpy.run_path(str(REPO/CASES))
    inputs=dict(cases["cases"]())
    jobs=obj[PLAN]["jobs"]
    require(obj[PARITY]["pin"]==PINS[PLAN] and obj[PLAN]["host"]=="Apple M5 Pro"
            and obj[COST]["fixture_pin"]==cases["PIN"],"wrong host or inputs")
    for name in ("carry","cancel_a","projection","down"):
        j,=[x for x in jobs if x["name"]==name]
        require(j["input_sha256"]==sha256(inputs[name]).hexdigest()
                and len(inputs[name])==1536*j["panels"],"case identity")
    return obj,cases,inputs


def witness(obj,cases,inputs):
    # Positive route: integer-scaled X and W, with full exact-order oracle.
    carry=None
    results=[]
    for start in range(0,4608,1536):
        tile=inputs["carry"][start:start+1536]
        carry=P["merge_probe"](tile,[P["pack"](tile)],carry)
        results.append(carry)
    passed=cases["verify"]("carry",b"".join(results),cases["oracle"]("carry"))
    require(passed["passed"] and passed["words"]==1536,"packet control")
    # A byte core handles even channels. Odd channels are the exceptional
    # block. Both separate sums happen to be exact in this adversarial case.
    data=inputs["cancel_a"][:1536]
    packets=[P["pack"](data,tuple(range(i,16,2))) for i in (0,1)]
    merged=P["merge_probe"](data,packets)
    candidate=f'{unpack_from("<I",merged)[0]:08x}'
    entry,=[x for x in obj[PARITY]["checked"] if x["name"]=="cancel_a"]
    first=entry["first"]
    require(obj[PARITY]["disposition"]=="arithmetic_mismatch" and
            first["panel"]==first["row"]==first["column"]==0 and first["k"]==16 and
            first["bits"]["metal"]=="00000000" and candidate=="40000000","unmatched witness")
    return dict(positive_prefix_words=1536,observed_metal=first["bits"]["metal"],
                cpu_late_merge=candidate,case="cancel_a",k=16,row=0,column=0)


def census(data,count):
    require(type(data) is bytes and len(data)==1536*count,"truncated class")
    hist=[Counter(),Counter()]
    for t in range(0,len(data),1536):
        for h,n in zip(hist,P["lane_caps"](data[t:t+1536]),strict=True):
            h[n]+=1
    def describe(h):
        return dict(upper_histogram=dict(sorted(h.items())),max_lanes=max(h),
                    mean_cap_pct=round(sum(n*x for n,x in h.items())/count*100/16,6))
    return dict(panels=count,lane_pairs=120*count,all16=describe(hist[0]),
                any8=describe(hist[1]))


def report():
    obj,cases,inputs=load()
    proof=witness(obj,cases,inputs)
    counts={name:census(inputs[name],n) for name,n in (("projection",320),("down",1088))}
    require(all(x["all16"]["upper_histogram"]=={1:x["panels"]} for x in counts.values()),
            "recheck coverage conclusion")
    require(counts["projection"]["any8"]["max_lanes"]==8 and counts["down"]["any8"]["max_lanes"]==4,
            "recheck partial-row escape")
    # Even with zero packaging cost and perfectly compact 2x service, a
    # one-lane core removes at most half of 1/16 of equally priced work.
    evidence={}
    for n,item in obj[COST]["modeled"].items():
        g=item["gates"]["current3"]
        threshold=g["x2"]["time_coverage_pct"]
        require(threshold>100/16 and g["x2"]["best_physical_pct_min"]>100/16,
                "recheck priority")
        evidence[n]=dict(observed_s=item["current_s"],projection_s_scenario=item["projection_s"],
                         x2_required_pct=threshold,needed_padded_tops=g["all_projection_padded_tops"])
    return dict(schema=1,scope="synthetic operand screen, one published Metal word",
                decision="reject late merge and keep ordered BF16",dispatch=False,
                measured_gain=None,checkpoint_coverage=None,packet_sha256=PACK,
                panel_counts=counts,late_merge=proof,if_coverage_transfers=evidence)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,separators=(",",":"),allow_nan=False))

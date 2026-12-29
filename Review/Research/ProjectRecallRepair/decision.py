"""Secondary K-group decision over a trusted supervisor's authenticated replies."""
from functools import cache
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectRecoveryCriteria/fit.py":"86f1d2f983e3c769165f4c9cc3fa4dd0457fcfd29b5edc7e65d982e5d80facfa",
    "ProjectRecoveryCriteria/criteria.py":"7f5e1d91ad7b8574299cc9b2acb6bb656de074966e980620f95d8ef260518e54",
    "ProjectActiveKV/logical.py":"107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634",
    "ProjectOrderAttribution/review.py":"7e73acc81286d9d0a57a6c13996d4818db4a48c76a15a627d49eae18e72a2c35",
}
for name,pin in PINS.items():
    path = HERE.parent/name
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Dependency changed")
C,K,A = (runpy.run_path(str(HERE.parent/k)) for k in list(PINS)[1:])
check,same,stamp = K["check"],K["same"],K["stamp"]
STAGE = "6bd89c3814132cede158e316c116beeb07aa60bf9e172867b392e44124045438"
MODES = ("stock","shadow","split")
SCHEDULE = tuple((n,m) for n in ("original","exchange","sham","dictionary") for m in MODES)
CUT = {"sham":42,"original":48}
PROOFS = ("head0_prefill","head0_native","head0_appended")
N = 32704


def extend():
    # Isolated rebinding preserves the original K32 reader and digest domain.
    t = dict(K,WIDTHS={"k16":(16,64)},ROW_BYTES=53760)
    for k in ("header","mark","verify"):
        t[k] = FunctionType(K[k].__code__,t)
    return t


K16 = extend()


@cache
def history():
    anchors,meta = C["history"]()
    source = A["load"](A["BANK"])["order-01"]
    grades = {}
    for n,g,k in (("original",0,1),("exchange",3,2),("sham",4,5)):
        gs,ks = [A["score"](A["stream"](source,i,n,a),n) for i,a in ((g,"g64"),(k,"k32"))]
        check(A["stream"](source,k,n,"k32")==anchors[n]["ids"],"published orders")
        grades[n] = dict(g64=gs["correct_slots"],k32=ks["correct_slots"],
                         k32_strict=ks["strict"],k32_stop=ks["stop_index"])
    return anchors,dict(fixed_orders=grades,dictionary=meta["controls"]["dictionary"],
                        logit_deltas=meta["pre_argmax_bf16_logits"],stage=STAGE,
                        authorized_runs=False,release_qualified=False)


def commands(mode,ids,blocks):
    # Stock gain and scale, free feedback, no prescribed ID.
    return [[N+j,N+j+1,4294967295,(j+1)%3,0x3db504f3,0x3f91be9c,blocks,
             ids[j],ids[j+1],ids[j+1],MODES.index(mode)] for j in range(63)]


def verify(row,anchor,i,group):
    name,mode = SCHEDULE[i]
    h = anchor["prompt"]
    check(same([row["index"],row["name"],row["mode"],row["stage"],row["prompt_sha256"]],
               [i,name,mode,STAGE,h]),"schedule")
    check(stamp(row["binary"]) and row["binary"]==group[0]["binary"],"binary")
    check(row["failures"]==[] and row["authenticated"] is True,"primary replay")
    check(row["assisted"] is False and row["supplied_history"] is False and row["foreign_markers"]==[],
          "unassisted")
    data = row["result"]
    narrow = mode!="stock"
    w,rate = (16,53760) if narrow else (32,48640)
    route = dict(C["ROUTE"],kv_group_size=dict(key=w,value=64),kv_allocated_bytes=33792*rate,
                 prompt_ids=None,text=None,native_active_rows=N+63)
    check(same({k:data[k] for k in route},route),"route")
    state = data["active_kv"]
    kv = K16 if narrow else K
    roots = kv["verify"](state,"k"+str(w),h,N)
    ids,a = data["token_ids"],data["recall_probe"]
    check(type(ids) is list and len(ids)==64 and all(type(x) is int and 0<=x<151936 for x in ids),
          "IDs")
    blocks = a["commands"][0][6]
    check(type(blocks) is int and blocks in (64,128,256) and a["prefill_order"] in ("one","split") and
          all(stamp(a[k]) for k in PROOFS) and len({a[k] for k in PROOFS})==3,"operand witness")
    expected = {k:a[k] for k in (*PROOFS,"prefill_order","mlx_prefill_peak_bytes","canonical_k32")}
    expected.update(mode=mode,schema=1,prompt_sha256=h,bytes=65536,commands=commands(mode,ids,blocks),
                    steps=[17]*40,prompt_samples=5120,native_samples=10240)
    check(same(a,expected),"coverage")
    check(row["power"]=="AC Power" and same([row["swapouts"],row["unconfirmed_misses"]],[0,0]) and
          type(row["samples"]) is int and row["samples"]>=2 and type(row["max_gap_ns"]) is int
          and 0<row["max_gap_ns"]<=1500000000 and all(type(x) is int and 0<x<12<<30 for x in
          (row["sampled_peak_bytes"],data["phys_footprint_peak_bytes"],data["resident_bytes"],
           a["mlx_prefill_peak_bytes"])),"resource hold")
    clocks = data["callback_ns"]
    check(type(clocks) is list and len(clocks)==64 and all(type(t) is int and t>0 for t in clocks)
          and all(x<=y for x,y in zip(clocks,clocks[1:])) and type(row["elapsed_ns"]) is int
          and clocks[0]<clocks[-1]<=row["elapsed_ns"] and all(type(v) in (float,int) and math.isfinite(v)
          and v>0 for v in (data["ttft_s"],data["first_text_s"],data["decode_tps"]))
          and data["ttft_s"]<=data["first_text_s"]<=clocks[-1]/1e9 and
          abs(data["ttft_s"]*1e9-clocks[0])<1 and
          abs((clocks[-1]-clocks[0])-63e9/data["decode_tps"])<2,"callbacks")
    stock = group[i-i%3]["result"]
    first = stock["recall_probe"]
    check(blocks==first["commands"][0][6] and first["prefill_order"]==a["prefill_order"],
          "arithmetic drift")
    check(same(a["canonical_k32"],stock["active_kv"] if mode=="shadow" else None),"shadow planes")
    if mode=="shadow":
        check(all(a[k]==first[k] for k in PROOFS),"changed shadow read")
    if mode=="stock" and anchor["state"] is not None:
        check([roots["prefill_sha256"],roots["final_sha256"]]==anchor["state"],"control state")
    if mode!="split":
        check(ids==anchor["ids"],"changed control IDs")
    else:
        shadow = group[i-1]["result"]["active_kv"]
        for phase in ("prefill","final"):
            x,y = (o[phase]["planes"] for o in (shadow,state))
            check(x[0]!=y[0] and x[1:3]!=y[1:3] and x[6:]!=y[6:],"missing key contrast")
            if phase=="prefill" or ids[:63]==stock["token_ids"][:63]:
                check(x[3:6]==y[3:6],"changed layer-zero V")
        check(all(a[k]!=first[k] for k in PROOFS),"missing operand contrast")
    # The registered scorer stays authoritative. This independent parser accepts
    # only the known decimal grammar. Any other visible piece withholds credit.
    grade = C["score"](ids,anchor["gold"])
    check(same(grade,row["original_audit"]),"score mismatch")
    prior = anchor["grade"]
    lost = {key:[label for label,ok in prior[key].items() if ok and not grade[key][label]]
            for key in ("fields","raw","anywhere")}
    diff = next((j for j,(x,y) in enumerate(zip(ids,anchor["ids"])) if x!=y),None)
    flags = []
    if mode=="split":
        if not grade["correct_stopped"] or not grade["format"] or grade["visible_ids"]!=55:
            flags.append("incomplete_or_wrong")
        if grade["stop_id"]!=prior["stop_id"]:
            flags.append("stop_changed")
        if any(lost.values()):
            flags.append("loss")
        if (name in CUT and diff!=CUT[name]) or (name not in CUT and ids[:56]!=anchor["ids"][:56]):
            flags.append("wrong_first_difference")
    return dict(index=i,name=name,mode=mode,positions=grade["correct_positions"],
                fields=grade["fields"],raw=grade["raw"],anywhere=grade["anywhere"],
                strict_stopped=grade["correct_stopped"],visible_ids=grade["visible_ids"],
                lost=lost,first_difference=diff,holds=flags)


def review(rows):
    """An additional gate only. A failure consumes the index and closes the series."""
    check(type(rows) is list and len(rows)<=len(SCHEDULE),"scope")
    cases = history()[0]
    checked,failure = [],None
    for i,row in enumerate(rows):
        try:
            result = verify(row,cases[SCHEDULE[i][0]],i,rows)
            checked.append(result)
            if result["holds"]:
                failure = dict(index=i,kind="scored_negative",codes=result["holds"])
        except (KeyError,TypeError,ValueError,IndexError,OverflowError) as exc:
            failure = dict(index=i,kind="hold",codes=[str(exc) if type(exc) is ValueError else "malformed"])
        if failure:
            check(i==len(rows)-1,"continued after failure")
    status = failure["kind"] if failure else "all_seen_checks" if len(rows)==len(SCHEDULE) else "pending"
    return dict(status=status,rows=checked,first_failure=failure,pending=list(range(len(rows),len(SCHEDULE))),
                orders_passed=len(checked)>=9 and not any(r["holds"] for r in checked[:9]),
                dictionary_passed=status=="all_seen_checks",
                timing_eligible=False,release_qualified=False,eligible_for_unseen=False)


if __name__=="__main__":
    print(json.dumps(history()[1],indent=2,sort_keys=True))

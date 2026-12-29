"""CPU-only historical joins, fixed-prefix ceilings and a prospective secondary veto."""
from hashlib import sha256
from pathlib import Path
import json
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / "Review/docs/prefill/project-cycle2/evidence"
INDEX = {
    "k32-02":"94a76b8a8bdac96859684776123919b6c6cae624873c6fbfca2f17c38f1f606b",
    "order-01":"e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
    "fast-k32-02":"80c1c38600a6c07146e4125ee11d45cd8d02fafcfa0161baf6499b8231d014a1",
}
N, CAP, EOS = 32704, 64, (151643,151645)
PROFILE = "k32-v64-prompt-vfix1"
ROLES = ("reference","shadow","change","observed")
ALIAS = {"archive_logbook":"original"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, pin):
    need(path.is_file() and path.resolve(strict=True)==path,"path")
    data = path.read_bytes()
    need(sha256(data).hexdigest()==pin,"pin")
    return data


def dependency(path,pin):
    f = ROOT/path
    pinned(f,pin)
    return runpy.run_path(str(f))


A = dependency("Research/MixedStateAudit/check.py",
               "ea6c420afa489ae29a159408ffae0ebade136d264673c3f806c145164dff08a2")
F = dependency("Review/Research/ProjectFieldStability/review.py",
               "271d4e517c8ef520ae5e86ff327c61098dcf343ea4651d81685cd2d99f50ab3e")
R,V = A["R"], A["V1"]
same,stamp = V["same"],R["stamp"]
FIRST, REST = R["FIRST"],R["REST"]
ALL = FIRST+REST


def package(name):
    d = PUBLIC/name
    ix = json.loads(pinned(d/"index.json",INDEX[name]))
    report = json.loads(pinned(d/"verified.json",ix["report_sha256"]))
    files = ix["files"]
    def load(key):
        return json.loads(pinned(d/"data"/key,files[key]))
    need(ix["study"]["stopped"] is False and report["complete"] is True and not report["failures"]
         and ix["study"]["pin"]==files["plan.json"]==report["plan_sha256"]
         and ix["study"]["evidence"]==report["evidence_sha256"],"incomplete parent")
    plan = load("plan.json")
    need(plan["checkpoint"]==V["CHECKPOINT"],"checkpoint")
    return plan,report,load


def stream(ids):
    stamp(ids)
    e = next((i for i,x in enumerate(ids) if x in EOS),CAP)
    return ids[:e], ids[e] if e<CAP else None


def grade(ids, target):
    """Additional numeric check only. Private marker scans still require the primary replay."""
    visible,stop = stream(ids)
    need(all(t==220 or 15<=t<=24 for t in visible),"unresolved vocabulary")
    text = "".join(str(t-15) if t!=220 else " " for t in visible)
    runs = re.findall("[0-9]+",text)
    fields = [r for r in runs if len(r)==6]
    def matches(xs):
        return [xs[i:i+1]==[v] for i,v in enumerate(target)]
    return dict(position=matches(fields),raw=matches(runs),present=[v in fields for v in target],
                visible=len(visible),stop=stop,exact=text.split()==target,
                strict=text.split()==target and stop is not None,
                format_ok=len(target)==len(runs)==len(fields),malformed_runs=len(runs)-len(fields))


def canonical(target):
    need(len(target) in (4,8) and len(set(target))==len(target)
         and all(re.fullmatch("[0-9]{6}",t) for t in target),"target")
    return [220 if c==" " else int(c)+15 for c in " ".join(target)]+[151645]


def g64_record(plan, report, raw, name, target, prompt, ordered):
    job, = [j for j in plan["jobs"] if j["n"]==N and j["name"]==name and j["group"] in (64,"g64")]
    i = job["index"]
    row = raw(f"{i:02}.result.json")
    ids = row["token_ids"]
    if ordered:
        r = report["cases"][i]
        need(r["name"]==name and r["arm"]=="g64","wrong comparison")
    else:
        r, = [j["control"] for j in report["pairs"] if j["n"]==N and j["name"]==name]
    # Reuse the reviewed vocabulary only on these exact signed archives.
    scores = F["score"](ids,dict(enumerate(target)))
    visible,stop = stream(ids)
    need(prompt==job["prompt_file_sha256"] and row["prompt_ids"] is row["text"] is None
         and row["kv_group_size"]==64 and row["kv_allocated_bytes"]==33792*46080
         and row["reused_tokens"]==0 and stamp(ids)==r["predictions_sha256"]
         and sum(scores["fields"].values())==r["correct_positions"] and r["exact"] is scores["exact"]
         and r["visible_ids"]==len(visible) and stop==r["stop" if ordered else "stop_id"],"G64 identity")
    return dict(ids=stamp(ids),strict=scores["exact"] and stop is not None,stop=stop,
                position=list(scores["fields"].values()),raw=list(scores["raw"].values()),
                present=list(scores["present"].values()))


def controls():
    """Join only completed prior jobs. No input files, grants or directory enumeration."""
    score = R["controls"]()
    measured = A["anchors"]()
    core,base,craw = package("k32-02")
    order,lists,oraw = package("order-01")
    fast,paired,fraw = package("fast-k32-02")
    need(core["inputs"]==order["inputs"]==fast["inputs"] and
         lists["parent_pin"]==paired["prior"]["plan"]==base["plan_sha256"] and
         lists["parent_evidence"]==paired["prior"]["evidence"]==base["evidence_sha256"],"parent")
    out = {}
    for job in core["jobs"]+order["jobs"]:
        if job["n"]!=N or job["group"]!="k32":
            continue
        ordered = "order" in job
        key = job["name"]
        name = ALIAS.get(key,key)
        i = job["index"]
        raw = (oraw if ordered else craw)(f"{i:02}.result.json")
        ids = raw["token_ids"]
        a = score[name]
        need(raw["prompt_ids"] is raw["text"] is None and raw["reused_tokens"]==0 and
             raw["kv_group_size"]==dict(key=32,value=64) and raw["kv_allocated_bytes"]==33792*48640
             and stamp(ids)==a["ids"] and job["prompt_file_sha256"]==a["prompt"],"profile or ID drift")
        if ordered:
            r = lists["cases"][i]
            keys = [F["C"]["STATIONS"][idx] for idx in job["order"]]
            expected = out["original"]["codebook"]
            need(r["arm"]=="k32" and r["name"]==name and
                 [r["slots"][k]["slot"] for k in keys]==list(range(1,9)),"order")
            bits = [[r["slots"][k][f] for k in keys] for f in ("official","raw_slot","anywhere")]
        else:
            r, = [x["candidate"] for x in base["pairs"] if x["name"]==key and x["n"]==N]
            expected = r["expected"]
            if name=="original":
                keys = [F["C"]["STATIONS"][idx] for idx in order["jobs"][0]["order"]]
            elif len(expected)==4:
                keys = ["early","middle","late","private"]
            else:
                # Use the already verified strict question's own order. No fixture generation.
                inv = {v:k for k,v in expected.items()}
                need(r["exact"] is True and len(inv)==8,"station witness")
                keys = [inv[v] for v in r["raw_runs"]]
            bits = [[r[f][k] for k in keys] for f in ("fields","raw_slot_correct")]
            need(r["stopped"] is True and r["stop_id"]==151645 and not r["foreign_markers"],"core stop")
        target = [expected[k] for k in keys]
        gold = canonical(target)
        g = grade(ids,target)
        need(r["visible"] and r["visible_ids"]==g["visible"]==a["stop"]
             and g["stop"]==151645 and a["strict"] is g["strict"] is r["exact"]
             and sum(g["position"])==r["correct_positions"]==a["grade"]
             and g["format_ok"] is r["format_ok"] and stamp(ids)==r["predictions_sha256"]
             and same(bits,[g["position"],g["raw"],g["present"]][:len(bits)])
             and (not a["strict"] or ids[:len(gold)]==gold),"official disagreement")
        if ordered:
            need(a["expected"]==target and g["stop"]==r["stop"],"ordered labels")
        pair = (order,lists,oraw) if ordered else (core,base,craw)
        origin = g64_record(*pair,key,target,a["prompt"],ordered)
        need(all(not x or y for keyname in ("position","raw","present")
                 for x,y in zip(origin[keyname],g[keyname],strict=True))
             and (not origin["strict"] or g["strict"]),"G64 loss")
        row = dict(ids=ids,prompt=a["prompt"],codebook=expected,target=target,grade=g,g64=origin,kv=None)
        if name in out:
            need(name=="original" and ordered and same(row,out[name]),"duplicate drift")
        out[name]=row
    need(set(out)==set(ALL) and len({row["prompt"] for row in out.values()})==10,"scope")
    for name,x in measured.items():
        need(out[name]["ids"]==x["ids"],"historical IDs")
        out[name]["kv"]=x["kv"]
    audits = {}
    for j in fast["jobs"]:
        if not j["audit"]:
            continue
        i = j["index"]
        t = fraw(f"{i:02}.trace.json")
        r = paired["rows"][i]
        name = ALIAS.get(j["name"],j["name"])
        row = out[name]
        kv = t["route"]["active_kv"]
        ck = V["verify"](kv,"k32",row["prompt"],N)
        need(t["route"]["audit"] is True and t["route"]["arm"]==j["arm"]==r["arm"]
             and j["prompt_file_sha256"]==row["prompt"]==t["route"]["prompt_sha256"]
             and same(ck,r["cache"]) and r["audit"] is True and r["case"]==j["name"]
             and r["matching_ids"]==64 and r["ids_sha256"]==stamp(row["ids"])
             and fraw(f"{i:02}.result.json")["token_ids"]==row["ids"],"audit mismatch")
        if row["kv"] is not None:
            need(same(row["kv"],kv),"incompatible active roots")
        row["kv"]=kv
        audits.setdefault(name,[]).append(j["arm"])
    need(set(audits)=={"original","agent_a","agent_b","archive_dictionary"} and
         all(sorted(v)==["native","reference"] for v in audits.values()),"fast coverage")
    return {k:out[k] for k in ALL}


def projected(g):
    return (sum(g["position"]),sum(g["raw"]),int(g["strict"]))


def attainable(row, frozen):
    """Pareto points (official fields, raw slots, strict). No suffix is generated."""
    need(type(frozen) is int and 0<=frozen<=CAP,"prefix length")
    ids, g = row["ids"], row["grade"]
    ref = canonical(row["target"])
    total = len(row["target"])
    if g["strict"] or frozen>g["visible"]:
        return {projected(g)}
    if ids[:frozen]==ref[:frozen]:
        return {(total,total,1)}
    # Only one untreated ordinary error can be frozen before EOS.
    need(total==8 and 42<frozen<=48==g["visible"] and ids[:42]==ref[:42] and
         ids[42]!=ref[42] and ids[42:48]==ref[49:55],"unrecognized miss")
    # Keeping slot 7 six digits permits only slot 8 to be repaired.
    # An incomplete run can be separated immediately. At length 6 it
    # first needs one extra digit. The two remaining six-digit numbers,
    # two boundaries and EOS must fit before truncation.
    required = int(frozen==48)+1+6+1+6+1
    need(required<=CAP-frozen,"insufficient budget")
    return {(7,7,0),(8,6,0)}


def frontier(bank,frozen):
    points={(0,0,0)}
    for row in bank.values():
        points = {(a+x,b+y,c+z) for a,b,c in points for x,y,z in attainable(row,frozen)}
    return [list(p) for p in sorted(points)]


def summary(bank):
    need(tuple(bank)==ALL,"cases")
    def total(names,arm="grade"):
        points=[projected(bank[n][arm]) for n in names]
        return dict(questions=len(names),fields=sum(len(bank[n]["target"]) for n in names),
                    positions=sum(x for x,y,z in points),raw=sum(y for x,y,z in points),
                    strict_stopped=sum(z for x,y,z in points),
                    stopped=sum(bank[n][arm]["stop"] is not None for n in names))
    regimes = []
    for cut in range(65):
        points = frontier(bank,cut)
        if regimes and regimes[-1]["points"]==points:
            regimes[-1]["to"]=cut
        else:
            regimes.append({"from":cut,"to":cut,"points":points})
    details = {}
    for n,row in bank.items():
        g = row["grade"]
        ref = canonical(row["target"])
        diff = next((i for i,t in enumerate(ref) if t!=row["ids"][i]),None)
        details[n]=dict(fields=len(row["target"]),correct=sum(g["position"]),strict=g["strict"],
                        stop_index=g["visible"],first_error=diff)
    return dict(observed=total(ALL),g64=total(ALL,"g64"),orders=total(("original","sham","exchange")),
                first_stage=total(FIRST),other_five=total(REST),
                stock_k32=details,
                active_pairs=[k for k in ALL if bank[k]["kv"]],
                missing_historical_active=[k for k in ALL if not bank[k]["kv"]],
                coverage_unit="one prepared prompt SHA per question",prefix_ceiling=regimes,
                point_columns=["official_positions","raw_slots","strict_stopped"],
                dispatch_allowed=False,release_qualified=False)


def check_arm(row, ref, siblings):
    """Supplement an already authenticated physical replay. Never trust a summary as parity."""
    ids,kv = row["ids"],row["kv"]
    stamp(ids)
    V["verify"](kv,"k32",ref["prompt"],N)
    role = row["role"]
    expected = ref["ids"]
    old = ref["kv"] if not siblings else siblings[0]["kv"]
    side = row["side"]
    if role=="reference":
        need(side is None,"reference sidecar")
    else:
        need(type(side) is dict and set(side)=={"sha256","after","groups","changed","applied"}
             and V["stamp"](side["sha256"]) and side["sha256"]==side["after"]
             and all(type(side[k]) is int for k in ("groups","changed","applied"))
             and 0<side["changed"]<=side["groups"]==N*40*8*2
             and side["applied"]==(0 if role=="shadow" else 63*side["changed"]),"missing correction identity")
        if len(siblings)>1:
            need(all(side[k]==siblings[1]["side"][k] for k in ("sha256","changed")),"changed correction")
    if role in ROLES[:2]:
        need(ids==expected,"stock trajectory drift")
        if old is not None:
            need(same(kv,old),"stock state drift")
    else:
        need(ids[0]==expected[0] and same(kv["prefill"],old["prefill"]),"prefill drift")
        # Reject an indistinguishable Layer 0 cache on differing consumed histories too.
        # A real quantized collision would be inconclusive under this conservative test.
        same_first_layer = kv["final"]["planes"][:6]==old["final"]["planes"][:6]
        need(same_first_layer==(ids[:-1]==expected[:-1]),"layer 0 input drift")
        if role=="observed":
            need(ids==siblings[2]["ids"] and same(kv,siblings[2]["kv"]),"observer drift")
    g = grade(ids,ref["target"])
    need(same(row["primary"],dict(exact=g["exact"],positions=sum(g["position"]),assisted=False,
                                  visible=g["visible"],stop=g["stop"],foreign=False)),"primary score drift")
    diff = next((j for j,(a,b) in enumerate(zip(expected,ids,strict=True)) if a!=b),None)
    late = diff is not None and diff>min(g["visible"],ref["grade"]["visible"])
    losses = {k:[i+1 for i,(a,b) in enumerate(zip(ref["grade"][k],g[k],strict=True)) if a and not b]
              for k in ("position","raw","present")}
    accepted = canonical(ref["target"])==ids[:g["visible"]+1]
    return dict(positions=sum(g["position"]),raw=sum(g["raw"]),strict=g["strict"],
                stopped=g["stop"] is not None,stop=g["stop"],visible=g["visible"],
                exact=g["exact"],format_ok=g["format_ok"],malformed_runs=g["malformed_runs"],first_difference=diff,
                post_stop_only=late,losses=losses,exact_order_and_stop=accepted)


def assess(records):
    """One fixed ordered stream of preverified rows or one spent failure. No trial files."""
    bank = controls()
    need(type(records) is list and len(records)<=4*len(bank),"length")
    rows, siblings, first = [],[],None
    for i,row in enumerate(records):
        need(first is None,"continued after hold")
        n,role = ALL[i//4],ROLES[i%4]
        ref = bank[n]
        need(type(row) is dict and row.get("name")==n and row.get("role")==role and
             row.get("prompt")==ref["prompt"] and row.get("profile")==PROFILE and
             type(row.get("index")) is int and row["index"]==i,"attempt identity")
        if role=="reference":
            siblings=[]
        common={"index","name","role","profile","prompt"}
        item=dict(index=i,name=n,role=role,verified=False)
        if "failure" in row:
            need(set(row)==common|{"failure"} and row["failure"] in
                 ("start","orphan","guard","process","privacy","verification","resource"),"failure kind")
            first=dict(index=i,kind="technical",reason=row["failure"])
        else:
            need(set(row)==common|{"side","ids","kv","primary"},"record fields")
            try:
                item["grade"]=check_arm(row,ref,siblings)
            except (KeyError,IndexError,TypeError,ValueError,OverflowError):
                first=dict(index=i,kind="technical",reason="identity, vocabulary, state or scorer")
            else:
                item["verified"]=True
                if role in ROLES[2:] and not item["grade"]["exact_order_and_stop"]:
                    first=dict(index=i,kind="quality",reason="lost or incomplete answer")
                siblings.append(row)
        rows.append(item)
    measured = [r["grade"] for r in rows if r["role"]=="change" and r["verified"]]
    witnessed = sum(r["role"]=="observed" and r["verified"] for r in rows)
    need(witnessed<=len(measured),"observer count")
    return dict(status="held" if first else "fully_checked" if witnessed==len(bank) else "pending",
                first_hold=first,spent=len(records),untested_indices=list(range(len(records),4*len(bank))),
                checked_candidate_answers=len(measured),missing_candidate_answers=len(bank)-len(measured),
                unattempted_candidate_cases=[n for j,n in enumerate(ALL) if 4*j+2>=len(records)],
                unattempted_cases=list(ALL[(len(records)+3)//4:]),witnessed_pairs=witnessed,
                observed_positions=sum(g["positions"] for g in measured),
                observed_raw=sum(g["raw"] for g in measured),observed_stops=sum(g["stopped"] for g in measured),
                observed_strict=sum(g["strict"] for g in measured),
                target_fields=64,target_answers=10,rows=rows,
                eligible_for_release=False,dispatch_allowed=False)


if __name__=="__main__":
    print(json.dumps(summary(controls()),sort_keys=True,indent=2))

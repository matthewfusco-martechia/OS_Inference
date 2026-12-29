"""Public aggregate ceiling and future numeric veto. No model, tokenizer or trial folder."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
p = HERE/"layout.py"
if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!="c42c97ace76ba9e6117a62945a37e52dc1fc48db01fb9ffa0989c642e68532ea":
    raise ValueError("layout drift")
L = runpy.run_path(str(p))
check = L["require"]
PUBLIC = HERE.parents[1]/"Review"
EVIDENCE = PUBLIC/"docs/prefill/project-cycle2/evidence"
PINS = {
    "k32-02":"dc6b05ce96b42ef14dead9a7ea8bcf234dc64442cfb2c2860052a71713058f6b",
    "order-01":"435204c687c9fe3b87193452433836ea941a341de5072dbee9ba53e831eedd04",
    "choice-01":"81c781c13d61c96bbfbef221cc101d14ccc3cd4a716855fc749d956420a4dcc3",
    "digit-01":"bfec8b873a963b3f7459c0f5ee068b81fbf4c7f41c85350bfcdf2d596fd7bfea",
    "lh-01":"8d5b8b24cc069312eb7d6b3e05864c546df85df9466dc82d00f85928ee0e9eda",
    "hsk-01":"4cb5ff2ea9233e8a046a54c135da5d5b5b90d6ce172010d924560813507c6806",
    "older-01":"2a14fad37d8cd958d4d3efbf246c61b36a9f51f9eba2a98fe4804ca7fbcc9889",
}
FIELD = "34aa46880833f0e9672d611a67a803f2bb50dfb39ed37f38ad7b824b839b8240"
# Names are historical labels of completed public jobs only.
FIRST = ("baseline","held_out_dictionary","original","sham","exchange")
REST = ("agent_b","agent_a","archive_dictionary","held_out_logbook","chat")
ORDERS = ("original","exchange","sham")


def read(path,pin):
    check(path.resolve()==path and path.is_file(),"redirected evidence")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest()==pin,"changed evidence")
    return json.loads(raw)


def stamp(ids):
    check(type(ids) is list and len(ids)==64 and all(type(i) is int and 0<=i<151936 for i in ids),
          "64 predictions required")
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def controls():
    """Only score metadata and plan hashes. No prompt file is opened."""
    out = {}
    core,orders = [read(EVIDENCE/k/"verified.json",PINS[k]) for k in ("k32-02","order-01")]
    check(core["complete"] and orders["complete"] and orders["parent_pin"]==core["plan_sha256"]
          and orders["parent_evidence"]==core["evidence_sha256"],"historical link")
    for group,doc in (("k32-02",core),("order-01",orders)):
        plan = read(EVIDENCE/group/"data/plan.json",doc["plan_sha256"])
        for j in plan["jobs"]:
            if j["n"]!=32704 or j["group"]!="k32":
                continue
            name = j["name"]
            if group=="k32-02":
                r, = [x["candidate"] for x in core["pairs"] if x["n"]==32704 and x["name"]==name]
                name = "original" if name=="archive_logbook" else name
                case = dict(grade=r["correct_positions"],strict=r["exact"] and r["stopped"],
                            size=len(r["fields"]),stop=r["visible_ids"],ids=r["predictions_sha256"],
                            prompt=j["prompt_file_sha256"])
                if name=="original":
                    codes = r["expected"]
            else:
                r = orders["cases"][j["index"]]
                check(r["name"]==name and r["arm"]=="k32" and r["stop"]==151645,"wrong order")
                case = dict(grade=r["correct_positions"],strict=r["exact"],size=len(r["slots"]),
                            stop=r["visible_ids"],ids=r["predictions_sha256"],prompt=j["prompt_file_sha256"])
                if name=="original":
                    check(out[name]==case,"repeated logbook drift")
                # Offline grading only. Never supplied to any cache, kernel or model.
                case["expected"] = [codes[k] for k in sorted(r["slots"],key=lambda k:r["slots"][k]["slot"])]
            out[name]=case
    check(set(out)==set(FIRST+REST) and len({r["prompt"] for r in out.values()})==10,"scope")
    return out


def answer(anchor,control,candidate,prompt_sha256):
    """Additional veto after an official scorer replay. No credit for the forced suffix."""
    check(stamp(control)==anchor["ids"] and prompt_sha256==anchor["prompt"],"wrong control")
    stamp(candidate)
    def end(ids):
        return next((j for j,t in enumerate(ids) if t in (151643,151645)),64)
    stop = end(control)
    check(stop==anchor["stop"]<64 and control[stop]==151645,"wrong control stop")
    if anchor["strict"]:
        required = control[:stop+1]
    else:
        required = [220 if c==" " else int(c)+15 for c in " ".join(anchor["expected"])]+[151645]
    check(len(required)==7*anchor["size"],"unsupported answer")
    k = end(candidate)
    diff = next((i for i,(a,b) in enumerate(zip(control,candidate)) if a!=b),None)
    visible = candidate[:k+1]
    return dict(stop_index=k if k<64 else None,through_stop_exact=visible==required,
                first_changed_id=diff,first_changed_visible=diff if diff is not None and diff<=min(k,stop) else None)


def review():
    a = controls()
    f = read(PUBLIC/"Research/ProjectFieldStability/report.json",FIELD)
    d = {k:read(EVIDENCE/k/"verified.json",pin) for k,pin in PINS.items()}
    names = [k for k in a if k not in ("sham","exchange")]
    def summary(keys):
        return dict(questions=len(keys),right=sum(a[k]["grade"] for k in keys),
                    fields=sum(a[k]["size"] for k in keys),strict_stopped=sum(a[k]["strict"] for k in keys))
    core,orders,both = map(summary,(names,ORDERS,a))
    p = f["policies"]["K32"]
    check([core["right"],core["strict_stopped"]]==[p["core_right"],p["core_strict_stopped"]]
          and {k for k,v in a.items() if not v["strict"]}=={"sham","original"},"core scorer")
    margins = {}
    for pair in d["choice-01"]["pairs"]:
        name = pair["name"]
        for i in pair["indices"]:
            case = d["choice-01"]["cases"][i]
            check(stamp(case["token_ids"])==a[name]["ids"] and
                  case["state"]["prompt_sha256"]==a[name]["prompt"],"observer mismatch")
        for q in pair["decisions"]:
            if q["first_error_here"]:
                check(q["prefix"]=="correct","prior error")
                margins[name]=dict(index=q["index"],raw_gap=-q["expected_minus_alternative"]["raw"])
    digit = d["digit-01"]
    check(digit["contrast"]["first_difference"]==43 and not digit["contrast"]["common_history_at_48"]
          and stamp(digit["cases"][0]["token_ids"])==a["original"]["ids"],"digit mismatch")
    for name in ("hsk-01","lh-01"):
        ref,shadow,changed = d[name]["cases"]
        check(ref["exact"] and shadow["exact"] and stamp(ref["token_ids"])==stamp(shadow["token_ids"])
              ==a["held_out_dictionary"]["ids"] and changed["correct_positions"]==6 and
              changed["slots"]["Maple"]["source"]=="Elm","dictionary control")
    check(d["hsk-01"]["decision"]["first_difference_from_control"]==0 and
          d["older-01"]["cases"][2]["differences_vs_anchor"]==[62],"history controls")
    mixed = L["ledger"]()
    maximum = max(n for n in range(41) if L["ledger"](n)["fits"])
    order_peak = max(x["peak_bytes"] for x in d["order-01"]["cases"] if x["arm"]=="k32")
    core_peak = round(d["k32-02"]["long"]["candidate"]["max_sampled_gib"]*(1<<30))
    return dict(measured=dict(core=core,three_orders_one_document=orders,deduplicated=both,
                gaps_at_correct_histories=margins,digit_43_birch_minus_cedar=[
                    digit["cases"][i]["decision"]["birch_minus_cedar"]["raw"] for i in (1,3)],
                k32_core_peak_bytes=core_peak,k32_order_peak_bytes=order_peak),
                upper_bound_on_seen_gains=dict(positions=both["fields"]-both["right"],
                                               answers=both["questions"]-both["strict_stopped"]),
                candidate=mixed,ledger_max_layers=maximum,
                sampled_headroom_if_only_payload_changed=L["PROCESS_CAP"]-max(core_peak,order_peak)-mixed["added_persistent"],
                physical_peak=None,accuracy=None,timing=None,launch_allowed=False,release_qualified=False)


if __name__=="__main__":
    print(json.dumps(review(),sort_keys=True,indent=2))

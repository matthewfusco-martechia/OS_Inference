"""Offline M5 evidence matching. No launch, reservation, grant or mutable state."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = Path("docs/prefill/project-cycle2")
PINS = "cbbd02aa730ef92e6320295c7ef0d7d7b5c65067a054acdffee638e21ebabbe2"
GIB = 1 << 30
CAP = 12 * GIB
KV = 2560 << 20
AC, FIRST, FAST, REFERENCE = "ac-02","fast-k32-01","fast-k32-02","k32-02"


def require(value):
    if not value:
        raise ValueError("Unrecognized calibration")


def unique(fields):
    require(len(fields)==len(dict(fields)))
    return dict(fields)


def parse(raw):
    def invalid(_):
        raise ValueError("Nonfinite")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)


def canonical(data):
    return json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":"))


def public(path,pin=None):
    require(path.resolve()==path and path.is_file() and path.stat().st_size<=2**20)
    data=path.read_bytes()
    require(pin is None or sha256(data).hexdigest()==pin)
    return data


def load(repo):
    root=Path(repo).resolve()
    doc=root/DOC
    pins=parse(public(HERE/"pins.json",PINS))
    index=parse(public(doc/"catalog.json"))
    require(index["schema"]==1 and type(index["schema"]) is int)
    selected=pins["studies"]
    rows=index["studies"]
    plans={item["catalog"]["registration"] for item in selected.values()}
    # Additions in other studies are independent. A further attempt on
    # one of our plans must undergo review before any ranking can resume.
    require({k for k,v in rows.items() if v["registration"] in plans}==set(selected))
    studies={}
    for name,pin in selected.items():
        row=rows[name]
        require(canonical(row)==canonical(pin["catalog"]))
        item=parse(public(doc/"evidence"/name/"summary.json",pin["summary_sha256"]))
        plan=(item["scenario"]["ac_plan"] if name==AC else
              next(item[k] for k in ("pin","plan_sha256","registration") if k in item))
        require(plan==row["registration"])
        studies[name]=item
    details=parse(public(root/"Research/ProjectRouteRegret/report.json",pins["ac_detail_sha256"]))
    require(details["plan"]==rows[AC]["registration"] and details["host"]=="Apple M5 Pro"
            and details["declared_ram_bytes"]==48*GIB and details["power"]=="AC Power"
            and details["host_attested"] is False and details["verified_process_bounds"] is None)
    # The public compact K32 timing summary contains through-stop *parity*,
    # not an answer score. Keep the separately published prose grade labelled.
    line,=[s for s in public(doc/"README.md").splitlines()
           if sha256(s).hexdigest()==pins["k32_quality_paragraph"]]
    require(b"(evidence/fast-k32-01/verified.json)" in line and
            b"Both paths scored 23/24 fields and 3/4 strict replies." in line)
    return selected,studies,details


def lineage(rows):
    a,b,base=rows[FIRST],rows[FAST],rows[REFERENCE]
    require(a["plan_sha256"]==b["plan_sha256"] and a["evidence_sha256"]!=b["evidence_sha256"]
            and a["prior"]==b["prior"] and a["complete"] is False and a["failures"]
            and a["timed_pairs"]==0 and b["prior"]["plan"]==base["plan_sha256"]
            and b["prior"]["evidence"]==base["evidence_sha256"]
            and base["group_sizes"]=={"key":32,"value":64} and base["complete"] is True
            and b["complete"] is True and not b["failures"] and not b["release_qualified"]
            and b["checked_processes"]==b["attempts"]==16 and b["matched_ids"]==b["compared_ids"]==1024
            and b["matched_active_pairs"]==b["audit_pairs"]==4 and b["matched_through_stop_pairs"]==8)
    require(rows["control8k-01"]["parent_pin"]==base["plan_sha256"]
            and rows["control8k-01"]["parent_evidence"]==base["evidence_sha256"])
    require(rows["tight-01"]["allocation_bound_bytes"] is None and
            not any(rows["tight-01"][k] for k in ("adaptive_authority","timing_eligible","persistent_use")))


def minimum(n,group,peak):
    # Four-bit codes plus two BF16 coefficients per group per K and V.
    row=40*8*(64+4*(128//group)+64+4*2)
    pitch=9728 if n==8192 else 33792
    return dict(row_bytes=row,cli_kv_bytes=pitch*row,protected_chat_bytes=2560*row,
                kv_with_chat_bytes=(pitch+2560)*row,
                project_kv_with_chat_bytes=(pitch-1024+2560)*row,
                undercharge_using_project_bytes=1024*row,rounded_up_sample_bytes=ceil(peak*GIB))


def profile(n,group,pins,rows,detail):
    name=AC if group==64 else FAST
    pin=pins[name]
    key=str(n)
    if name==AC:
        fresh=rows[name]["timings"][key]
        old,new=fresh["mean_original_s"],fresh["mean_current_s"]
        facts=detail["lengths"][key]
        ref,alt=facts["routes"]
        quality=facts["per_arm"]
        require(quality["pairs_with_all_64_equal"]==quality["requests"]==4
                and quality["fields"]==fresh["correct_fields"]*2
                and quality["fields_total"]==fresh["total_fields_per_panel"]*2
                and quality["timed_active_hashes"]==0)
        fields,possible=quality["fields"],quality["fields_total"]
        correct,cap,wrong=quality["correct"],quality["truncated"],quality["wrong"]
        wins=sum(t>0 for t in fresh["pair_savings_pct"].values())
        peak=max(fresh["peak_gib"].values())
        audits=quality["separate_dictionary_audit_pairs"]+quality["separate_logbook_audit_pairs"]
        grade="RouteRegret AC-02 repeated observations"
    else:
        item=rows[name]
        times=item["timed_pair_metrics"]["ttft_s"]
        old,new=times["reference_mean"],times["native_mean"]
        ref,alt="K32/V64 reference","K32/V64 native"
        wins=item["ttft_wins"]
        peak=item["peak_gib"]
        require(item["timed_pairs"]==4 and item["stopped_before_limit"]==16 and item["faster_screen"])
        fields,possible,correct,cap,wrong=23,24,3,0,1
        audits=item["matched_active_pairs"]
        grade="Published Fast-K32 narrative, not inferred from matching predictions"
    require(0<peak<12 and wins==4 and 0<new<old and correct+cap+wrong==4)
    sizes=minimum(n,group,peak)
    if name==AC:
        require(sizes["kv_with_chat_bytes"]==facts["required_kv_with_chat_bytes"])
    ticket=dict(study=name,registration=pin["catalog"]["registration"],stamp=pin["catalog"]["stamp"],
                summary_sha256=pin["summary_sha256"],
                host=detail["host"],power=detail["power"],ram_bytes=detail["declared_ram_bytes"],
                model="Qwen3-14B affine4 group64 YaRN4",phase="fresh-prepared-first-ID",
                n=n,width=2048 if n==8192 else 2044,forced_ids=64,reused_ids=0,kv_bits=4,
                k_group=group,v_group=64,pitch=9728 if n==8192 else 33792)
    return dict(ticket=ticket,control=ref,alternative=alt,original_s=old,current_s=new,
                saved_pct=100*(1-new/old),wins=wins,paired_requests=4,
                matching_64_id_timing_pairs=4,separate_active_pairs=audits,timed_active_proof_pairs=0,
                strict=correct,wrong=wrong,truncated=cap,correct_fields=fields,possible_fields=possible,
                score_source=grade,minimum=sizes,prior_stopped=FIRST if name==FAST else None)


def exclusions(rows):
    other={}
    for name in ("rolling-01","operand-01","locality-01"):
        stages=rows[name]["lengths"]
        require(not rows[name]["reader_test_authorized"] and
                all(not v.get("resident_screen_pass",v.get("screen_pass",True)) for v in stages.values()))
        other[name]=dict(reason="operator_gate_failed",bundle_saved_pct={
            k:v["all_roles"]["saved_pct"] for k,v in stages.items()})
    for name in ("pairedattn-01","stag-01"):
        require(not rows[name]["advance_to_first_reads"])
        other[name]=dict(reason="operator_gate_failed",long_saved_pct=rows[name]["long_totals"]["saved_pct"])
    other["half-01"]=dict(reason="synthetic_operator_only",promotion=rows["half-01"]["promotion"])
    other["tight-01"]=dict(reason="different_pitch_no_timing_or_bound",
                           verified=rows["tight-01"]["verified"],g64_capacity_reduction=1024*46080)
    other["sharedk32-32704-01"]=dict(reason="shared_project_not_fresh",
                                    timing_eligible=rows["sharedk32-32704-01"]["timing_eligible"])
    other["control8k-01"]=dict(reason="arithmetic_change",changed_ids=rows["control8k-01"]["original_changed_ids"])
    for name in ("v32-01","range-01"):
        require(not rows[name]["complete"] and rows[name]["failures"])
        other[name]=dict(reason="stopped_quality_loss")
    other[FIRST]=dict(reason="stopped_control",attempts=rows[FIRST]["attempts"],
                      accepted=rows[FIRST]["checked_processes"],failures=rows[FIRST]["failures"])
    other[REFERENCE]=dict(reason="K32_quality_parent_only",exact=rows[REFERENCE]["long"]["candidate"]["exact"],
                          prompts=rows[REFERENCE]["long"]["prompts"])
    return other


def fallback(reason):
    return dict(action="existing_policy",live_winner=None,grant=False,launch=False,
                historical_comparator=None,blockers=[reason])


def match(request,profiles):
    if type(request) is not dict or set(request)!={"ticket","kv_bytes","host_bytes","process_bytes",
                                                   "other_reserved_bytes","chat_scratch_bytes"}:
        return fallback("incomplete_or_unknown_scope")
    if type(request["ticket"]) is not dict:
        return fallback("unmatched_device_profile_or_attempt")
    matched=[v for v in profiles if canonical(request["ticket"])==canonical(v["ticket"])]
    if len(matched)!=1:
        return fallback("unmatched_device_profile_or_attempt")
    if any(type(v) is not int or v<0 or v>48*GIB for k,v in request.items() if k!="ticket"):
        return fallback("invalid_resource_input")
    item=matched[0]
    mem=item["minimum"]
    blockers=[]
    if mem["kv_with_chat_bytes"]>min(KV,request["kv_bytes"]):
        blockers.append("protected_kv")
    floor=mem["rounded_up_sample_bytes"]
    if floor>=min(CAP,request["process_bytes"]):
        blockers.append("sample_veto_process")
    # Counterfactual replay only. Do not add CLI KV again to sampled process
    # memory. Reserve unallocated chat KV and caller-declared outside charges.
    need=floor+mem["protected_chat_bytes"]+request["other_reserved_bytes"]+request["chat_scratch_bytes"]
    if need>request["host_bytes"]:
        blockers.append("sample_veto_host")
    comparator=None if blockers else item["alternative"]
    if item["strict"]!=item["paired_requests"]:
        blockers.append("incorrect_or_capped")
    if item["timed_active_proof_pairs"]!=item["paired_requests"]:
        blockers.append("no_same_request_state")
    if item["prior_stopped"]:
        blockers.append("same_plan_stopped_attempt_retained")
    blockers.extend(["no_verified_peak_bound","no_live_device_or_binary_attestation","no_release_qualification"])
    return dict(action="existing_policy",live_winner=None,grant=False,launch=False,
                study=item["ticket"]["study"],historical_comparator=comparator,
                protected_kv_bytes=mem["kv_with_chat_bytes"],illustrative_host_bytes=need,
                observed_host_gap_bytes=max(0,need-request["host_bytes"]),blockers=blockers)


def example(ticket):
    # Independent reservation scenario, not a live host inventory.
    return dict(ticket=ticket,kv_bytes=KV,host_bytes=CAP,process_bytes=CAP,
                other_reserved_bytes=960<<20,chat_scratch_bytes=64<<20)


def review(repo=ROOT):
    pins,rows,detail=load(repo)
    lineage(rows)
    items=[profile(n,g,pins,rows,detail) for n,g in ((8192,64),(32704,64),(32704,32))]
    excluded=exclusions(rows)
    require(set(excluded)|{AC,FAST}==set(pins) and all(
        p["catalog"]["stopped"]==(k in (FIRST,"range-01","v32-01")) for k,p in pins.items()))
    return dict(schema=1,profiles=items,excluded=excluded,
                resources_example=[match(example(x["ticket"]),items) for x in items],
                scope="Historical comparisons on different panels. No cross-profile latency ranking. "
                      "Ceiling-rounded sampled bytes may veto a hypothetical replay, never certify fit. "
                      "No weights, prompts, execution, attestation, verified bounds or dispatch grant.")


def decide(request,repo=ROOT):
    try:
        return match(request,review(repo)["profiles"])
    except (ValueError,OSError,TypeError,KeyError,StopIteration,RecursionError):
        return fallback("invalid_input_or_evidence")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--repo",type=Path,default=ROOT)
    cli.add_argument("--stdin",action="store_true",help="read one hypothetical request as JSON")
    options=cli.parse_args()
    if options.stdin:
        try:
            raw=sys.stdin.buffer.read(65537)
            require(len(raw)<=65536)
            out=decide(parse(raw),options.repo)
        except (ValueError,RecursionError):
            out=fallback("invalid_request")
    else:
        out=review(options.repo)
    print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))

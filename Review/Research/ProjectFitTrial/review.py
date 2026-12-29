"""Authenticate the prerequisite, receipt, exact controls and predeclared recovery rule."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
LAYER = "7141a34260fbcb2db0bb17f4943adca47d33282f56f0acc720c1324e6a60950c"
CRITERIA = "7f5e1d91ad7b8574299cc9b2acb6bb656de074966e980620f95d8ef260518e54"
FIT = "86f1d2f983e3c769165f4c9cc3fa4dd0457fcfd29b5edc7e65d982e5d80facfa"
OPERAND = "ade1e154cf5992075d39297855adac6eeadc0473f3f97d18ec30f2ea06904c95"
DRIVER = "22f4f21f000e076638a748ca762517324f35e509c5894609a04355e3f537dd58"
path = HERE.parent/"ProjectLayerHistory/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=LAYER:
    raise ValueError("layer helper")
L = runpy.run_path(str(path))
R,E,O,V,g,N,check,read,digest,encode,parse = (L[k] for k in
    ("R","E","O","V","g","N","check","read","digest","encode","parse"))
for name,h in (("ProjectRecoveryCriteria/fit.py",FIT),("ProjectFitOperand/study.py",DRIVER)):
    path = HERE.parent/name
    check(path.resolve()==path and digest(read(path))==h,"operand dependency")
P = O["trusted"](HERE.parent/"ProjectFitOperand/review.py",OPERAND)
C = O["trusted"](HERE.parent/"ProjectRecoveryCriteria/criteria.py",CRITERIA)
CASES,MODES = C["CASES"],C["MODES"]
SCHEDULE = [(k,m) for k in CASES for m in MODES]
PROMPTS = {k:R["PROMPTS"][R["D"] if k=="dictionary" else k] for k in CASES}
EXTRA = {"active_kv","native_active_rows","fit_probe","callback_ns"}
STOPS = (151643,151645)
LIMIT = 12<<30
# One full write has 64+16+2+2 bytes of input and 2+2+4 bytes of
# outputs per group. Seven 256-byte guards on each side are also charged.
MIN_METAL = 2044*32*92 + 7*512
MAX_METAL = 8<<20
check(C["GROUPS"]==41859840 and MODES==P["MODES"]==("off","shadow","fit")
      and C["ROUTE"]==V["ROUTE"] and CASES==("sham","dictionary","original","exchange"),"scope")


def operand(triple):
    """A caller-supplied external pin and evidence, never a claimed order or verdict."""
    folder,pin,evidence = triple
    proof = P["replay"](Path(folder),pin,evidence)
    check(proof["verified_synthetic_operands"] is True and proof["stage"]==P["STAGE"] and
          proof["prefill_order"] in C["F"]["PATHS"][1:] and proof["model_executed"] is False
          and proof["modes"]==list(MODES),"operand prerequisite")
    return proof


def history():
    anchors,summary = C["history"]()
    for k in CASES:
        name = R["D"] if k=="dictionary" else k
        a = anchors[k]
        check(a["prompt"]==PROMPTS[k] and a["ids"]==R["anchor"](name)
              and a["grade"]["correct_positions"]=={"sham":6,"original":7}.get(k,8)
              and (a["state"] is None)==(k=="dictionary"),"anchor linkage")
    return anchors,summary["index_sha256"]


def marker(m,name,mode,order):
    check((name,mode) in SCHEDULE and order in C["F"]["PATHS"][1:],"request")
    active,fit = mode!="off",mode=="fit"
    counts = m["outcomes"]
    check(type(counts) is list and len(counts)==6 and
          all(type(x) is int and x>=0 for x in counts) and counts[0]==0
          and sum(counts)==(C["GROUPS"] if active else 0)
          and (counts[1]>0)==active,"coefficient histogram")
    scratch,peak = m["metal_high"],m["mlx_peak_bytes"]
    check(type(scratch) is int and (MIN_METAL<=scratch<=MAX_METAL if active else scratch==0)
          and type(peak) is int and 0<peak<=48<<30,"reported peak")
    changed = [m[k] for k in ("changed_history","changed_decode")]
    check(all(type(n) is int and (0<n<=min(5120,32*counts[1]) if fit else n==0)
              for n in changed),"fit operand witness")
    want = dict(mode=mode,prompt_sha256=PROMPTS[name],order=order,steps=[17]*40,end=[N]*40,
                outcomes=counts,proposals=counts[1],selected=counts[1] if fit else 0,
                checked_prefill=5120,checked_decode=5120,changed_history=changed[0],
                changed_decode=changed[1],guards=4480 if active else 0,metal_high=scratch,
                witness_bytes=32768,mlx_peak_bytes=peak)
    check(R["same"](m,want),"fit receipt or order")
    return {k:v for k,v in want.items() if k not in ("steps","end","mode","prompt_sha256")}


def verify(row,name,mode,order,anchor):
    check(R["same"]({k:row[k] for k in C["ROUTE"]},C["ROUTE"]) and
          R["same"](row["native_active_rows"],N+63),"K32 route")
    if row["prompt_ids"] is not None:
        check(O["lib"]["valid_ids"](row["prompt_ids"],N)
              and digest(encode(row["prompt_ids"])[:-1])==PROMPTS[name],"prompt digest")
    ids = row["token_ids"]
    check(O["lib"]["valid_ids"](ids,64),"64 predictions")
    stop = next((i for i,t in enumerate(ids) if t in STOPS),None)
    state = R["kv"]["verify"](row["active_kv"],"k32",PROMPTS[name],N)
    proof = marker(row["fit_probe"],name,mode,order)
    diff = [i for i,t in enumerate(ids) if t!=anchor["ids"][i]]
    return dict(**state,**R["callbacks"](row,stop),**proof,stop_index=stop,
                first_difference=diff[0] if diff else None,differences_vs_anchor=diff,
                stop_id=ids[stop] if stop is not None else None,
                predictions_sha256=O["stamp"](ids),prior_ids_sha256=O["stamp"](anchor["ids"]))


def compare(off,row,mode):
    """Only layer 0 has the same prefill inputs regardless of earlier fitted reads."""
    check(mode in ("shadow","fit"),"comparison")
    a,b = off["active_kv"],row["active_kv"]
    check(a["prompt_sha256"]==b["prompt_sha256"],"mixed state")
    same_input = off["token_ids"][:63]==row["token_ids"][:63]
    holds,changed = [],{}
    for stage in ("prefill","final"):
        diff = [j for j,(x,y) in enumerate(zip(a[stage]["planes"],b[stage]["planes"],strict=True))
                if x!=y]
        changed[stage] = dict(different_planes=len(diff),
            layers=sorted({j//6 for j in diff}),layer_zero=[R["kv"]["ROLES"][j] for j in diff if j<6])
        if mode=="fit":
            if not diff or a[stage]["sha256"]==b[stage]["sha256"]:
                holds.append("unchanged_"+stage)
            if (stage=="prefill" or same_input) and set(diff)&{0,3,4,5}:
                holds.append("layer_zero_"+stage)
    if mode=="shadow":
        try:
            R["kv"]["compare"](a,b)
        except ValueError:
            holds.append("shadow_active_drift")
    return dict(**changed,same_64_ids=row["token_ids"]==off["token_ids"],
                same_63_consumed=same_input,state_holds=holds)


def original(grade):
    """Normalize the actual tokenizer/scorer result, independently of the narrow ASCII checker."""
    scores = {target:{label:cell[key] for label,cell in grade["slots"].items()}
              for target,key in (("fields","official"),("raw","raw_slot"),("anywhere","anywhere"))}
    return dict(**scores,exact=grade["exact"],correct_stopped=grade["exact"] and grade["stop"] in STOPS,
                correct_positions=grade["correct_positions"],stop_id=grade["stop"],
                visible_ids=grade["visible_ids"],format=grade["format_ok"])


def normalize(job,binary,row,proc,state,answer,operand_result):
    """Called only after source, receipt, control, KV, safety and process checks.

    Zero out-of-scope writes and untouched same-input code/value paths are
    source invariants backed by the immutable-input guards and layer-zero check.
    They are not whole-model per-element measurements.
    """
    s = row["active_kv"]
    return dict(index=job["index"],name=job["name"],mode=job["mode"],binary=binary,
        token_ids=row["token_ids"],prompt_sha256=s["prompt_sha256"],checkpoint_sha256=s["checkpoint"],
        route={k:row[k] for k in C["ROUTE"]},metadata=C["F"]["META"],assisted=False,supplied_history=False,
        controls_verified=True,original_scorer_replayed=True,original_audit=original(answer),
        prompt_planes=len(s["prefill"]["planes"]),final_planes=len(s["final"]["planes"]),
        active_bytes=state["active_bytes"],prefill_bytes=s["prefill"]["active_bytes"],
        prefill_sha256=state["prefill_sha256"],final_sha256=state["final_sha256"],
        prefill_order=state["order"],affine_probe_passed=operand_result["verified_synthetic_operands"],
        prefill_layer_writes=sum(row["fit_probe"]["steps"]),verified_feedback_ids=state["final_rows"]-N,
        changed_codes_same_input=0,changed_v_same_input=0,changed_out_of_scope=0,guard_violations=0,
        examined_groups=sum(state["outcomes"]),changed_groups=state["selected"],
        prefill_changed_operand_samples=state["changed_history"],decode_changed_operand_samples=state["changed_decode"],
        power=proc["power"],swapouts=proc["swapouts"],foreign_markers=[],failures=[],
        unconfirmed_misses=proc["missed_polls"]-proc["possible_exit_polls"],samples=proc["samples"],
        max_gap_ns=proc["max_gap_ns"],sampled_peak=proc["sampled_peak_bytes"],mlx_peak=state["mlx_peak_bytes"],
        footprint_peak=row["phys_footprint_peak_bytes"],resident=row["resident_bytes"],
        ttft_s=row["ttft_s"],first_text_s=row["first_text_s"],elapsed_s=proc["elapsed_s"],
        decode_tps=row["decode_tps"],forced_completion_s=state["last_callback_ns"]/1e9)


NEGATIVES = {"lost field":"lost_field","not exactly eight with the original stop":"incomplete_answer",
             "retention":"sentinel_changed","wrong first repair":"wrong_first_repair",
             "non-numeric answer needs original scorer":"non_numeric",
             "unobserved visible vocabulary":"non_numeric_or_empty"}


def quality(name,grade,anchor,ids):
    answer,prior = original(grade),anchor["grade"]
    delta = {}
    for metric in ("fields","raw","anywhere"):
        before = {k for k,v in prior[metric].items() if v}
        after = {k for k,v in answer[metric].items() if v}
        delta[metric] = dict(gained=sorted(after-before),lost=sorted(before-after))
    cut = {"sham":42,"original":48}.get(name,56)
    return dict(changes=delta,strict_gain=answer["correct_stopped"] and not prior["correct_stopped"],
                strict_loss=prior["correct_stopped"] and not answer["correct_stopped"],
                required_prefix=cut,prefix_preserved=ids[:cut]==anchor["ids"][:cut],
                original_stop=prior["stop_id"],observed_stop=answer["stop_id"])

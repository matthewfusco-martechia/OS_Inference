"""Dictionary-only contrasts. Reuse the exact archived grader and active-KV verifier."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "7141a34260fbcb2db0bb17f4943adca47d33282f56f0acc720c1324e6a60950c"
PIN = "d304b7ebb443cc41198d1790ecd000aab96e77204116612e03ab910a5e9e20da"
EVIDENCE = "8599ba8dfb580d931c1ffc7242cc494e5748f61cb0d137a0b5a20977c5b0b07b"
SIDES = ("key","value")
source = HERE.parent/"ProjectLayerHistory/study.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=BASE:
    raise ValueError("layer study changed")
H = runpy.run_path(str(source))
R,O,N,D,read,parse,check,encode,digest,bind = (H[k] for k in
    ("R","O","N","D","read","parse","check","encode","digest","bind"))
same = R["same"]
JOINT_HOLDS = ["official_loss","raw_slot_loss","supplemental_retention_hold","strict_loss",
               "incomplete_or_changed_format","correct_prefix_changed"]


def parent(old,triple):
    folder,pin,evidence = triple
    check((pin,evidence)==(PIN,EVIDENCE),"wrong predecessor")
    folder = Path(folder)
    history = old.replay(folder,pin,evidence)
    plan,_,files,_,end = old.collect(folder,pin)
    check(digest(encode(files))==EVIDENCE and plan["stage"]==H["STAGE"] and
          not history["complete"] and history["pending"]==list(range(3,12)) and
          history["failures"]==[dict(index=2,name=D,mode="bf16",phase="scored",codes=JOINT_HOLDS)],
          "missing joint failure")
    controls = []
    for i,(case,mode,hits) in enumerate(zip(history["cases"],H["MODES"],(8,8,6),strict=True)):
        key = f"{i:02}.result.json"
        row = parse(read(folder/key,files[key]))
        check(case["name"]==D and case["mode"]==mode and case["correct_positions"]==hits and
              case["stop"]==151645 and case["visible_ids"]==55 and case["format_ok"] and
              case["token_ids"]==row["token_ids"] and row["text"] is row["prompt_ids"] is None,
              "predecessor outcome")
        controls.append(row)
    changed = history["cases"][2]
    check(changed["first_difference_through_stop"]==0 and
          changed["slots"]["Maple"]["source"]=="Elm" and
          changed["slots"]["Birch"]["source"]=="Maple" and
          changed["quality"]["changes"]["anywhere"]["lost"]==["Birch"] and
          same(controls[0]["active_kv"],controls[1]["active_kv"]),"wrong joint substitution")
    return dict(rows=controls,end=end,binary=plan["registered_cli"]["k32"])


def marker(m,name,mode):
    check(name==D and mode in (*SIDES,"reference","rounded"),"unregistered request")
    if mode not in SIDES:
        return R["marker"](m,D,mode)
    seam,visits = m["seam"],m["visits"]
    a,p = m["active_after_prepare"],m["mlx_peak_bytes"]
    check(type(a) is int and type(p) is int and 0<a<=p<=48<<30,"MLX high water")
    check(same(m,dict(schema=1,mode=mode,prompt_sha256=R["PROMPTS"][D],visits=visits,seam=seam,
                      layer_appends=640,largest_query=2044,max_source_bytes=R["LAYER"],
                      active_after_prepare=a,mlx_peak_bytes=p)) and
          type(visits) is list and len(visits)==585 and type(seam) is dict and set(seam)==R["SEAM"],
          "layer geometry")
    check(all(map(R["stamp"],seam.values())) and len(set(seam.values()))==6,"layer witness hashes")
    for role in ("k","v"):
        chosen = ("raw_" if mode[0]==role else "rounded_")+role
        check(seam["selected_"+role]==seam[chosen] and seam["raw_"+role]!=seam["rounded_"+role],
              "selected operand")
    for visit,(layer,start) in zip(visits,R["BOUNDARIES"],strict=True):
        check(type(visit) is list and len(visit)==4 and all(type(x) is int for x in visit) and
              visit[:2]==[layer,start] and 0<visit[2+SIDES.index(mode)]<=start*1024 and
              visit[3-SIDES.index(mode)]==0,"read count")
    return dict(ledger=R["budget"]("bf16"),mlx_peak_bytes=p,active_after_prepare=a,layer_appends=640,
                historical_attention_calls=len(visits),historical_words_per_operand=R["WORDS"],
                changed_key_words=sum(x[2] for x in visits),changed_value_words=sum(x[3] for x in visits),
                witness_sha256=digest(encode(m)))


verify = bind(R["verify"],marker=marker,SCHEDULE=[(D,x) for x in SIDES])


def control_holds(row,prior):
    failures = []
    if row["token_ids"]!=prior["token_ids"]:
        failures.append("anchor_drift")
    if not same(row["active_kv"],prior["active_kv"]):
        failures.append("prior_active_drift")
    if not same(row["layer_history"]["seam"],prior["layer_history"]["seam"]):
        failures.append("prior_seam_drift")
    return failures


def seam_ok(rounded,row,joint,side):
    # Only layer zero has the same upstream inputs throughout. All later
    # layer projections can respond to the changed hidden activations.
    i = 2+SIDES.index(side)
    changed = row["layer_history"]["visits"]
    both = joint["layer_history"]["visits"]
    return (R["seam_match"](rounded,row) and R["seam_match"](rounded,joint)
            and all(changed[j][i]==both[j][i] for j in range(15)))


def contrast(ids,joint,answer,quality):
    """Classify a *validated* changed-operand result only, including the entire first code."""
    first = lambda seq: next((i for i,(x,y) in enumerate(zip(ids,seq,strict=True)) if x!=y),None)
    prior = R["anchor"](D)
    diff,vs_joint = first(prior),first(joint)
    same_first = (ids[:6]==joint[:6] and ids[6] in (220,151643,151645))
    if not quality["quality_holds"]:
        check(answer["exact"] and answer["stop"]==151645 and (diff is None or diff>55),
              "invalid retention")
        status = "exact_retention"
    else:
        status = "same_first_substitution" if same_first else "different_regression"
    return dict(status=status,first_difference_from_control=diff,first_difference_from_joint=vs_joint,
                same_joint_first_id=ids[0]==joint[0],same_joint_first_code=same_first,
                same_joint_through_stop=ids[:56]==joint[:56],same_joint_64=ids==joint,
                control_prefix_through_stop=ids[:56]==prior[:56],
                changed_slots=quality["changes"],stop_index=answer["visible_ids"] if answer["stop"] else None,
                stop_id=answer["stop"],correct_positions=answer["correct_positions"],exact=answer["exact"])


def paired(key,value):
    """Join two independently replayed reports. Never count two launches as two questions."""
    reports = dict(key=key,value=value)
    for side,doc in reports.items():
        check(doc["side"]==side and doc["parent_pin"]==PIN and doc["parent_evidence"]==EVIDENCE and
              doc["plan_sha256"]==doc["pair_pins"][side] and
              doc["pair_pins"]==key["pair_pins"] and set(doc["pair_pins"])==set(SIDES) and
              len(set(doc["pair_pins"].values()))==2,"unpaired studies")
    valid = all(x["decision"]["status"] in
                ("exact_retention","same_first_substitution","different_regression")
                for x in reports.values())
    return dict(one_question=True,joint_failure_retained=True,paired_observations=valid,
                both_retained=all(x["complete"] for x in reports.values()) if valid else None,
                decisions={k:x["decision"] for k,x in reports.items()},
                release_qualified=False,eligible_for_unseen=False,timing_eligible=False)

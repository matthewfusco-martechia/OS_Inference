"""Public controls and the current-row-only stop discriminator, without a tokenizer."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
DIGITS = "e5ccc4a34e29e14e9b2c886583d925c62a100cad56030979362bc0f6d923bb89"
path = HERE.parent/"ProjectDigitChoice/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=DIGITS:
    raise ValueError("changed parent")
S = runpy.run_path(str(path))
D,C,R,V,O,g,N,P,bind,read,digest,encode,parse,check = (S[k] for k in
    ("D","C","R","V","O","g","N","PROMPT","bind","read","digest","encode","parse","check"))
F,kv,same,stamp = D["F"],D["KV"],D["SAME"],R["stamp"]
MODES = ("off","shadow","bf16")
POSITION = N+47
BYTES = 4259840
EXPECTED = [220 if t==" " else int(t)+15 for t in " ".join(D["GOLD"].values())]


def historical(bank):
    """K32 alone has earlier active proofs. Full BF16 is a separate ID comparison."""
    q = F["ROOT"]/"project-cycle2/evidence/choice-01"
    ix = F["read"](q/"index.json",D["INDEX_PINS"]["choice-01"])
    anchor = bank["anchors"]["k32"]
    prior = F["read"](q/"data/03.result.json",ix["files"]["03.result.json"])
    check(R["validate"](prior,"original","on")["anchor_match"] and prior["token_ids"]==anchor,
          "different K32 anchor")
    kv["compare"](prior["active_kv"],bank["earlier"])
    witness = prior["choice"]["records"][1]
    decision = R["decision"](witness,anchor,48,EXPECTED)
    check(decision["prefix"]=="correct" and decision["stop_here"] and
          decision["space_minus_best_stop"]["raw"]==-3.375,"K32 stop control")
    plan,report,get = F["package"](F["ROOT"],"precision")
    F["expect"](report,registration=bank["old"]["precision_plan"])
    F["expect"](plan,checkpoint=bank["old"]["checkpoint"],inputs=bank["old"]["inputs"],
                forced_predictions=64,length=N)
    F["expect"](plan["jobs"][2],bits=16,index=2,prompt_file_sha256=P,name="archive_logbook")
    row = get("02.result.json")
    F["expect"](row,kv_bits=16,kv_allocated_bytes=33792*163840,engine="oscilla-cpp-metal",
                prefill="mlx",prefill_step=2048,reused_tokens=0)
    ids = row["token_ids"]
    F["expect"](report["pairs"][1],name="archive_logbook")
    F["expect"](report["pairs"][1]["cache16"],predictions_sha256=O["stamp"](ids),exact=True,
                fields=dict.fromkeys(D["GOLD"],True),correct_positions=8,visible_ids=55,reached_limit=False)
    check(O["lib"]["valid_ids"](ids,64) and ids[:56]==EXPECTED+[151645] and
          anchor[:48]==ids[:48] and anchor[48]==151645,"separate full-BF16 control")
    return dict(record=witness,decision=decision,full=ids,precision_evidence=report["evidence_sha256"])


def prefix(planes):
    # Same domain as ActiveKV.snapshot, one additional length after command drain.
    check(type(planes) is list and len(planes)==len(set(planes))==240 and all(map(stamp,planes)),
          "packed prefix planes")
    header = f'oscilla-kv-v1|{kv["CHECKPOINT"]}|{P}|32704|32751|40|8|4|32|64\n'
    result = digest((header+"root\n"+"\n".join(planes)+"\n").encode())
    return dict(active_tokens=POSITION,active_bytes=48640*POSITION,planes=planes,sha256=result)


def integer(x,lo,hi):
    return type(x) is int and lo<=x<=hi


def receipt(v,mode):
    check(mode in MODES,"mode")
    F["expect"](v,**D["route"]("k32"),native_active_rows=N+63)
    if v["prompt_ids"] is not None:
        V["authorize"]("original",V["compact"](v["prompt_ids"]))
    ids = v["token_ids"]
    check(O["lib"]["valid_ids"](ids,64),"64 IDs")
    stop = next((i for i,t in enumerate(ids) if t in R["STOPS"]),None)
    clocks = R["H"]["callbacks"](v,stop)
    active = v["active_kv"]
    state = kv["verify"](active,"k32",P,N)
    proof = v["choice"]
    record, = proof["records"]
    peak,x = proof["mlx_prefill_peak_bytes"],proof["current"]
    check(integer(peak,1,48<<30) and same(proof,dict(schema=2,mode=mode,prompt_sha256=P,
          bytes=BYTES,mlx_prefill_peak_bytes=peak,records=[record],current=x)),"marker")
    R["ranks"](record,ids,48)
    # Validate the receipt even after an early stop, never interpret such a margin.
    d = R["decision"](record,ids,48,EXPECTED)
    b,layers = x["blocks"],x["layers"]
    pre = prefix(x["prefix"]["planes"])
    check(type(b) is int and b in (64,128,256) and type(layers) is list and len(layers)==40 and
          same(x,dict(mode=mode,selector=MODES.index(mode),position=POSITION,blocks=b,
               consumed=ids[47],prefix=pre,layers=layers,checked_slots=0 if mode=="off" else 1600*b,
               observed_shadow=0 if mode=="off" else 81920,observed_bf16=81920 if mode=="bf16" else 0,
               shadow_diffs=0)),"current source proof")
    check(all(set(pre["planes"]).isdisjoint(active[k]["planes"]) for k in ("prefill","final")),
          "incorrect snapshot domain")
    digests = set()
    for layer in layers:
        diff,slots,words = layer["distinct"],layer["changed_slots"],layer["changed_words"]
        keys = {"packed","live","query","attention"}
        check(set(layer)==keys|{"distinct","changed_slots","changed_words"} and
              type(diff) is list and len(diff)==2 and all(integer(v,0,1024) for v in diff) and
              integer(slots,0,40 if mode=="bf16" else 0) and integer(words,slots,130*slots) and
              (slots==0 or sum(diff)>0),"layer extent")
        for k in keys:
            h = layer[k]
            check(stamp(h) and h not in digests,"layer witness")
            digests.add(h)
    counts = [sum(layer["distinct"][i] for layer in layers) for i in (0,1)]
    return dict(**state,**clocks,stop_index=stop,prior_rows=POSITION,prior_sha256=pre["sha256"],
                blocks=b,checked_slots=x["checked_slots"],changed_slots=sum(y["changed_slots"] for y in layers),
                distinct_live_from_affine=counts,changed_reads=counts if mode=="bf16" else [0,0],
                scratch_bytes=BYTES,mlx_prefill_peak_bytes=peak,decision=d)


def controls(old,v,mode,prior,off=None):
    """Never use a cross-profile state as an anchor."""
    ids,live,proof = v["token_ids"],v["active_kv"],v["choice"]
    reasons = []
    if mode!="bf16":
        if not same(ids,old["anchors"]["k32"]): reasons.append("archived_ids")
        if not same(live,old["earlier"]): reasons.append("archived_k32_state")
        if not same(proof["records"],[prior["record"]]): reasons.append("archived_logits")
    if mode=="off":
        return reasons,None
    ctr = off["choice"]["current"]
    x = proof["current"]
    if ids[:48]!=off["token_ids"][:48]: reasons.append("earlier_id_change")
    if not same(live["prefill"],off["active_kv"]["prefill"]): reasons.append("prefill")
    if x["blocks"]!=ctr["blocks"] or not same(x["prefix"],ctr["prefix"]): reasons.append("earlier_rows")
    a,b = ctr["layers"],x["layers"]
    first = next((i for i in range(40) if a[i]["attention"]!=b[i]["attention"]),None)
    through = 40 if first is None else first+1
    if any(a[i][k]!=b[i][k] for i in range(through) for k in ("packed","query","live","distinct")):
        reasons.append("changed_input_before_effect")
    if mode=="shadow" and first is not None: reasons.append("shadow_output")
    if first is not None and not b[first]["changed_slots"]: reasons.append("off_column_effect")
    if mode=="bf16":
        if any(sum(r["distinct"][j] for r in b)==0 for j in (0,1)):
            reasons.append("operand_not_exercised")
        if ids[:63]!=off["token_ids"][:63] and live["final"]==off["active_kv"]["final"]:
            reasons.append("different_input_same_state")
        if first is None and (ids!=off["token_ids"] or live!=off["active_kv"] or
                              proof["records"]!=off["choice"]["records"]):
            reasons.append("effect_without_attention_change")
    return reasons,first


def outcome(control,answer,ids,state,prior,first):
    quality = C["E"]["decision"]("original",control,answer)
    holds = quality["quality_holds"]
    tie = prior["decision"]["space_minus_best_stop"]
    gap = state["decision"]["space_minus_best_stop"]
    if first is None: holds.append("unchanged_attention")
    if ids[48]!=220: holds.append("no_space")
    if (not answer["exact"] or not answer["format_ok"] or answer["visible_ids"]!=55
            or ids[:56]!=prior["full"][:56]): holds.append("not_exact_through_stop")
    return dict(quality,first_changed_attention=first,
                first_changed_id=next((j for j,t in enumerate(ids) if t!=control["token_ids"][j]),None),
                full_bf16_equal_through_stop=ids[:56]==prior["full"][:56],
                full_bf16_equal_all_ids=ids==prior["full"],space_minus_best_stop_control=tie,
                space_minus_best_stop=gap,raw_delta=gap["raw"]-tie["raw"],observed_id=ids[48],
                exact_recovery=not holds,unchanged_stop_falsifies_local_sufficiency=(
                    first is not None and ids[48]==control["token_ids"][48]))

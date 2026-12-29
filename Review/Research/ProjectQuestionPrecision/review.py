"""Offline checks of the final MLX prompt query. Never score or condition on its outputs here."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
EARLY = "1ae9f0a08a71be519c65f7768809cddf32977f5f605a349b9c64fa35efe116d0"
old = HERE.parent/"ProjectEarlyRetrieval/review.py"
if old.resolve() != old or sha256(old.read_bytes()).hexdigest() != EARLY:
    raise ValueError("changed order anchors")
V = runpy.run_path(str(old))
require, compact, digest, kv = (V[k] for k in ("require","compact","digest","kv"))
N, MODES, PROMPTS = V["N"], V["MODES"], V["PROMPTS"]
check_eq = kv["same"]
CARRY = 40*2*8*63*128*2
PLANE = 8*2043*128*2
EXTRAS = {"native_active_rows","active_kv","question_precision"}


def verify(row, case, mode):
    require(case in PROMPTS and mode in MODES, "unregistered question")
    prompt = PROMPTS[case]
    require(check_eq({k:row[k] for k in V["ROUTE"]},V["ROUTE"]) and
            check_eq(row["native_active_rows"],N+63), "route drift")
    if row.get("prompt_ids") is not None:
        V["authorize"](case,compact(row["prompt_ids"]))
    active = kv["verify"](row["active_kv"],"k32",prompt,N)
    m = row["question_precision"]
    prefix = kv["mark"]("k32",prompt,N-1,N-1,m["prefix"]["planes"])
    require(all(set(prefix["planes"]).isdisjoint(row["active_kv"][k]["planes"])
                for k in ("prefill","final")), "prefix copied across extents")
    peak = m["mlx_prefill_peak_bytes"]
    boundary = m["boundary_mlx_active_bytes"]
    layers = m["layers"]
    require(type(peak) is type(boundary) is int and 0<boundary<=peak<=48<<30 and
            type(layers) is list and len(layers)==40, "layer coverage")
    expected = dict(schema=1,mode=mode,prompt_sha256=prompt,chunks=V["CHUNKS"],history=[N-64,N-1],
                    query_row=N-1,prefix=prefix,owned_peak_bytes=0 if mode=="reference" else CARRY,
                    owned_at_decode_bytes=0,boundary_mlx_active_bytes=boundary,mlx_prefill_peak_bytes=peak,layers=layers)
    require(check_eq(m,expected), "carry layout")
    for i,x in enumerate(layers):
        require(set(x)=={"layer","query","current","packed","captured","selected","output"}
                and check_eq(x["layer"],i), "layer order")
        for key in ("current","packed","captured","selected"):
            pair = x[key]
            count = 0 if key=="captured" and mode=="reference" else 2
            require(type(pair) is list and len(pair)==count and all(map(kv["stamp"],pair)) and
                    len(set(pair))==count, "incomplete K/V receipt")
        require(kv["stamp"](x["query"]) and kv["stamp"](x["output"]) and
                set(x["captured"]).isdisjoint(x["packed"]) and
                x["selected"]==x["captured" if mode=="bf16" else "packed"], "wrong attention operands")
    for field in ("query","output","packed","current","selected"):
        require(len({compact(x[field]) for x in layers})==40,"repeated layer")
    ids = row["token_ids"]
    require(type(ids) is list and len(ids)==64 and all(type(t) is int and 0<=t<151936 for t in ids),
            "forced stream")
    stop = next((i for i,t in enumerate(ids) if t in (151643,151645)),None)
    return dict(case=case,mode=mode,prompt_sha256=prompt,prefix_sha256=prefix["sha256"],
                predictions_sha256=digest(compact(ids)),anchor_match=ids==V["anchors"](case),
                stop_index=stop,stop_id=None if stop is None else ids[stop],
                owned_peak_bytes=expected["owned_peak_bytes"],boundary_mlx_active_bytes=boundary,
                mlx_prefill_peak_bytes=peak,**active)


def diff(a,b):
    return [i for i,(left,right) in enumerate(zip(a,b,strict=True)) if left!=right]


def compare(case,reference,shadow,candidate=None):
    a,b = [verify(row,case,mode) for row,mode in zip((reference,shadow),MODES[:2],strict=True)]
    require(a["anchor_match"] and b["anchor_match"],"changed control IDs")
    kv["compare"](reference["active_kv"],shadow["active_kv"])
    ref,sh = (x["question_precision"] for x in (reference,shadow))
    require(ref["prefix"]==sh["prefix"] and
            ref["layers"]==[dict(x,captured=[]) for x in sh["layers"]],"shadow drift")
    out = dict(case=case,controls_match=True,candidate_checked=False,reference_prefill=a["prefill_sha256"],
               reference_final=a["final_sha256"],prefix_sha256=a["prefix_sha256"])
    if candidate is None:
        return out
    c = verify(candidate,case,"bf16")
    fit = candidate["question_precision"]
    require(fit["prefix"]==ref["prefix"],"earlier prompt cache changed")
    changed = []
    for i,(x,y) in enumerate(zip(sh["layers"],fit["layers"],strict=True)):
        require(x["captured"]==y["captured"] and x["packed"]==y["packed"],"carry source changed")
        if not changed:
            require(x["query"]==y["query"] and x["current"]==y["current"],"unexplained input drift")
        if x["output"]!=y["output"]:
            changed.append(i)
    pre,final = [diff(reference["active_kv"][key]["planes"],candidate["active_kv"][key]["planes"])
                 for key in ("prefill","final")]
    first = changed[0] if changed else None
    # Layer L's KV is projected before singleton attention L. Its first
    # possible changed prompt KV is in L+1, never in the earlier 32,703 rows.
    require(all(i//6>(first if changed else 39) for i in pre),"premature plane drift")
    old,new = reference["token_ids"],candidate["token_ids"]
    ids = diff(old,new)
    require(changed or (not ids and not final),"output changed without attention effect")
    require(pre or old[0]!=new[0] or (not ids and not final),"changed deterministic decode")
    if old[:-1]==new[:-1]:
        require(all(i>=6 for i in final),"layer zero final drift")
    else:
        require(final,"different consumed IDs with identical KV")
    require(set(pre).issubset(final),"prefill drift disappeared")
    return dict(out,candidate_checked=True,candidate_prefill=c["prefill_sha256"],candidate_final=c["final_sha256"],
                first_attention_difference=first,changed_attention_layers=changed,
                changed_prefill_planes=pre,changed_final_planes=final,differing_indices=ids,
                first_difference=ids[0] if ids else None,same_prefix_to_42=old[:42]==new[:42],
                same_prefix_to_48=old[:48]==new[:48],proposal_42=new[42],proposal_48=new[48],
                candidate_stop_index=c["stop_index"])

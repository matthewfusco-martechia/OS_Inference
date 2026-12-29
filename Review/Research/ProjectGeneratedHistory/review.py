"""Independent decoder receipt, position, callback and state checks. No score or model."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
OLD = "1ae9f0a08a71be519c65f7768809cddf32977f5f605a349b9c64fa35efe116d0"
source = HERE.parent/"ProjectEarlyRetrieval/review.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=OLD:
    raise ValueError("order anchors changed")
V = runpy.run_path(str(source))
require,compact,digest,kv,N,MODES,PROMPTS = (V[k] for k in ("require","compact","digest","kv","N","MODES","PROMPTS"))
same,stamp = kv["same"],kv["stamp"]
EXTRAS = {"native_active_rows","active_kv","generated_history","callback_ns"}
PAYLOAD,WITNESS = 40*63*4096,40*64*512*8
PAIRS,BOUNDARY = 40*8*sum(range(63)),40*8*2*63
STOPS = (151643,151645)


def callbacks(row,stop):
    ticks = row["callback_ns"]
    require(type(ticks) is list and len(ticks)==64 and all(type(t) is int and 0<t<=360*10**9 for t in ticks)
            and all(b>a for a,b in zip(ticks,ticks[1:])),"callback order")
    first,rate,visible = (row[k] for k in ("ttft_s","decode_tps","first_text_s"))
    require(all(type(x) in (int,float) and 0<x<1e9 for x in (first,rate)) and
            abs(ticks[0]-first*1e9)<1 and abs(ticks[-1]-(first+63/rate)*1e9)<2,"callback origin")
    require(visible is None or (type(visible) in (int,float) and first<=visible<=ticks[-1]/1e9+.5),
            "visibility clock")
    if 15<=row["token_ids"][0]<=24:
        require(visible is not None and visible<=ticks[1]/1e9,"first digit visibility")
    return dict(first_callback_ns=ticks[0],last_callback_ns=ticks[-1],
                stop_callback_ns=ticks[stop] if stop is not None else None)


def verify(row,case,mode):
    require(case in PROMPTS and mode in MODES,"unknown case")
    prompt = PROMPTS[case]
    require(same({k:row[k] for k in V["ROUTE"]},V["ROUTE"]) and
            same(row["native_active_rows"],N+63),"route drift")
    if row.get("prompt_ids") is not None:
        V["authorize"](case,compact(row["prompt_ids"]))
    active = kv["verify"](row["active_kv"],"k32",prompt,N)
    ids = row["token_ids"]
    require(type(ids) is list and len(ids)==64 and all(type(t) is int and 0<=t<151936 for t in ids),
            "forced predictions")
    stop = next((i for i,t in enumerate(ids) if t in STOPS),None)
    times = callbacks(row,stop)
    m = row["generated_history"]
    enabled = mode!="reference"
    peak = m["mlx_prefill_peak_bytes"]
    require(type(peak) is int and 0<peak<=48<<30 and stamp(m["first_packed"]),"first native row")
    expected = dict(schema=1,mode=mode,prompt_sha256=prompt,first_decode=N,last_decode=N+62,
                    sidecar_bytes=PAYLOAD if enabled else 0,witness_bytes=WITNESS if enabled else 0,
                    first_packed=m["first_packed"],mlx_prefill_peak_bytes=peak)
    counts = {}
    if enabled:
        fields = ("first_generated","first_boundary","capture","witness")
        hashes = [m[f] for f in fields]
        layer = m["layer_zero"]
        require(type(layer) is list and len(layer)==63 and all(map(stamp,hashes+layer)) and
                len(set(hashes+layer+[m["first_packed"]]))==68,"witness digest")
        expected.update({f:m[f] for f in fields},layer_zero=layer,prior_pairs=PAIRS,boundary_pairs=BOUNDARY,
                        consumed=digest(compact(ids[:63])))
        for plane in ("changed_k","changed_v"):
            changes = m[plane]
            require(type(changes) is list and len(changes)==63 and
                    all(type(x) is int and 0<=x<=40*8*i for i,x in enumerate(changes)) and
                    (mode=="bf16" or sum(changes)==0),"sample count")
            expected[plane] = changes
            counts[plane] = sum(changes)
    require(same(m,expected),"history layout or consumed IDs")
    return dict(case=case,mode=mode,prompt_sha256=prompt,predictions_sha256=digest(compact(ids)),
                anchor_match=ids==V["anchors"](case),stop_index=stop,
                stop_id=None if stop is None else ids[stop],first_packed=m["first_packed"],
                mlx_prefill_peak_bytes=peak,sidecar_bytes=m["sidecar_bytes"],witness_bytes=m["witness_bytes"],
                **counts,**times,**active)


def compare(case,reference,shadow,candidate=None):
    a,b = [verify(r,case,mode) for r,mode in zip((reference,shadow),MODES[:2],strict=True)]
    require(a["anchor_match"] and b["anchor_match"],"control IDs")
    kv["compare"](reference["active_kv"],shadow["active_kv"])
    require(a["first_packed"]==b["first_packed"],"control first native row")
    out = dict(controls_match=True,candidate_checked=False,prefill_sha256=a["prefill_sha256"],
               reference_final_sha256=a["final_sha256"],reference_stop_index=a["stop_index"])
    if candidate is None:
        return out
    c = verify(candidate,case,"bf16")
    orig,alt = reference["active_kv"],candidate["active_kv"]
    require(same(orig["prefill"],alt["prefill"]),"changed prompt")
    old,new = reference["token_ids"],candidate["token_ids"]
    require(old[:2]==new[:2],"change before eligible read")
    s,x = (r["generated_history"] for r in (shadow,candidate))
    require(all(s[key]==x[key] for key in ("first_boundary","first_generated","first_packed")),
            "first row or boundary changed")
    require(s["witness"]!=x["witness"],"repeated shadow witness")
    diff = [i for i in range(64) if old[i]!=new[i]]
    planes = [i for i in range(240) if orig["final"]["planes"][i]!=alt["final"]["planes"][i]]
    # The layer-0 row at a position comes only from that token and that position.
    require(all((old[i]==new[i])==(s["layer_zero"][i]==x["layer_zero"][i]) for i in range(63)),
            "layer zero input drift")
    if old[:-1]==new[:-1]:
        require(all(i>=6 for i in planes),"layer zero state drift")
    else:
        require(planes and min(planes)<6 and s["capture"]!=x["capture"],"unchanged state after changed inputs")
    before = min(a["stop_index"],c["stop_index"] if c["stop_index"] is not None else 63,
                 diff[0] if diff else 63)
    # Proposal j consumes token j-1. Evidence after the first mismatch or first
    # stop cannot account for it. A positive count is a witness, not a cause.
    seen = {key:sum(x[key][:before]) for key in ("changed_k","changed_v")}
    require(all(seen.values()),"no pre-decision operand contrast")
    return dict(out,candidate_checked=True,candidate_final_sha256=c["final_sha256"],
                changed_final_planes=planes,differing_indices=diff,first_difference=diff[0] if diff else None,
                prior_pairs=PAIRS,boundary_pairs=BOUNDARY,through_prediction=before,changed_samples=seen,
                same_prefix_to_42=old[:42]==new[:42],same_prefix_to_48=old[:48]==new[:48],
                proposal_42=new[42],proposal_48=new[48],candidate_stop_index=c["stop_index"])

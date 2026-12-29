"""Offline evidence and operand checks. Never supplies IDs to generation."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "7141a34260fbcb2db0bb17f4943adca47d33282f56f0acc720c1324e6a60950c"
path = HERE.parent/"ProjectLayerHistory/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=BASE:
    raise ValueError("unrecognized K32 helpers")
L = runpy.run_path(str(path))
E,O,V,N,R,read,parse,encode,digest,check = (L[k] for k in
    ("E","O","V","N","R","read","parse","encode","digest","check"))
kv,same,stamp = (R[k] for k in ("kv","same","stamp"))
PROMPT = V["PROMPTS"]["sham"]
SCHEDULE = E["SCHEDULE"][:3]
CHOICE = "d6eeb95f8ec23882cb9644e435bee8bcc05e802b78a4a162b0ddd4a97a0f4a94"
KEY_PINS = ("06a809da452779c3ffbb7f5fadbcc38b0ac86d25580d8f93f5b2c50b28690855",
            "8d4d6c654c708949282d1c01d75f866c804abeb15457ef2d8a85f0a5c0f07fca")
LAYERS = [3,10,16,23,30,36]
ROWS = 32640
PER_LAYER = 63*8*128
VISITS = len(LAYERS)*PER_LAYER
CUT = N+42
LIMIT = 12<<30
EXTRAS = {"active_kv","native_active_rows","older_keys","callback_ns"}


def anchors():
    """Join only the two published same-input sham requests to order-01."""
    root = V["ARCHIVE"].parent/"choice-01"
    idx = parse(read(root/"index.json",CHOICE))
    meta,files = idx["study"],idx["files"]
    check(meta["kind"]=="choice-margin" and meta["stopped"] is False and
          files["plan.json"]==meta["pin"] and digest(encode(files))==meta["evidence"],"choice index")
    report = parse(read(root/"verified.json",idx["report_sha256"]))
    check(report["complete"] and not report["failures"] and report["plan_sha256"]==meta["pin"] and
          report["evidence_sha256"]==meta["evidence"],"choice replay")
    def item(name):
        return parse(read(root/"data"/name,files[name]))
    plan = item("plan.json")
    ids = V["anchors"]("sham")
    controls = []
    for i,mode in enumerate(("off","on")):
        job,row,resp = plan["jobs"][i],report["cases"][i],item(f"{i:02}.result.json")
        check(job["prompt_file_sha256"]==PROMPT and job["anchor_sha256"]==O["stamp"](ids) and
              (job["index"],job["name"],job["group"],job["mode"])==(i,"sham","k32",mode) and
              resp["token_ids"]==row["token_ids"]==ids and row["mode"]==mode and
              (row["correct_positions"],row["visible_ids"],row["stop"],row["exact"])==(6,48,151645,False),
              "choice controls")
        kv["verify"](resp["active_kv"],"k32",PROMPT,N)
        controls.append(resp["active_kv"])
    check(same(*controls),"choice state")
    return ids,controls[0]


def budget(mode):
    check(mode in E["MODES"],"mode")
    b = R["budget"]("reference")
    enabled = int(mode!="reference")
    extra = dict(sidecar_bytes=enabled*len(LAYERS)*8*ROWS*256,witness_bytes=enabled*VISITS*16,
                 transient_allowance=enabled*2*(4<<20),allocator_allowance=64<<20)
    check(all(v%16384==0 for v in (*extra.values(),*b.values())),"page alignment")
    del b["logical_history_bytes"]
    b["required_bytes"] += sum(extra.values())
    check(b["required_bytes"]<=b["cap_bytes"],"KV capacity")
    return dict(b,**extra)


def cut_mark(planes):
    check(type(planes) is list and len(planes)==240 and all(map(stamp,planes)) and len(set(planes))==240,
          "cut planes")
    header = f"oscilla-kv-v1|{kv['CHECKPOINT']}|{PROMPT}|{N}|{CUT}|40|8|4|32|64\n"
    return dict(active_tokens=CUT,active_bytes=CUT*48640,planes=planes,
                sha256=digest((header+"root\n"+"\n".join(planes)+"\n").encode()))


def marker(m,mode):
    b = budget(mode)
    enabled = mode!="reference"
    h = {k:m[k] for k in ("sidecar_sha256","samples_sha256","inputs_sha256")}
    changes,peak,active = m["differences"],m["mlx_peak_bytes"],m["ready_active_bytes"]
    check(type(peak) is int and type(active) is int and 0<active<=peak<=48<<30,"MLX high water")
    check(type(changes) is list and len(changes)==6*enabled and
          all(type(layer) is list and len(layer)==63 and
              all(type(x) is int and 0<x<=1024 for x in layer) for layer in changes),"sampled operand differences")
    check((enabled and all(map(stamp,h.values())) and len(set(h.values()))==3)
          or (not enabled and all(x is None for x in h.values())),"witness hashes")
    cut = cut_mark(m["cut"]["planes"])
    expected = dict(schema=1,mode=mode,prompt_sha256=PROMPT,cut=cut,chunks=V["CHUNKS"],
                    layers=LAYERS,copies=96*enabled,mapping_bytes=b["sidecar_bytes"]+b["witness_bytes"],sidecar_bytes=b["sidecar_bytes"],witness_bytes=b["witness_bytes"],
                    **h,differences=changes,changed=sum(map(sum,changes)) if mode=="bf16" else 0,visits=VISITS*enabled,
                    first_decode=N,last_decode=N+62,ready_active_bytes=active,mlx_peak_bytes=peak)
    check(same(m,expected),"older key receipt")
    return dict(**h,cut_sha256=cut["sha256"],sampled_differences=list(map(sum,changes)),
                sampled_differences_to_predict_42=[x[41] for x in changes],
                readiness_active_bytes=active,visits=m["visits"],
                changed_samples=m["changed"],mlx_peak_bytes=peak,ledger=b)


def verify(row,mode):
    check(same({k:row[k] for k in V["ROUTE"]},V["ROUTE"]) and
          same(row["native_active_rows"],N+63),"unexpected route")
    if row.get("prompt_ids") is not None:
        V["authorize"]("sham",encode(row["prompt_ids"])[:-1])
    ids,active,m = row["token_ids"],row["active_kv"],row["older_keys"]
    check(O["lib"]["valid_ids"](ids,64),"forced length")
    stopped = next((i for i,t in enumerate(ids) if t in (151643,151645)),None)
    state = kv["verify"](active,"k32",PROMPT,N)
    receipt = marker(m,mode)
    check(set(m["cut"]["planes"]).isdisjoint(active["prefill"]["planes"]+active["final"]["planes"]),
          "cut extent")
    return dict(**state,**receipt,**R["callbacks"](row,stopped),stop_index=stopped,
                predictions_sha256=O["stamp"](ids))


def contrast(ref,shadow,row):
    """The cut re-hashes a prefix of the *final* live cache, excluding 21 later rows."""
    candidate = row["older_keys"]["mode"]=="bf16"
    a,b = ref["active_kv"],row["active_kv"]
    u,v = ref["older_keys"],row["older_keys"]
    first = next((i for i,(x,y) in enumerate(zip(ref["token_ids"],row["token_ids"],strict=True)) if x!=y),None)
    common = first is None or first>=42
    consumed = first is None or first>=63
    def changed(left,right):
        return [i for i,(x,y) in enumerate(zip(left["planes"],right["planes"],strict=True)) if x!=y]
    cut,end = changed(u["cut"],v["cut"]),changed(a["final"],b["final"])
    faults = []
    if v["ready_active_bytes"]-u["ready_active_bytes"]>budget(v["mode"])["allocator_allowance"]:
        faults.append("active_allowance_exceeded")
    if not same(a["prefill"],b["prefill"]):
        faults.append("prefill_drift")
    if not candidate:
        if cut or end or first is not None:
            faults.append("shadow_drift")
    else:
        witness = shadow["older_keys"]
        if any(v[k]!=witness[k] for k in ("sidecar_sha256","inputs_sha256","differences")) or (
                v["samples_sha256"]==witness["samples_sha256"]):
            faults.append("sample_mismatch")
        if not common:
            faults.append("changed_earlier_history")
        elif not cut or min(cut)<24:
            faults.append("missing_or_unexplained_fixed_history_effect")
        if not set(cut).issubset(end):
            faults.append("cut_disagrees_with_final_planes")
        if consumed and (not end or min(end)<24):
            faults.append("missing_or_unexplained_final_effect")
        if first!=42:
            faults.append("wrong_first_divergence")
    return dict(first_difference=first,same_first_42_ids=common,same_first_48_ids=first is None or first>=48,
                same_consumed_63=consumed,
                comparable_cut=common and "prefill_drift" not in faults,changed_cut_planes=len(cut),
                first_changed_cut_plane=cut[0] if cut else None,changed_final_planes=len(end),
                first_changed_final_plane=end[0] if end else None,state_holds=faults)

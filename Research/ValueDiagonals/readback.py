"""Validate authenticated private owner envelopes. No launch entry points."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

S = runpy.run_path(str(Path(__file__).with_name("stage.py")))
C = S["module"](S["PHASE"]+"contrast.py")
M, CKPT, PROMPT = C["M"], S["CHECKPOINT"], S["PROMPT"]
require,same,valid,stop = (M[k] for k in ("require","same","valid_digest","stop"))
ORDER = tuple(S["SCHEDULE"])
require(ORDER == C["ORDER"][:4], "diagonal schedule")
ALLOWED = (*range(15,25),220,151643,151645)


def rank_checker():
    # Use the pinned implementation with the digit-01 index binding. No launch
    # or prompt construction imports from the historical harness.
    src = S["read"](S["MARGIN"]+"review.py")
    ctx = dict(struct=struct,INDICES=(43,), VOCAB=151936,N=32704,CHOICES=ALLOWED,
               same=same,check=require,stamp=valid)
    exec(compile(src[src.index("def score("):src.index("def decision(")],
                 "frozen-ranked-alternatives","exec"),ctx)
    return ctx["ranks"],ctx["score"]


ranks, score = rank_checker()


def positive(v):
    return type(v) is int and v > 0


def exact(obj, target, message):
    require(same(obj,target),message)


def lines_hash(lines):
    return sha256("".join(v+"\n" for v in lines).encode()).hexdigest()


def root(width, rows, planes):
    require(type(planes) is list and len(planes)==240 and
            all(valid(h) for h in planes) and len(set(planes))==240,"plane inventory")
    return lines_hash([f"oscilla-kv-v1|{CKPT}|{PROMPT}|32704|{rows}|40|8|4|32|{width}",
                       "root",*planes])


def packet(data):
    """One private pipe message, after successful process exit."""
    require(type(data) is bytes and 2<len(data)<=65536 and data.endswith(b"\n")
            and data.count(b"\n")==1,"message extent")
    def unique(pairs):
        d = dict(pairs)
        require(len(d)==len(pairs),"duplicate key")
        return d
    def reject(_):
        raise ValueError("invalid JSON number")
    obj = json.loads(data.decode("utf8"),object_pairs_hook=unique,parse_constant=reject)
    require(type(obj) is dict,"message type")
    return obj


def snapshot(s, w, rows, expected):
    C["exact_keys"](s, "active_tokens active_bytes planes sha256")
    h = root(w,rows,s["planes"])
    require(h==expected,"published state drift")
    exact([s["active_tokens"],s["active_bytes"],s["sha256"]],
          [rows,M["row_bytes"](w)*rows,h],"logical state")
    return s["planes"]


def _row(x,i,anchors,previous):
    p,d,on = ORDER[i]
    a = anchors[p]
    pkt = x["packet"]
    C["exact_keys"](pkt,"ids callback_ns state counts layer")
    ids = pkt["ids"]
    exact(ids,a["token_ids"],"full greedy stream drift")
    require(stop(ids)==a["state"]["stop_index"] and stop(ids)>43,"stop drift")
    t = pkt["callback_ns"]
    require(type(t) is list and len(t)==64 and all(positive(v) for v in t)
            and all(x<y for x,y in zip(t,t[1:])),"callback sequence")
    s = pkt["state"]
    rw = M["row_bytes"](d)
    shape = M["shape"](p,d)
    fixed = dict(schema=1,profile=f"{p}-{d}",checkpoint=CKPT,pitch=33792,
                 prompt_sha256=PROMPT,predictions_sha256=M["digest_ids"](ids),
                 map_sha256=S["mapping"](d),descriptors=240,tensors=240,
                 mapped_bytes=33792*rw,callbacks=64,cursor=32767,owner_passes=2,
                 tail_heads=40*63*8,native_write_words=40*63*1024*int(on))
    C["exact_keys"](s," ".join(fixed)+" prefill prefix_after_decode final"+(" observer" if on else ""))
    exact({k:s[k] for k in fixed},fixed,"reader layout")
    pre,final = M["roots"](a)
    before = snapshot(s["prefill"],d,32704,pre)
    after = snapshot(s["final"],d,32767,final)
    require(s["prefix_after_decode"]==pre and set(before).isdisjoint(after),"prefix or suffix drift")
    expect = dict(observe=int(on),pitch=512,consumed=63,tail_bytes=512*rw,
                  tap_bytes=(1<<20)+int(on)*311296,decode_samples=40*8*(63*3-1)*int(on))
    exact(pkt["counts"],expect,"native coverage")
    l = pkt["layer"]
    fixed = dict(p=p,d=d,appends=680,first=39,earlier=585,singleton=40,
                 earlier_heads=shape["earlier_chunks"][2],singleton_heads=shape["singleton"][2],
                 samples=[585*32*int(on),40*32*int(on)],writes=40*32704*1024*int(on),
                 tape_peak=8*33792*sum(S["widths"](p)[3:]))
    C["exact_keys"](l," ".join(fixed)+" p_planes singleton_output source mlx_peak")
    exact({k:l[k] for k in fixed},fixed,"layer coverage")
    require(positive(l["mlx_peak"]) and l["mlx_peak"] < M["LIMIT"],"MLX high water")
    require(l["p_planes"]==before and valid(l["source"]) and valid(l["singleton_output"]) and
            l["source"]!=l["singleton_output"],"P/D independent tape or projection mismatch")
    state = dict(p_stream=root(p,32704,l["p_planes"]),
                 p_keys=lines_hash([h for j,h in enumerate(before) if j%6<3]),
                 singleton_output=l["singleton_output"],projection_source=l["source"],
                 d_layer0=lines_hash(before[:6]),d_prompt=pre,d_unchanged=pre,d_final=final)
    decision = proof = None
    if on:
        observer = s["observer"]
        require(type(observer) is dict and observer.get("payload_sha256")==a["decision"]["payload_sha256"],
                "published observer payload")
        observed,second = ranks(observer,ids,43)
        first,other = (observed[anchors[w]["token_ids"][43]] for w in (64,32))
        exact([first,other,second],[a["decision"]["birch"],a["decision"]["cedar"],
                                     a["decision"]["runner_up_bf16"]],"recorded rank")
        decision = dict(index=43,consumed=ids[42],emitted=ids[43],first=first["score"],
                        second=other["score"],outside=score(observer["outside_max"]))
        counts = C["counts"](p,d)
        reads = counts["read_words"]
        require(sum(reads[k] for k in ("native_prompt","native_prior","native_current"))
                ==4*pkt["counts"]["decode_samples"] and
                [reads["earlier_chunks"],reads["singleton"]]==l["samples"],"observed operands")
        exact(counts["write_words"],dict(prompt_p=l["writes"],prompt_d=l["writes"],
                                         native_d=s["native_write_words"]),"write coverage")
        proof = dict(counts=counts, unequal_first_layer_v_words=0)
    row = dict(index=i,p=p,d=d,observe=on,prompt_sha256=PROMPT,ids=ids,state=state,
               access=shape,witness=proof,decision=decision,supervised=x["supervised"],
               ledger_peak=x["ledger_peak"],process_peak=x["process_peak"],failures=x["failures"])
    C["checked_row"](row,i,anchors,previous,PROMPT)
    return row


def _audit(records,expected_pin,anchors):
    require(type(records) is list and len(records)<=len(ORDER) and valid(expected_pin),"schedule extent")
    rows,reviewed = [],[]
    failed = None
    for i,x in enumerate(records):
        C["exact_keys"](x,"index stage p d observe packet supervised process_peak ledger_peak failures")
        exact([x[k] for k in ("index","stage","p","d","observe")],[i,expected_pin,*ORDER[i]],
              "supervised schedule")
        flags = x["failures"]
        require(type(flags) is list and all(type(v) is str and
            v in ("preflight","resource","process","receipt","verification","interrupted") for v in flags)
            and len(set(flags))==len(flags),"failure inventory")
        if flags:
            require(i==len(records)-1 and x["supervised"] is False and
                    all(k is None or positive(k) for k in (x["ledger_peak"],x["process_peak"])),
                    "failure followed by work")
            failed = dict(index=i,reasons=flags)
            break
        try:
            row = _row(x,i,anchors,rows)
        except (ValueError,KeyError,TypeError,IndexError,OverflowError,AttributeError) as exc:
            raise ValueError(f"diagonal {i} invalid") from exc
        rows.append(row)
        a = anchors[row["p"]]
        # Unchanged 64-ID identity transfers the frozen first-stop score for this
        # exact question. Never rescore post-stop content or infer an order.
        reviewed.append(dict(index=i,width=row["p"],observe=row["observe"],
                             matched_ids=64,matched_planes=[240,240],stop_index=stop(row["ids"]),
                             stop_id=a["stop"],official_exact=a["exact"],format_ok=a["format_ok"],
                             official_fields=a["correct_positions"],
                             missed=[k for k,v in a["slots"].items() if not v["official"]],
                             source="digit-01",diagnostic_only=True))
    return dict(stage=expected_pin,reviewed=reviewed,failed=failed,pending=list(range(len(records),4)),
                reproduced_diagonals=len(rows)==4,device_authorized=False,cross_authorized=False,
                release_qualified=False,performance_eligible=False,official_score_override=False)


def audit(records,stage_pin):
    """The trusted owner authenticates binary, resources and envelope before this call."""
    expected = S["digest"](S["canonical"](S["manifest"]()))
    require(expected==stage_pin,"external stage mismatch")
    _,anchors = M["baseline"]()
    return _audit(records,stage_pin,anchors)

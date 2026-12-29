"""Conditional analysis of already authenticated receipts. Never grants launch authority."""
from pathlib import Path
import math
import runpy
import struct

M = runpy.run_path(str(Path(__file__).with_name("diagnostic.py")))
require, same, valid_digest, stop = (M[k] for k in ("require","same","valid_digest","stop"))
CELLS, N = M["CELLS"], M["N"]
ORDER = tuple((p,d,on) for p,d in CELLS for on in (False,True))


def exact_keys(obj, keys):
    require(type(obj) is dict and set(obj) == set(keys.split()), "record fields")


def counts(p,d):
    # Each observed attention samples four channels per KV head at the point of
    # use. Whole-state and write comparisons have separate full denominators.
    geometry = M["shape"](p,d)
    taps = {k:32*geometry[k][1] for k in ("earlier_chunks","singleton",
                                          "native_prompt","native_prior","native_current")}
    return dict(read_words=taps,write_words=dict(prompt_p=40*N*1024,prompt_d=40*N*1024,
                    native_d=40*63*1024),nonfinite=0,mismatches=0,unsafe_aliases=0,
                uncovered_descriptors=0,padding_writes=0,unverified_buffers=0)


def checked_margin(r, ids43):
    # Scores are BF16 logits reconstructed by the primary observer after checking
    # all 151,936 entries. A third winner or exact tie is kept as inconclusive.
    x = r["decision"]
    exact_keys(x,"index consumed emitted first second outside")
    ids = r["ids"]
    require(same([x["index"],x["consumed"],x["emitted"]],[43,ids[42],ids[43]]),
            "native feedback")
    scores = [x[k] for k in ("first","second","outside")]
    for v in scores:
        require(type(v) in (float,int) and math.isfinite(v) and abs(v)<3.4e38
                and v == struct.unpack(">f",struct.pack(">f",v)[:2]+bytes(2))[0],
                "non-BF16 score")
    best = max(scores)
    if ids[43] in ids43:
        require(scores[ids43.index(ids[43])] == best and
                all(v < best or key >= ids[43] for key,v in zip(ids43,scores)), "argmax")
    else:
        require(scores[2] == best, "outside winner")
    return scores[0]-scores[1], (scores.count(best)==1 and scores[2]<best)


def checked_row(r,i,anchor,prior,question):
    exact_keys(r, "index p d observe prompt_sha256 ids state access witness decision "
                  "supervised ledger_peak process_peak failures")
    p,d,on = ORDER[i]
    require(same([r["index"],r["p"],r["d"],r["observe"]],[i,p,d,on])
            and r["prompt_sha256"] == question,"schedule or prompt")
    require(r["supervised"] is True and same(r["failures"],[]) and
            type(r["process_peak"]) is int and 0<r["process_peak"]<M["LIMIT"] and
            type(r["ledger_peak"]) is int and M["budget"](d)["required"] <=
            r["ledger_peak"] <= M["CAP"],"supervision or memory")
    require(same(r["access"],M["shape"](p,d)), "wrong attention or append coverage")
    ids = r["ids"]
    require(type(ids) is list and len(ids)==64 and all(type(v) is int and 0<=v<151936 for v in ids)
            and ids[0] == anchor[p]["token_ids"][0],"prediction inventory")
    s = r["state"]
    exact_keys(s,"p_stream p_keys singleton_output projection_source d_layer0 d_prompt "
                 "d_unchanged d_final")
    require(all(valid_digest(h) for h in s.values()) and s["d_prompt"]==s["d_unchanged"]
            and s["d_final"]!=s["d_prompt"], "active state")
    ap,ad = M["roots"](anchor[p]),M["roots"](anchor[d])
    require(s["p_stream"]==ap[0], "prefill arithmetic drift")
    if p == d:
        require((s["d_prompt"],s["d_final"])==ad and ids==anchor[p]["token_ids"],
                "diagonal trajectory")
    else:
        require(len(prior)>=4,"missing diagonal")
        source = prior[0 if p==64 else 2]["state"]
        dest = prior[0 if d==64 else 2]["state"]
        require(all(s[key]==source[key] for key in ("p_keys","singleton_output","projection_source"))
                and s["d_layer0"]==dest["d_layer0"]!=source["d_layer0"],"crossed phase drift")
        if s["d_prompt"]!=ad[0]:
            require(s["d_final"]!=ad[1],"different prompt reused diagonal state")
        elif ids[0]==anchor[d]["token_ids"][0]:
            require(ids==anchor[d]["token_ids"] and s["d_final"]==ad[1],
                    "same decoder input changed trajectory")
    if not on:
        require(r["witness"] is None and r["decision"] is None,"observer not off")
        return
    off = prior[-1]
    require(off["state"]==s and off["ids"]==ids,"observer changed trajectory")
    proof = r["witness"]
    exact_keys(proof,"counts unequal_first_layer_v_words")
    changed = proof["unequal_first_layer_v_words"]
    require(same(proof["counts"],counts(p,d)) and type(changed) is int and
            0 <= changed <= N*1024 and (changed>0)==(p!=d), "unverified operand")
    alternatives = [anchor[w]["token_ids"][43] for w in (64,32)]
    gap,valid = checked_margin(r,alternatives)
    if p==d:
        old = anchor[p]["decision"]
        require(valid and gap==old["birch_minus_cedar"]["raw"] and
                r["decision"]["first"] == old["birch"]["score"] and
                r["decision"]["second"] == old["cedar"]["score"], "diagonal score drift")
    return gap,valid


def summarize(rows):
    """Validate the full factorial. A prefix cannot yield a directional conclusion."""
    bank, anchor = M["baseline"]()
    question = bank["choice-01"]["cases"][2]["state"]["prompt_sha256"]
    require(type(rows) is list and len(rows)==len(ORDER),"incomplete or extra trials")
    common = anchor[64]["token_ids"]
    margins, readouts = [], []
    for i,r in enumerate(rows):
        score = checked_row(r,i,anchor,rows[:i],question)
        if score is None:
            continue
        p,d,_ = ORDER[i]
        ids = r["ids"]
        end = stop(ids)
        eligible = end>=43 and ids[:43] == common[:43]
        gap,valid = score
        margins.append(gap if eligible and valid else None)
        common48 = end>=48 and ids[:48]==common[:48]
        readouts.append(dict(prefill=p,decoder=d,matched_prefix_43=eligible,
            matched_prefix_48=common48,
            decision_48=("ineligible" if not common48 else "stop" if end==48 else
                         "space" if ids[48]==220 else "other"),
            stop=end if end<64 else None,margin_43=gap if eligible else None,
            matches_all_ids_v64=ids==common,matches_all_ids_v32=ids==anchor[32]["token_ids"]))
    classification = "inconclusive"
    effects = None
    if None not in margins:
        a,b,c,d = margins
        classification = {(True,False):"prompt",(False,True):"decoder",
                          (True,True):"both_singles",(False,False):"requires_joint"}[c<0,d<0]
        effects = dict(prompt_delta_at_d64=c-a,decoder_delta_at_p64=d-a,
                       interaction=b-c-d+a,observed_joint_delta=b-a)
    return dict(observations=readouts,digit_pattern=classification,margin_effects=effects,
                joint_stop_effect=None,diagnostic_only=True,device_authorized=False,
                release_qualified=False,official_score_override=False)

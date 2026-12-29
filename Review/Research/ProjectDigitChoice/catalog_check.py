"""Reader-facing validation for both complete and terminal digit observations."""
from pathlib import Path
import re
import runpy

D = runpy.run_path(str(Path(__file__).resolve().parent/"review.py"))
check,same = D["check"],D["SAME"]
digest = re.compile("[a-f0-9]{64}").fullmatch


def margin(a,b):
    steps = D["ORD"](a)-D["ORD"](b)
    shape = "tie" if steps==0 else "adjacent" if abs(steps)==1 else "multiple"
    return dict(raw=D["SCORE"](a)-D["SCORE"](b),steps=steps,magnitude=shape)


def decision(d,token):
    check(d["index"]==43 and d["emitted"]==token and digest(d["payload_sha256"]) and
          d["payload_sha256"]!="0"*64,"observed decision")
    scores = {}
    for key,t in (("birch",23),("cedar",19)):
        v = d[key]
        check(v["id"]==t and v["score"]==D["SCORE"](v["bf16"]) and
              type(v["rank"]) is type(v["tied"]) is int and
              min(v["rank"],v["tied"])>=1 and v["rank"]+v["tied"]<=151937,
              "selected score")
        scores[t]=v
    a,b = scores[23],scores[19]
    w,l = scores[token],scores[42-token]
    runner = d["runner_up_bf16"]
    r = D["SCORE"](runner)
    check(w["rank"]==1 and w["score"]>=r>=l["score"] and
          (w["score"]==r)==(w["tied"]>1) and
          (w["score"]>l["score"] or token==19) and
          ((l["rank"],l["tied"])==(w["rank"],w["tied"]) if w["score"]==l["score"] else
           l["rank"]>w["tied"] and (r!=l["score"] or l["rank"]==2)) and
          same(d["birch_minus_cedar"],margin(a["bf16"],b["bf16"])) and
          same(d["winner_minus_runner_up"],margin(w["bf16"],runner)),"inconsistent ranks or gap")


def validate(doc,pin,evidence,stopped):
    arr=doc["cases"]
    bad=[dict(index=i,codes=v["failures"]) for i,v in enumerate(arr) if v["failures"]]
    check(digest(pin) and digest(evidence) and doc["plan_sha256"]==pin and
          doc["evidence_sha256"]==evidence and doc["complete"] is (not stopped) and
          doc["assisted"] is doc["timing_eligible"] is doc["eligible_for_unseen"] is
          doc["release_qualified"] is False and doc["original_gate_unchanged"] is True and
          doc["documents"]==1 and doc["units"]=="pre_argmax_bf16_logits" and
          1<=len(arr)<=4 and doc["pending"]==list(range(len(arr),4)) and
          doc["failures"]==bad and (len(bad)==1 and bad[0]["index"]==len(arr)-1
                                   if stopped else not bad and len(arr)==4),"digit scope")
    ref=D["evidence"]()
    check(same(doc["parents"],ref["parents"]),"digit parents")
    for i,row in enumerate(arr):
        profile = D["PROFILES"][i//2]
        mode = ("off","on")[i%2]
        check((row["index"],row["name"],row["arm"],row["mode"])==
              (i,"original",profile,mode),"digit order")
        if row["failures"]:
            continue
        s = row["state"]
        ids = ref["anchors"][profile]
        stop = D["POSITION"][profile]
        check(same(row["token_ids"],ids) and row["predictions_sha256"]==D["O"]["stamp"](ids)
              and (row["correct_positions"],row["visible_ids"],s["stop_index"])==(7,stop,stop)
              and row["exact"] is False and row["earlier_active_match"] is (True if i<2 else None)
              and (s["prompt_rows"],s["final_rows"],s["active_bytes"])==(32704,32767,D["ROW"][profile]*32767)
              and s["scratch_bytes"]==(D["SCRATCH"] if i%2 else 0)
              and row["power"]=="AC Power" and row["swapouts"]==0
              and all(type(x) is int and 0<x<12<<30 for x in
                      (s["mlx_prefill_peak_bytes"],row["peak_bytes"],row["resident_bytes"],
                       row["phys_footprint_peak_bytes"])),"digit control")
        for name in ("prefill","final"):
            root=s[name+"_sha256"]
            check(digest(root) and (i>=2 or root==ref["earlier"][name]["sha256"])
                  and (i%2==0 or root==arr[i-1]["state"][name+"_sha256"]),"digit state")
        if i%2==0:
            check("decision" not in row,"observer disabled")
        else:
            check(row["off_index"]==i-1 and row["matched_planes_per_snapshot"]==240,"off/on pair")
            decision(row["decision"],ids[43])
    check(same(doc["contrast"],None if stopped else D["contrast"](arr)),"digit contrast")

"""Matched warmed private vocabulary projection comparison on the original synthetic inputs."""
from hashlib import sha256
from pathlib import Path
import re
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"ProjectPathCheck/service.py"
PIN="0a5e8fa0d50844d26b4ed4f7fed5684cf048cb0dc710e15f70941dccb8ac98e7"
if PARENT.resolve()!=PARENT or sha256(PARENT.read_bytes()).hexdigest()!=PIN:
    raise ValueError("wrong stock service")
S=runpy.run_path(str(PARENT))
L,Service,read,digest,check=(S[k] for k in ("L","Service","read","digest","check"))
STAGE=runpy.run_path(str(HERE/"stage.py"))
check(STAGE["BASE"]==Service.source,"source chain")
ARMS=("full","tail32")
NROWS={8192:128,32704:160}
VOCAB=151936


def projection(item,arm,n,detail):
    expected=NROWS[n]
    check(type(item) is dict and arm in ARMS,"wrong arm")
    sha=item.get("full_sha256")
    check(type(sha) is str and re.fullmatch("[0-9a-f]{64}",sha) and len(set(sha))>1,"missing BF16 proof")
    a,b=item["check_start_ns"],item["check_end_ns"]
    rows=32 if arm=="tail32" else expected
    proof=dict(arm=arm,issued=2,checked=2,preload_rows=expected,forward_rows=expected,
               projected_rows=rows,words=VOCAB,full_sha256=sha,measured_sha256=sha,
               check_start_ns=a,check_end_ns=b)
    check(L["encode"](proof)==L["encode"](item),"changed final word vector or prompt geometry")
    check(type(a) is type(b) is int and detail["eval_end_ns"][-1]<=a<b<=detail["buffers_ns"],
          "untimed digest")
    return dict(preload_vector_sha256=sha,word_count=VOCAB,projected_rows=rows,
                vector_check_ns=b-a,nominal_logits_bytes=rows*VOCAB*2)


def comparison(rows,n,eligible):
    by={a:{k:[r for r in rows if r["arm"]==a and r["mode"]==k]
           for k in ("alone","deadline")} for a in ARMS}
    reports={}
    for arm,groups in by.items():
        reports[arm]={}
        for mode,g in groups.items():
            check(len(g)==4,"unmatched pair")
            reports[arm][mode]=dict(S["summarize_group"](g),
                mean_check_ms=mean(r["vector_check_ns"] for r in g)/1e6,
                mean_callback_ms=mean(r["first_callback_ns"] for r in g)/1e6,
                active_deltas_bytes=[r["mlx_after_bytes"][0]-r["mlx_before_bytes"][0] for r in g],
                forward_rows=NROWS[n],projected_rows=g[0]["projected_rows"],
                nominal_logits_bytes=g[0]["nominal_logits_bytes"])
    def gains(mode,key):
        return [a[key]-b[key] for a,b in zip(by["full"][mode],by["tail32"][mode],strict=True)]
    saved={mode:{k[:-3]:gains(mode,k) for k in (
        "private_ns","intended_ns","submit_ns","first_callback_ns","queue_ns","finish_ns")}
        for mode in ("alone","deadline")}
    def quicker(mode):
        x=saved[mode]
        return (sum(x["private"])>=4*3_000_000 and
                sum(i>0 and j>0 for i,j in zip(x["private"],x["submit"],strict=True))>=3
                and all(sum(x[k])>0 for k in ("submit","intended","first_callback")))
    violations=[[mode,k] for mode in saved for k in S["MEMORY"]
                if reports["tail32"][mode]["max_bytes"][k]>reports["full"][mode]["max_bytes"][k]]
    over=any(100*sum(t["finish_ns"] for t in by["tail32"][mode])>
             102*sum(t["finish_ns"] for t in by["full"][mode]) for mode in saved)
    ontime=all(t["on_time_service"] for a in ARMS for t in by[a]["deadline"])
    performance=eligible and ontime and not violations and not over and all(map(quicker,saved))
    return dict(by_arm=reports,paired_savings_ns=saved,all_in_stage=ontime,
                memory_regressions=violations,finish_guard=not over,
                idle_guard=quicker("alone"),loaded_guard=quicker("deadline"),
                measured_gate=performance,advance=performance and n==8192)


class Head:
    name="private-head"
    profiles=("screen",)
    repo="missing-explicit-private-head-source"
    revision=Service.revision
    source=STAGE["SOURCE"]
    marker=b"PROJECT_PRIVATE_HEAD "
    purpose=("One stock preload per process. Compare full vs final 32 hidden rows at the untied "
             "head. Same 128/160 input, 512-row cache and depth two. Exact final BF16 row SHA "
             "and natural state. >=3ms mean private saving in each mode, 3/4 paired wins in each, "
             "faster visible and callback clocks, <=2% last output cost, no peak rise. Hold known "
             "32K A failure separately. No tail or release qualification.")

    @staticmethod
    def files():
        return dict(earlier=Service.files(),deps=STAGE["DEPS"],
            policy={k:digest(read(HERE,k)) for k in
                    ("study.py","stage.py","Projection.swift.in","ProjectionWords.swift.in")})

    @staticmethod
    def schedule(n,profile):
        jobs,arms=Service.schedule(n,profile)
        return ([[call,label.replace("service-","head-"),mode,k] for call,label,mode,k in jobs],
                [ARMS[S["ARMS"].index(a)] for a in arms])

    @staticmethod
    def options(arm):
        check(arm in ARMS,"invalid projection mode")
        return dict(Service.options("conventional"),OS_PROJECT_PRIVATE_HEAD=arm)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        check(type(marker) is dict and marker.get("arm")=="conventional","wrong private evaluation")
        data=dict(marker)
        item=data.pop("projection")
        row=Service.verify(ctx,p,event,data,command,"conventional",ack)
        detail=projection(item,arm,p["n"],data["service"])
        check(detail["vector_check_ns"]<=row["private_stages_ns"]["views_and_scalar"],
              "inconsistent verification cost")
        return dict(row,**detail)

    @staticmethod
    def outcome(rows,p):
        n,profile=p["n"],p["profile"]
        jobs,arms=Head.schedule(n,profile)
        check(0<len(rows)<=len(jobs) and [r["command"] for r in rows]==jobs[:len(rows)] and
              [r["arm"] for r in rows]==arms[:len(rows)] and
              all((r["mode"],r["value"])==(r["command"][2],int(r["command"][3])) for r in rows),
              "changed panel")
        check(len({r["preload_vector_sha256"] for r in rows})==1,"cross-process word drift")
        result=L["summary_common"](rows,n,profile)
        result.update(complete=len(jobs)==len(rows),advance=False,measured_gate=False,
                      preloads=sum(r["warmup_ids"] for r in rows)//7,
                      warmup_ids=sum(r["warmup_ids"] for r in rows),
                      matched_vectors=len(rows),known_agent_a_miss=n==32704,
                      paired_p95_established=False)
        if result["complete"]:
            check(result["matched_active_states"]==32 and result["warmup_ids"]==112 and
                  result["delivered_ids"]==(560 if n==8192 else 504) and
                  result["all_correct"]==(32 if n==8192 else 24),"wrong natural reference")
            result.update(comparison(rows,n,result["eligible"]))
        return result


if __name__=="__main__":
    L["cli"](Head)

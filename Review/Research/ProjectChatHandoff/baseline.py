"""Extract intervals from the sealed parent only. No model data or native execution."""
import json
from pathlib import Path
import runpy
from statistics import mean

HERE=Path(__file__).resolve().parent
V=runpy.run_path(str(HERE/"stage.py"))["V"]
check, read, encode = (V[k] for k in ("check","read","encode"))
PUBLISHED={
    8192:("v-screen-8192-02","1bea307e3f06625c7188a50b4bbee72dc0c7bf86d6891cdeb684c9a62d997361"),
    32704:("v-screen-32704-01","301e44c239ac0e0bf8b711a9ebecbfb958d1fcdf785dcb4b56082c9d2173e0bd"),
}


def rows(n):
    name,seal=PUBLISHED[n]
    root=HERE.parents[1]/"docs/prefill/project-cycle2/evidence"/name/"data"
    index=json.loads(read(root,"registry.json",seal))
    plan=json.loads(read(root,"plan.json",index["pin"]))
    report=json.loads(read(root,"verified.json",index["report_sha256"]))
    check(plan["n"]==n and plan["commands"]==V["Veto"].schedule(n,"screen")[0] and
          plan["arms"]==V["Veto"].schedule(n,"screen")[1] and report["pin"]==index["pin"] and
          len(report["runs"])==16,"parent inventory")
    for i,result in enumerate(report["runs"]):
        filename=f"{i:02}.json"
        raw=json.loads(read(root,filename,index["files"][filename]))
        event,=raw["events"]
        marker=raw["marker"]
        check(raw["index"]==i and raw["pin"]==index["pin"] and
              result["arm"]==marker["arm"]==plan["arms"][i] and
              result["command"]==plan["commands"][i],"changed parent row")
        decoders=marker["decoders"]
        logs=[d["veto"] for d in decoders]
        audit=V["timing"](event,decoders,logs,result["arm"])
        check(encode(audit)==encode({k:result[k] for k in audit}),"changed command clocks")
        yield event,marker,result,plan["controls"]


def profile(n):
    groups={}
    for e,m,r,_ in rows(n):
        means=groups.setdefault((r["arm"],r["mode"]),{})
        for key in ("queue","intended","private","detection_to_drain","drain_to_claim","receipt_to_detection"):
            if r[key+"_ns"] is not None:
                means.setdefault(key,[]).append(r[key+"_ns"])
        if r["arm"]=="recheck" and r["mode"]=="decode":
            check(r["arrival_in_encoding"] and r["native_resumed"] and e["route"]=="agent_a",
                  "missing precommit window")
            log=m["decoders"][0]["veto"]["steps"]
            a=e["agent_a"]
            dropped,=[s["discarded_ns"] for s in log if "discarded_ns" in s]
            first=next(s["attempt_ns"] for s in log if s["resumed"])
            means.setdefault("after_discard_to_drain",[]).append(a["drained_ns"]-dropped)
            means.setdefault("resume_to_attempt",[]).append(first-a["native_resume_ns"])
    return {a+"_"+m:{k:round(mean(v)/1e6,5) for k,v in costs.items()}
            for (a,m),costs in groups.items()}


if __name__=="__main__":
    print(json.dumps({n:profile(n) for n in PUBLISHED},indent=2,sort_keys=True))

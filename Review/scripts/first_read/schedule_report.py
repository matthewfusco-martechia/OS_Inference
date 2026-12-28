"""Recompute the Qwen3-14B scheduling screen from its compact records on CPU."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"docs/prefill/scheduling"
RUNS = ROOT/"m5"
baseline = runpy.run_path(str(HERE/"schedule_original.py"))
verify = baseline["verify"]
check, parse = verify["check"], verify["parse"]


def report():
    folders = {}
    for n in ("8192","32704"):
        plan = (ROOT/("m5-"+n+"-plan.json")).read_bytes()
        folders[n] = (RUNS/n,sha256(plan).hexdigest())
    target = baseline["summary"](RUNS/"original",folders)
    lengths = {}
    for n,(folder,pin) in folders.items():
        replay = verify["verify"](folder,pin)["lengths"][n]
        plan = parse((folder/"plan.json").read_bytes())
        data = {key:parse((folder/(key+".json")).read_bytes()) for key in plan["schedule"]}
        names = [k for k in plan["builds"][n] if not k.startswith("audit-")]
        rows = {}
        for name in names:
            answers = [data[f"{task}-{name}-{n}"] for task in verify["TASKS"]]
            control = [data[f"{task}-current-{n}"] for task in verify["TASKS"]]
            audit = data[f"audit-{name}-{n}"]
            other = data[f"audit-current-{n}"]
            values = target["lengths"][n]["routes"][name]
            compared = replay["variants"].get(name,{})
            rows[name] = dict(**values,peak_gib=max(v["peak_gib"] for v in answers),
                saved_vs_current_pct=compared.get("saved_pct",0),wins=compared.get("faster_on"),
                mean_first_text_s=mean(v["first_text_s"] for v in answers),
                matched_ids=sum(verify["matches"](a,b) for a,b in zip(answers,control)),
                active_cache_matches=audit["cache_sha256"]==other["cache_sha256"],
                fields_correct=sum(v["correct_positions"] for v in answers),
                exact_documents=sum(v["exact_answer"] for v in answers),
                eligible_for_confirmation=compared.get("eligible",False))
        lengths[n] = {k:v for k,v in target["lengths"][n].items() if k!="routes"}
        lengths[n].update(memory=replay["memory"],max_abs_clock_gap_s=replay["max_abs_clock_gap_s"],
                          qualifying=replay["qualifying"],routes=rows)
    return dict(engine="OS Inference Qwen3-14B affine 4-bit",device="Apple M5 Pro",
                lengths=lengths, scope=target["scope"]+" All tests used fresh tokenized prompts. "
                "Field accuracy uses the frozen 6-digit scorer. One dictionary cache audit per route and length.")


if __name__=="__main__":
    print(json.dumps(report(),indent=2,allow_nan=False))

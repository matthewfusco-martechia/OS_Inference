"""Read a closed parity probe without loading model files or opening a device."""
from hashlib import sha256
from html import escape
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
STUDY="40cee8618f80f251074d20adef63456e2692fc95c4cbb37a2553248a32b2d6be"
REG="e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5"


def known(path,pin):
    if path.resolve(strict=True)!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("source for closed writer study changed")
    return runpy.run_path(str(path))


M=known(HERE/"study.py",STUDY)
reg=known(HERE.parents[1]/"scripts/project/registration.py",REG)
same,check=M["same"],M["check"]


def close(folder,pin,stamp,stopped):
    """The full review separately reconstructs all prompts with the original tokenizer."""
    t=object.__new__(M["Trial"])
    t.reg,t.parse=reg,reg["parse"]
    plan,_,_,report=t.inspect(Path(folder).absolute(),pin)
    same(plan["commands"],M["A"]["commands"](),"registered commands")
    check(type(stopped) is bool and report["stamp"]==stamp and report["complete"] is (not stopped)
          and len(report["failures"])==int(stopped),"not a final disposition")
    summarize(report)
    return report


def summarize(d):
    runs=d["runs"]
    n=len(runs)
    attempted=n+len(d["failures"])
    check(n<=10 and d["timing_eligible"] is d["dispatch"] is d["release"] is
          d["answer_quality_scored"] is False and
          ((n==10 and not d["failures"]) or (n<10 and len(d["failures"])==1 and
            d["failures"][0]["index"]==n and d["failures"][0]["reason"] in M["REASONS"])),"writer disposition")
    controls=44*n
    repl=0
    # Each injected rejection applies to a different side. Reconstruct the outcome directly.
    owed=((18,22),)*4+((None,None),)*2+((None,22),)*2+((18,None),)*2
    submits=(2,2,1,1,0,0,1,1,1,1)
    observed_steps=0
    for i,r in enumerate(runs):
        _,name,arm,order,fault=M["CMD"][i]
        ids=[[] if t is None else [t] for t in owed[i]]
        mask=sum(1<<s for s,x in enumerate(ids) if x)
        same([r["index"],r["run"],r["arm"],r["order"],r["fault"],r["seeds"],r["final_ids"],
              r["callbacks"],r["received_mask"],r["command_count"]],
             [i,name,arm,order,fault,[23,17],ids,44+mask.bit_count(),mask,submits[i]],"wrong outcome")
        same(r["control"],runs[0]["control"],"old state drift")
        for j in range(2):
            chosen="final" if ids[j] else "control"
            check(r["final"][j]==runs[0][chosen][j],"incorrect active cache")
        check(len(r["drain_ns"])==submits[i] and sum(r["drain_ns"])<r["step_ns"] and
              r["process"]["swapouts"]==0 and r["largest_gap_s"]<=1.5,"drain or sampling")
        observed_steps+=int(r["step_samples"]>0)
        repl+=44+mask.bit_count()
    sampled=max((v["process"]["sampled_peak_bytes"] for v in runs),default=None)
    lifetime=max((max(v["peak_footprint_bytes"],v["peak_resident_bytes"]) for v in runs),default=None)
    same([d["verified"],d["attempted"],d["pending"],d["complete"],d["matched_control_ids"],
          d["matched_replacement_ids"],d["sampled_peak_bytes"],d["max_lifetime_bytes"]],
         [n,attempted,list(range(attempted,10)),n==10,controls,repl,sampled,lifetime],"writer totals")
    return dict(verified=n,attempted=attempted,unattempted=10-attempted,failed=d["failures"],
                control_ids=controls,tentative_ids=repl,delivered_extra_ids=repl-controls,
                drained_commands=sum(submits[:n]),step_sampling_coverage=observed_steps,
                sampled_peak_bytes=sampled,lifetime_counter_max_bytes=lifetime,
                verdict="verified_parity" if n==10 else "stopped",service_eligible=False)


def render(name,d,link,table):
    z=summarize(d)
    label="Both orders and all local faults matched" if d["complete"] else "Stopped"
    def gib(b):
        return f"{b/2**30:.3f}"
    lines=[]
    for row in d["runs"]:
        seq=("A then B","B then A")[row["order"]=="ba"]
        lines.append([row["arm"].title(),seq,row["fault"].title(),str(row["command_count"]),
                      *[str(t[0]) if t else "Withheld" for t in row["final_ids"]],
                      str(row["step_samples"]),gib(row["process"]["sampled_peak_bytes"]),
                      gib(max(row["peak_footprint_bytes"],row["peak_resident_bytes"]))])
    for bad in d["failures"]:
        _,_,arm,seq,fault=M["CMD"][bad["index"]]
        lines.append([arm.title(),seq.upper(),fault.title(),"—","—","—","—","—",escape(bad["reason"])])
    return (f'<details><summary>8K · Two tentative writers · {label}</summary>'
            +table(["Arm","Order","Local condition","Drained","A next ID","B next ID",
                    "Step samples","Sample peak GiB","Lifetime peak GiB or failure"],lines,
                   "Only verified rows count. A withheld output must preserve that prior active state.")
            +f'<p>{z["verified"]}/10 verified, {z["unattempted"]} unattempted. '
             f'{z["control_ids"]} control IDs and {z["tentative_ids"]} tentative IDs matched. '
             f'Only {z["delivered_extra_ids"]} of the tentative IDs extend the two existing histories. '
             f'{z["step_sampling_coverage"]} verified steps overlapped a memory sample. '
             'The held final sample follows the release of the temporary writers.</p>'
             '<p>Two synthetic inputs at the first unequal feedback token. Local cancellation and revocation '
             'exercise tentative output only. No change to a live branch, complete answer, chat latency or speed '
             'claim. '+link(name)+'</p></details>')

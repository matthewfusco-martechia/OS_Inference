"""Secondary display verification, after the required tokenized replay in study.py."""
from copy import deepcopy
from hashlib import sha256
from html import escape
from pathlib import Path
import runpy

SCRIPT = Path(__file__).resolve().with_name("study.py")
if SCRIPT.is_symlink() or sha256(SCRIPT.read_bytes()).hexdigest()!="4b76ca8301dcb17619541b05386cd6331aedf6c4cb0c7619a5d69cbacc6f4b60":
    raise ValueError("probe source")
S = runpy.run_path(str(SCRIPT))
Q,A,C,bind,bounded,parse,check,same = (S[k] for k in ("Q","A","C","bind","bounded","parse","check","same"))


def pinned(bank):
    """Bind the display to the original *scored* public control and every raw byte."""
    for name,h in S["INDEX"].items():
        root = bank/name
        ix = parse(bounded(root/"index.json",h))
        path = root/"data"
        check(not ix["study"]["stopped"] and {x.name for x in path.iterdir()}==set(ix["files"]),"control")
        for key,digest in ix["files"].items():
            bounded(path/key,digest)
        prior = parse(bounded(root/"verified.json",ix["report_sha256"]))
    rows = {i:parse(bounded(path/f"{i:02}.json",ix["files"][f"{i:02}.json"])) for i in (5,6,9)}
    return dict(plan=parse(bounded(path/"plan.json",ix["study"]["pin"])),
                rows=rows,report=prior,controls=None,fresh={})


def match(prior,n,i,pin,row,fixtures,ctx,refs,fresh):
    # Reuse scores only after comparing the complete non-clock response to
    # the immutable scored record. The outer witness checks all changed times.
    check(n==32704 and i in prior["rows"],"service")
    old = deepcopy(prior["rows"][i]["row"])
    old.update(plan=pin,entry_offset_ns=row["entry_offset_ns"],done_ns=row["done_ns"],
               peak_mlx_bytes=row["peak_mlx_bytes"])
    for previous,current in zip(old["turns"],row["turns"],strict=True):
        for key in ("start_ns","end_ns","first_ns","last_ns"):
            if key in previous:
                previous[key] = current[key]
    same(row,old,"changed reply")
    r = prior["report"]["jobs"][i]
    return {k:r[k] for k in ("scores","forced_ids","served","deferred","max_accepted_bytes","deferred_bytes")}


def active_floor(step,rec):
    if step["arm"]!="marks":
        return
    # A and chat stay held while B evaluates. A low, fabricated counter must
    # never make a process peak eligible for a later attention experiment.
    phase = {m["point"]:m for m in rec["phases"]["marks"]}
    floor = phase[8]["active"]
    check(all(m[4]>=floor for m in rec["row"]["chunk_marks"]["marks"]),"lost held state")


def display_replay(folder,meta,bank):
    prior = pinned(bank)
    def response(*args):
        return match(prior,*args)
    base = bind(A["verify_record"],C=dict(C,response=response))
    phase = bind(Q["verify_record"],A=dict(A,verify_record=base))
    core = bind(S["verify"],Q=dict(Q,verify_record=phase))
    def validate(p,tools,prior,step,rec,*args):
        result = core(p,tools,prior,step,rec,*args)
        active_floor(step,rec)
        return result
    _,_,report = bind(S["inspect"],verify=validate)(folder,meta["pin"],prior,None)
    check(report["evidence"]==meta["evidence"] and report["complete"] is (not meta["stopped"]),"receipt")
    return report


def view(name,r,link,table):
    mode = r["mode"]
    label = {"chunk":"Edited project · B memory peaks", "tile":"Unchanged project · chat projection"}[mode]
    result = "complete" if r["complete"] else "stopped at "+escape(r["terminal"]["reason"])
    block = ["<details><summary>32K · "+label+" · "+result+"</summary>"]
    if r["jobs"]:
        block.append("<p>Each checked row matched the original predictions, active caches, admissions and branch snapshots. "
                     "Three of the four original agent controls answered incorrectly. The private ticket has no answer score. "
                     "Only completed checks appear in the table.</p>")
    else:
        block.append("<p>No completed process. No comparison of predictions or memory.</p>")
    rows = []
    for x in r["jobs"]:
        note = "–"
        q = x["probe"]
        if x["arm"]=="marks":
            def number(k):
                return str(q[k]+1) if q[k] is not None else "unknown"
            note = f'Process {number("peak_chunk")} · MLX {number("mlx_first_peak_chunk")} · {q["peak_sweeps"]}/{q["peak_ticks"]} full peak sweeps'
        if x["arm"] in ("full","tail64"):
            note = f'{q["head_rows"]} head rows · {q["chat_first_ns"]/1e6:.2f} ms to first ID'
        rows.append([str(x["index"]),escape(x["arm"]),escape(x["action"]),str(x["forced_ids"]),
                     f'{x["sampled_peak_bytes"]/2**30:.4f}',f'{x["peak_mlx_bytes"]/2**30:.4f}',note])
    if rows:
        block.append(table(["Slot","Mode","Service","IDs","Sampled GiB","MLX GiB","Observation"],rows))
    if not r["complete"]:
        terminal = r["terminal"]
        failed = terminal["failed_guard"]
        block.append("<p>The series stopped. No paired conclusion. ")
        if terminal["reason"]=="busy":
            values = ", ".join("unknown" if n is None else f"{n}%" for n in failed["gpu_busy_pct"])
            block.append(f'GPU activity readings were {values}. ' if values else 'GPU readings unavailable. ')
        peak = failed["sampled_peak_bytes"]
        block.append(f'The last guard captured {peak:,} sampled bytes.</p>' if peak else
                     "No process peak was recorded.</p>")
    elif mode=="chunk":
        block.append("<p>Chunks are numbered 1–8. A process maximum requires every tied poll to fit inside one evaluation. "
                     +("Both marked processes placed both peaks inside the last evaluation."
                       if r["last_evaluation_reproduced"] else "The two marked runs could not both place the peaks in the last evaluation.")+"</p>")
    else:
        block.append("<p>Each checked head produced the same 151,936 final BF16 words by digest. "
                     "A is the full projection. B computes the final 64 rows. Positive A minus B favors B.</p>")
        comparisons=[]
        probes=[x["probe"] for x in r["jobs"] if x["probe"]]
        for z,(i,j) in zip(r["paired"],((0,1),(3,2)),strict=True):
            full,tail=probes[i],probes[j]
            def saved(k):
                return f'{(full[k]-tail[k])/1e6:+.3f}'
            comparisons.append([z["order"],f'{z["sampled_saved_bytes"]/2**20:.2f}',
                                f'{z["allocator_saved_bytes"]/2**20:.2f}',saved("chat_first_ns"),
                                saved("chat_last_ns"),saved("chat_ns"),saved("elapsed_ns")])
        block.append(table(["Order","Sampled MiB saved","MLX MiB saved","First ID ms saved",
                            "Last ID ms saved","Chat ms saved","Whole process ms saved"],comparisons))
        block.append("<p>Negative time saved means B took longer. Chat time covers the private turn. "
                     "Whole process time also includes the agent work and checks. Each order ran once. "
                     "These observations do not establish a sustained improvement.</p>")
    block.append("<p>Separate memory measures. No first-read, tail-latency or release credit. "+link(name)+"</p></details>")
    return "".join(block)

"""Fresh 32K comparison. Register once in pbench with the complete probe.

    python3 -I -B -S "$SRC/project_panel_run.py" OUT --init --probe FULL.jsonl
    "$PY" -I -B "$SRC/project_panel_run.py" OUT --pin PLAN --index I
    python3 -I -B -S "$SRC/project_panel_run.py" OUT --pin PLAN

Run 0..8 under the normal serialized device queue, with an idle check
before every job. CPU replay reads only the sanitized records folder.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys


HERE = Path(__file__).resolve().parent
micro = runpy.run_path(str(HERE/"project_panel_probe.py"))
stage = micro["stage"]
base = stage["base"]
run = runpy.run_path(str(HERE/"schedule_run.py"))
v = runpy.run_path(str(HERE/"schedule_verify.py"))
check, fields, parse, pinned = (v[k] for k in ("check","fields","parse","pinned"))
encode, digest = base["encode"],base["digest"]
SIZE = "32704"
NAMES = ("original","current","candidate")
ORDER = [f"{phase}-{arm}-{SIZE}" for phase,arms in (
    ("audit",("current","candidate","fallback")),("dictionary",NAMES),("logbook",NAMES[::-1]))
    for arm in arms]
SCRIPTS = ("project_panel_run.py","project_panel_probe.py","schedule_run.py","schedule_verify.py",
           "backend_verify.py","memory_samples.py","low_run.py")


def layout(binary, diagnostic, bench, probe):
    prior = base["controls"]()
    refs = prior[SIZE]
    reserved = set(v["DIAGS"].values()) | {s["binary"] for a in prior.values() for s in a.values()}
    extra = {binary,diagnostic,bench,probe}
    check(len(extra)==4 and all(v["digest"](x) and x not in reserved for x in extra),
          "Different executable or probe required")
    current = refs["reference"]
    builds = {"current":current,"original":refs["original"],
              "candidate":dict(current,build=stage["BUILD"],binary=binary),
              "audit-current":dict(current,build="m5attnldiag",binary=v["DIAGS"][SIZE]),
              "audit-candidate":dict(current,build=stage["BUILD"]+"diag",binary=diagnostic)}
    builds["audit-fallback"] = dict(builds["audit-candidate"], settings={})
    return dict(builds=builds,schedule=ORDER,stage=micro["RECEIPT"],probe_binary=bench,
                probe_sha256=probe,scripts={k:digest(HERE/k) for k in SCRIPTS})


def plan(root, raw):
    manifest = parse(pinned(root/stage["MARK"],micro["RECEIPT"]))
    fields(manifest,"stage",panel_sources=micro["IDENTITY"])
    for folder,key in ((root,"staged"),(HERE,"sources")):
        for name,pin in manifest[key].items():
            check(digest(folder/name)==pin,"Changed stage input "+name)
    check(digest(root/"lib/Cmlx.o")=="9cea858977cc300ed47b576cd83742a50ad0f2ca0ac55ac3a5207d2e3348e0bd",
          "Changed MLX object")
    audit = micro["replay"](raw)
    check(audit["exact"],"Full BF16 audit required")
    data = layout(digest(root/stage["BUILD"]/"oscilla"),digest(root/(stage["BUILD"]+"diag")/"oscilla"),
                  digest(root/stage["PROBE"]/"bench"),audit["sha256"])
    for spec in data["builds"].values():
        check(digest(root/spec["build"]/"oscilla")==spec["binary"],"Changed benchmark binary")
    return data


def register(out, path):
    raw = path.read_bytes()
    payload = encode(plan(Path.cwd(),raw))
    out.mkdir(mode=0o700,parents=True)
    for key in ("private","records"):
        (out/key).mkdir(mode=0o700)
    (out/"records/plan.json").write_bytes(payload)
    (out/"records/panelprobe.jsonl").write_bytes(raw)
    print(sha256(payload).hexdigest())


def request(name, data):
    phase,role,n = name.split("-")
    check(n==SIZE,"Only the long route can run")
    spec = data["builds"][("audit-" if phase=="audit" else "")+role]
    alias = ("original" if role in ("fallback","original") else
             "reference" if role=="current" and phase!="audit" else "core")
    return phase,role,spec,alias


def validate(row, name, data, controls):
    phase,role,spec,alias = request(name,data)
    control = controls[SIZE,"dictionary" if phase=="audit" else phase]
    marker = control["marker"]
    if role=="candidate":
        marker = marker+["panels"]
    elif role in ("original","fallback"):
        marker = []
    fields(row,name,arm=alias,token_ids=control["token_ids"],swapouts_pages=0,reused_tokens=0)
    ref = dict(control,settings=spec["settings"],marker=marker)
    # The pinned launch helper labels an unconfigured binary "original".
    # Validate that alias first, then adapt it to the schedule replay API.
    v["observation"](dict(row,arm="reference" if role=="current" else "core"),name,spec,ref)
    if phase=="audit":
        fields(row,name,cache_sha256=controls[SIZE,"audit"]["cache_sha256"])


def trial(out,pin,index):
    check(os.environ.get("OS_LOCAL_M5_QUEUE")==os.environ.get("OS_CORE_QUEUE")=="1",
          "The serial M5 queue is required")
    folder = out/"records"
    data = plan(Path.cwd(),(folder/"panelprobe.jsonl").read_bytes())
    check(index in range(len(ORDER)) and encode(data)==pinned(folder/"plan.json",pin),"Changed schedule")
    _,controls = v["archive"]()
    previous, power = (0,0),None
    for key in ORDER[:index]:
        prior = parse((folder/(key+".json")).read_bytes())
        validate(prior,key,data,controls)
        previous,src,_ = v["clocks"](parse((folder/(key+".clock.json")).read_bytes()),prior,key,previous)
        check(power in (None,src),"Power changed")
        power = src
    name = ORDER[index]
    phase,role,spec,alias = request(name,data)
    label = f"{phase}-{alias}-{SIZE}"
    work = out/"private"/name
    check(not (folder/(name+".json")).exists(),"Existing attempt")
    work.mkdir(mode=0o700)
    start = run["clock"]("start")
    check(power in (None,start["start_power"]),"Changed power")
    subprocess.run([sys.executable,"-I","-B",str(HERE/"low_run.py"),"m5",str(work),
                    label,json.dumps(spec)],check=True)
    clock = dict(start,**run["clock"]("end"))
    (work/"clock.json").write_bytes(encode(clock))
    row = parse((work/(label+"-report.json")).read_bytes())
    for suffix,obj in ((".clock.json",clock),(".json",row)):
        with (folder/(name+suffix)).open("xb") as f:
            f.write(encode(obj))
    v["clocks"](clock,row,name,previous)
    validate(row,name,data,controls)
    if phase!="audit":
        trace = run["collect"](work/(label+".json"),row)
        table = folder/"memory.json"
        memory = parse(table.read_bytes()) if table.exists() else dict(columns=v["memory"]["columns"],traces={})
        check(name not in memory["traces"],"Existing trace")
        memory["traces"][name] = trace
        tmp = folder/"memory.tmp"
        tmp.write_text(json.dumps(memory,separators=(",",":"),allow_nan=False)+"\n")
        tmp.replace(table)
        v["trace"](trace,row,name)
    print(name,"exact", "KV" if phase=="audit" else round(row["ttft_s"],4),clock["start_power"])


def verify(folder,pin):
    payload = pinned(folder/"plan.json",pin)
    data = parse(payload)
    builds = data["builds"]
    probe = micro["replay"](pinned(folder/"panelprobe.jsonl",data["probe_sha256"]))
    check(probe["exact"] and payload==encode(layout(builds["candidate"]["binary"],
          builds["audit-candidate"]["binary"],data["probe_binary"],probe["sha256"])),"Changed panel plan")
    found = {k.name for k in folder.iterdir() if k.name.startswith(("audit-","dictionary-","logbook-"))}
    check(found=={name+ext for name in ORDER for ext in (".json",".clock.json")},"Unexpected attempts")
    traces = v["load_traces"](folder,ORDER)
    _,controls = v["archive"]()
    rows,powers,gaps,intervals,last = {},set(),[],[],(0,0)
    for name in ORDER:
        phase,role,_,_ = request(name,data)
        row = parse((folder/(name+".json")).read_bytes())
        validate(row,name,data,controls)
        rows[phase,role] = row
        last,power,gap = v["clocks"](parse((folder/(name+".clock.json")).read_bytes()),row,name,last)
        powers.add(power)
        gaps.append(gap)
        if phase!="audit":
            intervals.append(v["trace"](traces[name],row,name))
    check(len(powers)==1,"Mixed power")
    by_arm = {}
    for role in NAMES:
        pair = [rows[k,role] for k in v["TASKS"]]
        by_arm[role] = dict(mean_s=mean(r["ttft_s"] for r in pair),
                            peak_gib=max(r["peak_gib"] for r in pair),
                            matched_predictions=sum(v["matches"](rows[k,role],controls[SIZE,k])
                                                    for k in v["TASKS"]),
                            fields_correct=sum(r["correct_positions"] for r in pair))
    comparison = v["compare"](rows,controls,SIZE,"candidate")
    return dict(status="replayed",n=int(SIZE),pin=pin,power=powers.pop(),
                max_abs_clock_gap_s=max(gaps),max_poll_interval_s=max(intervals),
                samples=sum(map(len,traces.values())),
                active_cache_and_fallback_match=all(
                    rows["audit",role]["cache_sha256"]==controls[SIZE,"audit"]["cache_sha256"]
                    for role in ("current","candidate","fallback")),
                microprobe=dict(sha256=probe["sha256"],shapes=probe["shapes"],exact=probe["exact"],
                                long_shapes=probe["lengths"][SIZE]),
                timed=by_arm,candidate_vs_current=comparison,
                eligible_for_repetition=comparison["eligible"],
                scope="32K dictionary and logbook in reversed arm orders. Separate dictionary cache "
                      "audits include the original MLX path in the unset-mode candidate binary.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--init",action="store_true")
    p.add_argument("--probe",type=Path)
    p.add_argument("--pin")
    p.add_argument("--index",type=int)
    args = p.parse_args()
    if args.init and args.probe and not args.pin and args.index is None:
        register(args.out.resolve(),args.probe)
    elif args.pin and not args.init and not args.probe:
        if args.index is None:
            print(json.dumps(verify(args.out/"records",args.pin),indent=2,allow_nan=False))
        else:
            trial(args.out.resolve(),args.pin,args.index)
    else:
        p.error("Specify --init --probe JSONL or --pin PLAN_SHA256 [--index I]")

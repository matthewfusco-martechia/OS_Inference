"""Match one warm live history against eight private histories and no reuse.

All 16 inputs are frozen before this comparison. This is a matched control,
not an unseen task set, a production dispatcher or simultaneous GPU execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import re
import runpy
from statistics import median
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = "a8ba022e59b4e9aa1a7fe97229ed50b8a8174f48"
DELTA = "a583658800b2e3af34f1ac81707641fe2d97d600aef3bd2527448877800096ce"
SCALE = "3603d1cc03cc0229b0766dbdb2470f47b3d238dee2acfc812e84d2279265f7f3"
CAPTURE = "e3da6d2020324088582c302e860b9fc4b497ca875900d7882879632291a1d875"
OLDER = "41dbdef7d3b619ef16b3756b61dc34f284af46807c105e8dde17564b0cd0e341"
ORDER = ("serial","live","shared","shared","live","serial")
FILES = ["plan.json"]+[f"trial-{i:02}/{f}" for i in range(6) for f in ("trace.json","results.jsonl")]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def frozen(p,digest):
    if p.is_symlink() or sha(p.read_bytes())!=digest:
        raise ValueError("changed dependency")
    return p


frozen(HERE/"control.diff",DELTA)
frozen(ROOT/"scripts/project/screen_capture.py",CAPTURE)
S = runpy.run_path(str(frozen(ROOT/"scripts/project/scale.py",SCALE)))
check,fields,emit,parse = (S[k] for k in ("check","fields","emit","parse"))
capture,classic = S["capture"],S["classic"]
BASE = ROOT/"docs/prefill/project-cycle/evidence/scale-replace/trial-02/results.jsonl"
CONTROL = [parse(line) for line in frozen(BASE,OLDER).read_bytes().splitlines()]
check(len(CONTROL)==16 and all(r["route"]=="scale-serial" for r in CONTROL),"prior reference")
LIVE = S["keys"]-set("held_bytes required_bytes budget_bytes retained_bytes retained_sha256 shared_tokens prefix_used".split())
TRACE = set("command binary_sha256 power_start power_end samples attempted missed elapsed_s wall_s swapouts sampled_peak_bytes".split())


def prepare(binary,manifest):
    base = S["layout"]("replace",binary,manifest)
    return dict(base,schema=2,source=SOURCE,delta=DELTA,previous_serial=OLDER,
                logic=sha(Path(__file__).read_bytes()),scale=SCALE,capture=CAPTURE,
                schedule=[["scale-"+mode,"8","2",manifest] for mode in ORDER],
                rule="All 96 answers, active states and forced streams must match. No missed polls or "
                     "swaps. All shared peaks below 12 GiB. Require 2x vs no reuse in both directions. "
                     "Measure overhead against live separately. A 5% slower live-relative time in "
                     "either direction blocks advancing to a larger mixed workload.")


def register(dest,binary,tok):
    _,_,manifest = S["make"](tok)
    body = emit(prepare(binary,manifest))
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    (dest/"plan.json").write_bytes(body)
    return sha(body)


def read(root,key):
    rel = Path(key)
    check(key in FILES+["verified.json","registry.json"] and not root.is_symlink(),"bad path")
    p = root
    for part in rel.parts:
        p /= part
        check(not p.is_symlink(),"linked input")
    check(p.is_file() and 0<p.stat().st_size<4<<20,"input size")
    return p.read_bytes()


def load(root,pin,tok):
    data,meta,manifest = S["make"](tok)
    body = read(root,"plan.json")
    check(sha(body)==pin,"changed plan pin")
    plan = parse(body)
    check(body==emit(prepare(plan["binary"],manifest)),"unregistered plan")
    return plan,data,meta


def run(root,pin,fixtures,binary,index,tok):
    plan,data,meta = load(root,pin,tok)
    check(0<=index<6 and sorted(t.name for t in root.glob("trial-*"))==
          [f"trial-{i:02}" for i in range(index)],"finish in registered order")
    check(all((fixtures/name).read_bytes()==raw for name,raw in data.items()),"changed fixture")
    driver = S["ref"]["load_driver"]()
    capture["check_host"](driver,Path(os.environ["OSCILLA_MODEL_DIR"]))
    rows,trace = capture["run"](driver,binary,plan["binary"],fixtures,root,
                              f"trial-{index:02}",plan["schedule"][index])
    trial(plan,index,rows,trace,meta,tok)


def trial(plan,i,rows,trace,meta,tok):
    check(len(rows)==16 and set(trace)==TRACE,"incomplete trial")
    mode = ORDER[i]
    spec = plan["schedule"][i]
    start = rows[0]["request_from_spawn_s"]
    entry,init = (rows[0][k] for k in ("entry_from_spawn_s","initialize_s"))
    pos = classic["positive"]
    check(pos(start) and pos(init) and pos(entry) and start+1e-6>=entry+init,"early start")
    end = start
    retained,ready,correct,wait = {},[],0,[]
    for j,(r,old) in enumerate(zip(rows,CONTROL,strict=True)):
        name = f"s{j%8}r{j//8}"
        check(set(r)==(LIVE if mode=="live" else S["keys"]),"unrecognized result")
        fields(r,"request identity",run=f"trial-{i:02}-{j}",route="scale-"+mode,audit=True,
               case=name,size=8192,sequence=j,slot=j%8,slots=8,round=j//8,rounds=2,
               prompt_sha256=meta[name]["sha256"],entry_from_spawn_s=entry,initialize_s=init)
        S["ref"]["ensure_same"](r,old)
        if mode=="live":
            reused = 6144 if j else 0
            fields(r,"live shape",status="ok",allocated_bytes=9728*46080,
                   reused=reused,processed=8192-reused,cache_bytes=(8192+63)*46080)
        else:
            fields(r,"private geometry",**S["geometry"](8,mode,j))
            if mode=="shared":
                retained[str(j%8)] = r["cache_sha256"]
            fields(r,"committed histories",retained_sha256=retained if j==15 else None)
        t,v,last,wall,clock = (r[k] for k in ("ttft_s","visible_s","total_s","wall_s","request_from_spawn_s"))
        check(all(pos(x) for x in (t,v,last,wall,clock)) and clock+1e-6>=end and t<=v<=last<=wall
              and type(r["peak_mlx_bytes"]) is int and r["peak_mlx_bytes"]>0,"invalid timing")
        correct += int(S["quality"](r,meta[name],tok)["exact"])
        end = clock+wall
        wait.append(clock-start)
        ready.append(clock-start+v)
    clock = classic["process"](trace,spec,plan["binary"],end)
    check(clock["samples"] and clock["power"]=="AC Power","timing coverage")
    seconds = end-start
    return dict(index=i,route=mode,service_s=seconds,from_spawn_s=end,
                processed=sum(t["processed"] for t in rows),complete=len(rows),correct=correct,
                correct_per_min=60*correct/seconds,median_text_s=median(ready),max_wait_s=max(wait),
                state_count={"live":1,"shared":8,"serial":0}[mode],
                retained_bytes=rows[-1]["allocated_bytes" if mode=="live" else "retained_bytes"],
                matching_predictions=1024,matching_caches=16,**clock)


def analyze(results):
    check(len(results)==6 and tuple(v["route"] for v in results)==ORDER,"wrong order")
    pairs = []
    for a,b,c in ((0,1,2),(5,4,3)):
        fresh,live,shared = (results[j] for j in (a,b,c))
        pairs.append(dict(indices=[a,b,c],over_fresh=fresh["service_s"]/shared["service_s"],
                          over_live=live["service_s"]/shared["service_s"],
                          extra_percent=(shared["service_s"]/live["service_s"]-1)*100,
                          extra_bytes=shared["retained_bytes"]-live["retained_bytes"]))
    checks = dict(task=all(x["complete"]==x["correct"]==16 for x in results),
                  measured=all(x["missed_polls"]==0 for x in results),
                  memory=all(x["sampled_peak_bytes"]<12<<30 for x in results if x["route"]=="shared"),
                  doubling=all(x["over_fresh"]>=2 for x in pairs),
                  live_cost=all(x["extra_percent"]<5 for x in pairs))
    return dict(schema=1,pairs=pairs,runs=results,checks=checks,continue_screen=all(checks.values()),
                release_qualified=False,matched_ids=sum(x["matching_predictions"] for x in results),
                matching_caches=sum(x["matching_caches"] for x in results),
                scope="Same synthetic inputs in reverse arm order. All 16 requests available at time zero. "
                      "Window begins at first dispatch and ends at last response digest. Serial GPU execution. "
                      "One live history overwrites old private state. No p95 or product claim.")


def calculate(root,pin,tok):
    plan,_,meta = load(root,pin,tok)
    files = {key:sha(read(root,key)) for key in FILES}
    results = []
    for i in range(6):
        name = f"trial-{i:02}/"
        rows = list(map(parse,read(root,name+"results.jsonl").splitlines()))
        trace = parse(read(root,name+"trace.json"))
        results.append(trial(plan,i,rows,trace,meta,tok))
    check(len({v for k,v in files.items() if k.endswith("/trace.json")})==6,"duplicated process trace")
    check(files=={key:sha(read(root,key)) for key in FILES},"inconsistent files")
    report = analyze(results)
    return emit(report),emit(dict(schema=1,pin=pin,files=files,report=sha(emit(report)),source=SOURCE))


def replay(root,stamp,tok):
    raw = read(root,"registry.json")
    check(sha(raw)==stamp,"registry changed")
    display,header = calculate(root,parse(raw)["pin"],tok)
    check(raw==header and read(root,"verified.json")==display,"report mismatch")
    paths = list(root.rglob("*"))
    check(not any(f.is_symlink() for f in paths) and
          {str(f.relative_to(root)) for f in paths if f.is_file()}==set(FILES+["verified.json","registry.json"]),
          "unexpected packet content")
    return parse(display)


def seal(root,out,pin,tok):
    check(not out.is_symlink() and not out.exists(),"choose a new output folder")
    out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        temp = Path(t)/"study"
        for key in FILES:
            dest = temp/key
            dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            dest.write_bytes(read(root,key))
        display,header = calculate(temp,pin,tok)
        (temp/"verified.json").write_bytes(display)
        (temp/"registry.json").write_bytes(header)
        replay(temp,sha(header),tok)
        temp.rename(out)
        return sha(header)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer",type=Path,required=True)
    actions = cli.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","replay"):
        p = actions.add_parser(name)
        p.add_argument("root",type=Path)
        if name in ("init","run"):
            p.add_argument("--binary",type=Path,required=True)
        if name=="run":
            p.add_argument("--fixtures",type=Path,required=True)
            p.add_argument("--index",type=int,choices=range(6),required=True)
        if name=="seal":
            p.add_argument("out",type=Path)
        if name in ("run","seal"):
            p.add_argument("--pin",required=True)
        if name=="replay":
            p.add_argument("--stamp",required=True)
    a = cli.parse_args()
    os.umask(0o077)
    tokenizer = S["work"]["tokenizer"](a.tokenizer)
    if a.action=="init":
        print(register(a.root,sha(a.binary.read_bytes()),tokenizer))
    elif a.action=="run":
        run(a.root,a.pin,a.fixtures,a.binary,a.index,tokenizer)
    elif a.action=="seal":
        print(seal(a.root,a.out,a.pin,tokenizer))
    else:
        print(json.dumps(replay(a.root,a.stamp,tokenizer),indent=2,allow_nan=False))

"""Pin, run one isolated process, or seal and replay a fixed two-policy comparison."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
PROBE = "e296c49ab4b8d55c87c5c725425e11ce916327bd"
NATIVE = "4ad4faaf3ff1448606e63bf5be5a7e734da42574dd17d952d04952124dbbe2e8"
GEN = "d61b79ea0ee1b012d146453beee65e29491257bb443b352dec13150652b9c319"
MANIFEST = "790c7ff616f1032342d85a3fffa095d039e9c1cee69eedd0c8128e84b2663e1c"
LIB = "3ea42a18cc250cf9a396252f80f3ee578cb031514a65a5f17ecd20787eaa83ea"
HOST = "87d3d0a252664efe1c6ed45997b1ea68cdb91efd86b0834f6c7be7a1d52caa83"
DEPS = [f"project/{s}" for s in ("support","workload","verify","report","chat","registration")]
LIVE = ["project/campaign","context_capacity","resident_memory","compare","weight_residency"]
AUDIT = "7f73ffd80d9904503f02fd14e36bc0d52ef51bcf3d8c1d2c6147ac5818c5990d"
if (HERE/"audit.py").is_symlink() or sha256((HERE/"audit.py").read_bytes()).hexdigest()!=AUDIT:
    raise SystemExit("Audit code changed")
A = runpy.run_path(str(HERE/"audit.py"))
digest,check,encode = (A[k] for k in ("digest","check","encode"))


def read(root,name,pin=None):
    p = root
    check(not p.is_symlink() and not Path(name).is_absolute(),"unsafe path")
    for part in Path(name).parts:
        p /= part
        check(part!=".." and not p.is_symlink(),"unsafe entry")
    check(p.is_file() and p.stat().st_size<16<<20,"bad input size or type")
    raw = p.read_bytes()
    check(pin is None or digest(raw)==pin,"changed input")
    return raw


def sources(repo,names,pin):
    hashes = {s+".py":digest(read(repo/"scripts",s+".py")) for s in names}
    check(digest(encode(hashes)[:-1])==pin,"dependency drift")


def native_sources(repo):
    dirs = ("Research/ProjectSession","Sources/OscillaEngine","Apps/BaselineBench/Sources/OscillaSessionKit")
    paths = ["scripts/project/build.sh"]+[str(p.relative_to(repo)) for d in dirs for p in (repo/d).rglob("*")
            if p.is_file() and p.suffix in {".h",".swift",".mm",".cpp",".metal"}]
    hashes = {p:digest(read(repo,p)) for p in paths}
    check(digest(encode(hashes)[:-1])==NATIVE,"different native sources")


def context(repo,tokenizer):
    repo = repo.resolve(strict=True)
    sources(repo,DEPS,LIB)
    generator = "Research/ProjectReady/ready.py"
    read(repo,generator,GEN)
    raw = read(repo,"Research/ProjectReady/manifest.json",MANIFEST)
    reg = runpy.run_path(str(repo/"scripts/project/registration.py"))
    work = reg["classic"]["work"]
    tok = work["tokenizer"](tokenizer)
    manifest,files = runpy.run_path(str(repo/generator))["generate"](repo,tok)
    check(raw==work["manifest_bytes"](manifest),"fixture regeneration failed")
    return reg,tok,manifest,dict(files,**{"manifest.json":raw})


def make_plan(reg,n,binary,files):
    check(type(n) is int and n in A["CAP"] and A["receipt"](binary),"invalid identity")
    identity = reg["registration"](binary)
    return dict(schema=1,n=n,source_base=BASE,probe_revision=PROBE,probe_sources_sha256=NATIVE,
                build_mode="ready",binary_sha256=binary,
                checkpoint_sha256=identity["checkpoint_sha256"],inputs_sha256=reg["INPUTS"],
                profile=identity["execution"],device=reg["classic"]["HOST"],
                scripts=dict(driver=digest(Path(__file__).read_bytes()),audit=AUDIT,generator=GEN,
                             replay_helpers=LIB,measurement_helpers=HOST),
                fixtures={k:digest(v) for k,v in files.items()},
                commands=[A["command"](n,i) for i in range(8)],
                actions=[A["expected"](n,i) for i in range(8)],
                page=16384,row_bytes=A["ROW"],limit_bytes=A["LIMIT"],chat_reserve_bytes=A["RESERVE"],
                max_tokens=64,clock="monotonic ns from spawn, action intervals only",
                sampling="footprint after 750 ms waits, AC, zero swapouts, timeout 640 s",
                pairs=[[4,5],[7,6]],independent_controls=4,
                scope="Synthetic foreground slot grant without prefix access. No timed queue wait. "
                      "Both policies release explicitly after an actual refusal at 32K. "
                      "Bypass permits just one compatible owner-approved replacement first.")


def load(root,pin,ctx):
    reg,_,_,files = ctx
    raw = read(root,"plan.json",pin)
    data = reg["parse"](raw)
    check(encode(make_plan(reg,data["n"],data["binary_sha256"],files))==raw,"unexpected registration")
    return data


def inspect(ctx,args):
    reg,_,_,files = ctx
    for name,raw in files.items():
        check(read(args.fixtures,name)==raw,"staged fixture mismatch")
    check(not args.binary.is_symlink() and os.access(args.binary,os.X_OK),"executable required")
    return reg["inspect"](args.model,args.binary)["binary_sha256"]


def register(ctx,args):
    sources(args.repo,LIVE,HOST)
    native_sources(args.probe_repo or args.repo.resolve().parent/"project-ready")
    raw = encode(make_plan(ctx[0],args.n,inspect(ctx,args),ctx[-1]))
    args.root.mkdir(mode=0o700,parents=True,exist_ok=True)
    check(not args.root.is_symlink() and not any(args.root.iterdir()),"new experiment root required")
    with (args.root/"plan.json").open("xb") as f:
        f.write(raw)
    return digest(raw)


def capture(driver,args,plan):
    """Launch just the registered command. Suppress private diagnostic text from the archive."""
    i = args.index
    spec = plan["commands"][i]
    env = {k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG","OS_LOCAL_M5_QUEUE") if k in os.environ}
    env.update(OS_CORE_QUEUE="1",OSCILLA_MODEL_DIR=str(args.model.resolve()),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    cmd = [args.binary.resolve(),args.fixtures.resolve(),str(plan["n"]),*spec]
    trace = dict(command=spec,binary_sha256=plan["binary_sha256"],power_start=driver.power(),
                 attempted=0,samples=[],missed=[])
    check(trace["power_start"]=="AC Power" and driver.platform()==plan["device"],"power or host")
    initial = driver.system_swaps()
    with tempfile.TemporaryFile() as stdout, (args.root/f"{i:02}.stderr").open("xb") as stderr:
        wall = time.time_ns()
        origin = time.monotonic_ns()
        with subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,env=env) as child:
            try:
                while child.poll() is None:
                    try:
                        child.wait(timeout=.75)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    check(time.monotonic_ns()-origin<=640_000_000_000 and driver.system_swaps()==initial,
                          "time or swap protection")
                    trace["attempted"] += 1
                    try:
                        obs = driver.observe(child.pid,origin*1e-9)
                        check("mapped file" in obs["rows"],"incomplete sample")
                        trace["samples"].append(obs)
                    except (subprocess.SubprocessError,OSError,ValueError,KeyError):
                        trace["missed"].append(round(time.monotonic()-origin*1e-9,6))
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
        elapsed = time.monotonic_ns()-origin
        ended = time.time_ns()
        check(child.returncode==0,"probe failed, see local stderr")
        trace["power_end"] = driver.power()
        final = driver.system_swaps()
        stdout.seek(0)
        lines = stdout.read(1<<20)
        check(len(lines)<1<<20 and lines.endswith(b"\n"),"probe output")
    trace.update(elapsed_s=elapsed*1e-9,wall_s=(ended-wall)*1e-9,swapouts=final-initial,
                 sampled_peak_bytes=max((driver.estimate(s)["estimated_resident_bytes"]
                                         for s in trace["samples"]),default=0))
    events = [driver.verify["parse"](line) for line in lines.splitlines()]
    for r in events:
        for key in A["CLOCKS"]:
            if r[key] is not None:
                check(type(r[key]) is int,"invalid action timestamp")
                r[key] -= origin
    return dict(pin=args.pin,index=i,started_ns=wall,ended_ns=ended,elapsed_ns=elapsed,
                swap_before=initial,swap_after=final,events=events,trace=trace)


def analyze(ctx,plan,pin,records):
    reg,tok,manifest,_ = ctx
    cases = {c["name"]:c for c in manifest["cases"] if c["size"]==plan["n"]}
    return A["report"](reg["classic"],tok,cases,plan,pin,records)


def records(root,reg,count):
    rows = []
    for i in range(count):
        raw = read(root,f"{i:02}.json")
        row = reg["parse"](raw)
        check(raw==encode(row),"invalid record encoding")
        rows.append(row)
    return rows


def run(ctx,args):
    check(os.getenv("OS_CORE_QUEUE")==os.getenv("OS_LOCAL_M5_QUEUE")=="1" and
          shutil.disk_usage(args.root).free>10<<30,
          "use the serial hardware queue with sufficient free storage")
    reg = ctx[0]
    root,i = args.root,args.index
    plan = load(root,args.pin,ctx)
    verify_inputs(root,i)
    past = records(root,reg,i)
    if past:
        analyze(ctx,plan,args.pin,past)
    sources(args.repo,LIVE,HOST)
    driver = reg["chat"]["load_driver"]()
    check(inspect(ctx,args)==plan["binary_sha256"],"runtime changed")
    # An exclusive marker prevents a failed invocation from being silently repeated.
    with (root/f"{i:02}.started").open("xb") as f:
        f.write((args.pin+"\n").encode())
    row = capture(driver,args,plan)
    check(inspect(ctx,args)==plan["binary_sha256"],"post-run drift")
    data = encode(row)
    with (root/f"{i:02}.json").open("xb") as f:
        f.write(data)
    result = analyze(ctx,plan,args.pin,past+[row])
    proc = result["runs"][-1]
    return dict(index=i,sha256=digest(data),sampled_peak_bytes=proc["sampled_peak_bytes"],
                missed=proc["missed_polls"],processed=proc["processed"],deferrals=proc["deferrals"],
                verified_processes=result["completed"])


def verify_inputs(root,count):
    names = {"plan.json"}|{f"{i:02}.{k}" for i in range(count) for k in ("started","stderr","json")}
    check({p.name for p in root.iterdir()}==names,"missing, duplicate or unregistered process")
    marker = (digest(read(root,"plan.json"))+"\n").encode()
    for i in range(count):
        check(read(root,f"{i:02}.started")==marker,"bad job marker")


def calculate(root,pin,ctx):
    plan = load(root,pin,ctx)
    items = records(root,ctx[0],8)
    report = analyze(ctx,plan,pin,items)
    check(report["complete"],"partial run")
    files = {f"{i:02}.json":digest(encode(row)) for i,row in enumerate(items)}
    return report,dict(schema=1,pin=pin,files=files,report_sha256=digest(encode(report)))


def replay(root,stamp,ctx):
    raw = read(root,"registry.json",stamp)
    info = ctx[0]["parse"](raw)
    result,index = calculate(root,info["pin"],ctx)
    check(raw==encode(index) and read(root,"verified.json")==encode(result),"changed result or receipt")
    check({p.name for p in root.iterdir()}==set(index["files"])|{"registry.json","verified.json","plan.json"},
          "unregistered export")
    return result


def seal(root,out,pin,ctx):
    check(not out.exists() and not out.is_symlink(),"new destination required")
    verify_inputs(root,8)
    result,index = calculate(root,pin,ctx)
    stamp = digest(encode(index))
    out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"evidence"
        dest.mkdir(mode=0o700)
        for name,h in dict(index["files"],**{"plan.json":pin}).items():
            (dest/name).write_bytes(read(root,name,h))
        (dest/"registry.json").write_bytes(encode(index))
        (dest/"verified.json").write_bytes(encode(result))
        replay(dest,stamp,ctx)
        dest.rename(out)
    return stamp


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for name in ("init","run","seal","replay"):
        p = commands.add_parser(name)
        p.add_argument("root",type=Path)
        p.add_argument("--repo",type=Path,default=ROOT)
        p.add_argument("--tokenizer",type=Path,required=True)
        if name in ("init","run"):
            for item in ("binary","fixtures","model"):
                p.add_argument("--"+item,type=Path,required=True)
        if name=="init":
            p.add_argument("--n",type=int,required=True,choices=tuple(A["CAP"]))
            p.add_argument("--probe-repo",type=Path)
        elif name=="replay":
            p.add_argument("--stamp",required=True)
        else:
            p.add_argument("--pin",required=True)
            if name=="run":
                p.add_argument("index",type=int,choices=range(8))
            else:
                p.add_argument("output",type=Path)
    args = parser.parse_args()
    ctx = context(args.repo,args.tokenizer)
    if args.action=="init":
        print(register(ctx,args))
    elif args.action=="run":
        print(json.dumps(run(ctx,args),sort_keys=True))
    elif args.action=="seal":
        print(seal(args.root,args.output,args.pin,ctx))
    else:
        print(json.dumps(replay(args.root,args.stamp,ctx),sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError,KeyError,TypeError,ValueError,IndexError,ArithmeticError,subprocess.SubprocessError) as exc:
        raise SystemExit("Ready check failed ("+type(exc).__name__+")") from None

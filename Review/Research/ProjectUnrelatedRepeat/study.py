"""Preregister four supervised c-screen rechecks. Replay needs only the sealed public parent."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"review.py"))
ROOT, require = R["ROOT"], R["require"]
ERRORS = {
    "prelaunch load", "time limit", "power or device", "swap protection", "swap activity",
    "native process", "checkpoint or fixture change", "sample gap", "residency", "memory coverage",
    "missing sample", "power or pressure", "interrupted", "unexpected diagnostic", "wrong response or state",
    "publication during denial or wrong release", "accounting or visibility", "quality or authority change",
    "missed first eligible layer or failed resumption", "completion acknowledgement", "verification"
}


def write(path, raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def link(p,pin,i,prior):
    return dict(pin=pin,index=i,command=p["commands"][i],previous=prior)


def collect(base, folder, pin):
    c = base["c"]
    read, encode, sha = (c[k] for k in ("read","encode","digest"))
    root = Path(folder)
    require(c["H"]["receipt"](pin) and not root.is_symlink() and root.is_dir(), "missing registration")
    files, names = {}, {p.name for p in root.iterdir()}
    def take(name):
        raw = read(root,name)
        obj = json.loads(raw)
        require(encode(obj) == raw, "noncanonical evidence")
        files[name] = sha(raw)
        return obj
    p = take("plan.json")
    require(files["plan.json"] == pin and encode(p) == encode(R["make_plan"](base,p["registered_ns"])),
            "registration changed")
    prior, rows, failure = pin, [], None
    for i in range(4):
        start, data, error = (f"{i:02}."+s for s in ("started","json","failed"))
        if start not in names:
            break
        marker = link(p,pin,i,prior)
        require(encode(take(start)) == encode(marker), "attempt order")
        if data not in names:
            # A killed supervisor cannot be silently retried.
            why = take(error)["reason"] if error in names else "interrupted"
            failure = dict(index=i,reason=why)
            require(why in ERRORS and (error not in names or
                    files[error] == sha(encode(dict(marker,reason=why)))), "invalid terminal reason")
            break
        rows.append(take(data))
        prior = files[data]
    require(set(files) == names, "foreign file, skipped slot or ambiguous outcome")
    report = R["audit"](base,p,pin,rows,failure)
    report["stamp"] = sha(encode(files))
    return p,rows,files,prior,report


def seal(base, folder, pin, out):
    root, out = Path(folder), Path(out)
    _,_,files,_,report = collect(base,root,pin)
    require(report["status"] != "partial" and root.resolve() not in out.resolve().parents,
            "terminal status and separate destination required")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name, pin_file in files.items():
        write(out/name,base["c"]["read"](root,name,pin_file))
    require(collect(base,out,pin)[-1] == report, "export drift")
    return report


def replay(folder, pin, stamp):
    report = collect(R["parent"](),folder,pin)[-1]
    require(report["status"] != "partial" and report["stamp"] == stamp, "incomplete or wrong seal")
    return report


def attest(base,args):
    require(all(os.getenv(k)=="1" for k in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER"))
            and shutil.disk_usage(args.root.parent).free > 10<<30, "exclusive AC queue and free space required")
    # Use an unmodified verifier instance for actual tokenizer, synthetic fixtures and lease inputs.
    live = R["source"]()["helpers"]()[0]
    live["trusted"](args.native)
    ctx = live["S"]["context"](ROOT,args.tokenizer)
    require(live["P"]["inspect"](ctx,args) == R["BINARY"], "checkpoint or fixture change")
    require(live["encode"](live["make_plan"](ctx,32704,"screen",R["BINARY"])) ==
            live["encode"](base["plan"]), "parent inputs no longer match")
    return live,ctx


def capture(base, live, ctx, args, plan):
    """Rebind only the process guards. Preserve the original pipe, ACK and callback behavior."""
    d = ctx[0]["chat"]["load_driver"]()
    load = d.capacity["compare"]["pre_run_load"]()
    R["check_load"](load)
    readings = []

    def swaps():
        # Same vm_stat observation the frozen collector uses for swap protection.
        x = d.capacity["sample"](plan["device"]["ram"],time.monotonic())
        x.pop("seconds")
        x["power"] = d.power()
        require(x["power"] == "AC Power", "power or pressure")
        readings.append(x)
        return x["swapouts_pages"]

    previous = 0

    def observe(pid,start):
        nonlocal previous
        # RuntimeError escapes the legacy receiver's recoverable-miss path.
        try:
            sample = d.observe(pid,start)
            high = base["classic"]["estimate"](sample)
        except (ValueError,KeyError,OSError,subprocess.SubprocessError) as e:
            raise RuntimeError("missing sample") from e
        if high >= R["CAP"]:
            raise RuntimeError("residency")
        if sample["seconds"] - previous > 1.5:
            raise RuntimeError("sample gap")
        previous = sample["seconds"]
        return sample

    def popen(command,**kw):
        kw["env"]["OS_REQUIRE_POWER"] = "1"
        return subprocess.Popen(command,**kw)

    monitor = SimpleNamespace(**dict(vars(d),observe=observe,system_swaps=swaps))
    local = (dict(ctx[0],chat=dict(ctx[0]["chat"],load_driver=lambda:monitor)),*ctx[1:])
    fn = live["capture"]
    proxy = SimpleNamespace(Popen=popen,PIPE=subprocess.PIPE)
    run = FunctionType(fn.__code__, dict(fn.__globals__,subprocess=proxy))
    with TemporaryDirectory(dir=args.root.parent) as tmp:
        opts = Namespace(**dict(vars(args),root=Path(tmp)))
        row = run(local,opts,plan)
        require((opts.root/f"{args.index:02}.stderr").stat().st_size == 0, "unexpected diagnostic")
    return dict(row,load=load,vm=readings)


def step(base, args):
    root,i,pin = args.root,args.index,args.pin
    p, rows, _, prior, result = collect(base,root,pin)
    require(result["status"]=="partial" and i == len(rows) and 0<=i<4, "wrong or spent index")
    live, ctx = attest(base,args)
    encode = live["encode"]
    marker = link(p,pin,i,prior)
    write(root/f"{i:02}.started",encode(marker))
    try:
        phase = "native process"
        row = capture(base,live,ctx,args,p)
        phase = "checkpoint or fixture change"
        require(live["P"]["inspect"](ctx,args) == R["BINARY"],phase)
        live["trusted"](args.native)
        phase = "verification"
        for event in row["events"]:
            ref,score = base["refs"][event["case"],False]
            case = base["data"][event["case"]]
            require(encode(event["ids"])==encode(ref["ids"]) and event["cache_sha256"]==ref["cache_sha256"]
                    and live["S"]["answer"](ctx,case,event["ids"],False) == score, "wrong response or state")
        R["audit"](base,p,pin,rows+[row])
    except BaseException as exc:
        reason = str(exc) if str(exc) in ERRORS else phase
        if isinstance(exc, KeyboardInterrupt):
            reason = "interrupted"
        write(root/f"{i:02}.failed",encode(dict(marker,reason=reason)))
        raise SystemExit(f"stopped {i:02} ({reason})") from None
    write(root/f"{i:02}.json",encode(row))
    return collect(base,root,pin)[-1]


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for action in ("init","run","partial","seal","replay"):
        sub = commands.add_parser(action)
        sub.add_argument("root",type=Path)
        if action in ("init","run"):
            for opt in ("tokenizer","model","fixtures","binary"):
                sub.add_argument("--"+opt,type=Path,required=True)
            sub.add_argument("--native",type=Path,default=ROOT.parent/"project-combined")
        if action != "init":
            sub.add_argument("--pin",required=True)
        if action == "run":
            sub.add_argument("--index",type=int,required=True,choices=range(4))
        if action == "seal":
            sub.add_argument("out",type=Path)
        if action == "replay":
            sub.add_argument("--stamp",required=True)
    a = parser.parse_args()
    os.umask(0o077)
    if a.action == "replay":
        result = replay(a.root,a.pin,a.stamp)
    else:
        base = R["parent"]()
        if a.action == "init":
            live,_ = attest(base,a)
            raw = live["encode"](R["make_plan"](base,time.time_ns()))
            a.root.mkdir(mode=0o700,parents=True,exist_ok=False)
            write(a.root/"plan.json",raw)
            print(live["digest"](raw))
            return
        if a.action == "run":
            def interrupt(*_):
                raise KeyboardInterrupt()
            signal.signal(signal.SIGTERM, interrupt)
            result = step(base,a)
        elif a.action == "seal":
            result = seal(base,a.root,a.pin,a.out)
        else:
            result = collect(base,a.root,a.pin)[-1]
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__ == "__main__":
    main()

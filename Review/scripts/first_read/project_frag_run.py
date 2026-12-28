"""Whole-request comparison, allowed only for passing synthetic lengths.

From the private pbench directory, use a fresh output directory per length.
    python3 -I -B -S "$SRC/project_frag_run.py" OUT --init --length N \
      --screen SCREEN --screen-pin REGISTRATION --screen-evidence EVIDENCE
    "$PY" -I -B "$SRC/project_frag_run.py" OUT --pin PIN --index I
    python3 -I -B -S "$SRC/project_frag_run.py" OUT --pin PIN

One process per index under the serial queue, in order 0..11 at 8192,
0..8 at 32704. CPU replay reads only the source and sanitized records.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType


HERE = Path(__file__).resolve().parent
probe = runpy.run_path(str(HERE/"project_frag_probe.py"))
stage = probe["stage"]
check, digest, encode, parse = (probe[k] for k in ("check","digest","encode","parse"))
PARENT = "bc09d87f0f6fd1a6be1bd1b7079be60c74c2f2acd5fc533ed01e49b8db38a918"
check(digest(HERE/"project_residual_run.py")==PARENT,"changed paired runner")
paired = runpy.run_path(str(HERE/"project_residual_run.py"))
v = paired["v"]


def gate(screen,n,pin,evidence):
    check(probe["valid"](pin) and probe["valid"](evidence),"both synthetic pins required")
    report = probe["replay"](screen,pin,evidence)
    summary = report["lengths"][str(n)]
    check(summary["advance"],"this length failed the paired synthetic gate")
    bench = parse(v["pinned"](screen/"records/plan.json",pin))["bench"]
    return dict(pin=pin,evidence=evidence,bench=bench,summary=summary)


def layout(n,binary,diagnostic,screen):
    data = paired["layout"](n,binary,diagnostic)
    check(screen["bench"] not in {s["binary"] for s in data["builds"].values()},
          "reused microbenchmark binary")
    for key in ("candidate","audit-candidate","audit-fallback"):
        data["builds"][key]["build"] = stage["BUILD"]+("" if key=="candidate" else "diag")
    data["scripts"].update({k:digest(HERE/k) for k in (
        "project_frag_run.py","project_frag_probe.py","project_frag_stage.py","project_residual_stage.py",
        "schedule_stage.py")})
    return dict(data,stage=probe["RECEIPT"],screen=screen)


def binaries(root,n,screen):
    check(sha256(probe["inputs"](root)).hexdigest()==screen["pin"],"changed stage, objects or probe")
    pair = tuple(digest(root/(stage["BUILD"]+s)/"oscilla") for s in ("","diag"))
    specs = layout(n,*pair,screen)["builds"]
    check(all(digest(root/spec["build"]/"oscilla")==spec["binary"] for spec in specs.values()),
          "control changed")
    return pair


def register(out,n,screen,pin,evidence):
    meta = gate(screen,n,pin,evidence)
    data = layout(n,*binaries(Path.cwd(),n,meta),meta)
    out.mkdir(mode=0o700,parents=True)
    (out/"private").mkdir(mode=0o700)
    folder = out/"records"
    dest = folder/"screen/records"
    dest.mkdir(mode=0o700,parents=True)
    for k in ("plan.json","samples.jsonl","clock.json"):
        (dest/k).write_bytes((screen/"records"/k).read_bytes())
    check(meta==gate(folder/"screen",n,pin,evidence),"screen changed during copy")
    (folder/"plan.json").write_bytes(encode(data))
    print(digest(folder/"plan.json"))


def read(folder,pin):
    raw = v["pinned"](folder/"plan.json",pin)
    data = parse(raw)
    n,builds,ref = data["n"],data["builds"],data["screen"]
    screen = gate(folder/"screen",n,ref["pin"],ref["evidence"])
    check(raw==encode(layout(n,builds["candidate"]["binary"],builds["audit-candidate"]["binary"],screen)),
          "invalid paired plan")
    return data


def marker(n,role,controls):
    if role=="candidate":
        return paired["marker"](n,"bridge",controls)+["fragments",str(39*(4 if n==8192 else 16)),"39"]
    return paired["marker"](n,role,controls)


def ac_clock(phase):
    stamp = paired["run"]["clock"](phase)
    check(stamp[phase+"_power"]=="AC Power","AC required")
    return stamp


def bind(name,**dependencies):
    # Reuse the pinned timing, archive and strict verifier with a private
    # namespace. No existing runner, control, schedule or marker is modified.
    f = paired[name]
    return FunctionType(f.__code__,dict(f.__globals__,**dependencies))


compare = bind("compare",marker=marker)


def trial(out,pin,index):
    data = read(out/"records",pin)
    n,screen = data["n"],data["screen"]
    run = dict(paired["run"],clock=ac_clock)
    launch = bind("trial",read=read,compare=compare,run=run,
                  plan=lambda root: binaries(root,n,screen),
                  layout=lambda length,b,d: layout(length,b,d,screen))
    launch(out,pin,index)


def verify(folder,pin):
    data = read(folder,pin)
    result = bind("verify",read=read,compare=compare)(folder,pin)
    check(result["power"]=="AC Power","AC required")
    return dict(result,screen=data["screen"],
                scope="Two fresh tasks per arm in reverse order. The resident-fused parent isolates "
                      "the fragment handoff at both lengths. The installed 8K comparison also changes "
                      "fusion and history. Dictionary audits cover exact cache and unset-mode fallback.")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--length",type=int,choices=(8192,32704))
    p.add_argument("--screen",type=Path)
    p.add_argument("--screen-pin")
    p.add_argument("--screen-evidence")
    p.add_argument("--init",action="store_true")
    p.add_argument("--pin")
    p.add_argument("--index",type=int)
    args = p.parse_args()
    registration = (args.length,args.screen,args.screen_pin,args.screen_evidence)
    if args.init and all(registration) and not args.pin and args.index is None:
        register(args.out.resolve(),*registration)
    elif not args.init and args.pin and not any(registration):
        if args.index is None:
            print(json.dumps(verify(args.out/"records",args.pin),indent=2,allow_nan=False))
        else:
            trial(args.out.resolve(),args.pin,args.index)
    else:
        p.error("use --init with all screen pins and length, or --pin PIN [--index I]")

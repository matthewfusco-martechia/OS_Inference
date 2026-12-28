"""Repeat the pool measurement with GPU completion in both arms.

Keep the first verifier and its registrar immutable. Reuse their collection,
output, allocation, timing and acceptance checks with a separate plan.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = "fe72e80f8cc729ff461f8a19e8a30a7f4d37631f"
VERIFIER = "d05ec034117fc1b0d4d33fcbe41b9d012677a216c348b973969a934149749d7e"
DELTA = "341aca81c3d3f598718f40a4ba7c1890e604358ec55d21beab59c48c62a5c402"
CAPTURE = "2f535c3e5e59d876413ec7d0e05a9afc33e093823e0f922f77e4a77595a8f9fa"
READER = "ecce0aef9ae8e938943cbe4b497c53dc02bb91ed5880a9c2d5de68262e897469"
base = HERE/"reclaim.py"
if base.is_symlink() or hashlib.sha256(base.read_bytes()).hexdigest()!=VERIFIER:
    raise SystemExit("Changed first-study verifier")
V = runpy.run_path(str(base))
R = V["R"]
check,encode,pretty,digest,read = (V[k] for k in ("check","encode","pretty","digest","read"))


def plan(lib,n,binary):
    read(HERE,"fence.diff",DELTA)
    read(ROOT,"scripts/project/reclaim_capture.py",CAPTURE)
    spec,raw = R["plan"](lib,n,binary)
    # Preserve both the arm order and all of the original criteria.
    spec.update(schema=2,source=REVISION,reader_sha256=READER,delta_sha256=DELTA,
                original_source=spec["source"],original_verifier=VERIFIER,
                fence_protocol=digest(Path(__file__).read_bytes()),capture_sha256=CAPTURE,
                measurement="GPU stream synchronized directly before the partial tail and "
                            "at its first evaluated boundary for both modes.",
                proceed="All trial criteria, stable active counters and expected cache counters. "
                        "A second failure pauses this approach. Keep previous results.")
    return spec,raw


def register(dest,n,binary,sidecar):
    spec,raw = plan(R["helpers"](ROOT),n,binary)
    check(sidecar.read_bytes()==raw,"wrong sidecar")
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    (dest/"registration.json").write_bytes(raw)
    (dest/"plan.json").write_bytes(encode(spec))
    return dict(pin=digest(encode(spec)),ceiling_pin=spec["phases"]["ceiling"],
                sidecar_sha256=digest(raw),runs=spec["runs"])


def load(root,pin,lib):
    raw = read(root,"plan.json",pin)
    p = lib["parse"](raw)
    spec,sidecar = plan(lib,p["n"],p["binary_sha256"])
    check(raw==encode(spec) and read(root,"registration.json")==sidecar,"wrong protocol or sidecar")
    return spec


def calculate(root,pin,tokenizer):
    lib = R["helpers"](ROOT)
    spec = load(root,pin,lib)
    files = V["expected_files"](lib,spec)
    hashes = V["file_hashes"](root,files)
    data = lib["parse"](read(root,"snapshots.json"))
    out = V["evaluate"](root,ROOT,lib,spec,tokenizer,data)
    check(hashes==V["file_hashes"](root,files),"trial changed")
    return out,dict(schema=2,pin=pin,source=REVISION,files=hashes,report_sha256=digest(pretty(out)))


def replay(root,stamp,tokenizer):
    body = read(root,"registry.json",stamp)
    pin = R["helpers"](ROOT)["parse"](body)["pin"]
    out,registry = calculate(root,pin,tokenizer)
    check(body==pretty(registry) and read(root,"verified.json")==pretty(out),"changed report")
    contents = set()
    for path in root.rglob("*"):
        check(not path.is_symlink(),"linked entry")
        if not path.is_dir():
            contents.add(str(path.relative_to(root)))
    check(contents==set(registry["files"])|{"verified.json","registry.json"},"unexpected files")
    return out


def seal(source,out,pin,tokenizer):
    check(not out.exists() and not out.is_symlink(),"choose an unused destination")
    lib = R["helpers"](ROOT)
    spec = load(source,pin,lib)
    snapshots = V["collect"](source,lib,spec)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"fenced"
        for name in V["expected_files"](lib,spec):
            dest = folder/name
            dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            dest.write_bytes(encode(snapshots) if name=="snapshots.json" else read(source,name))
        report,registry = calculate(folder,pin,tokenizer)
        stamp = digest(pretty(registry))
        (folder/"verified.json").write_bytes(pretty(report))
        (folder/"registry.json").write_bytes(pretty(registry))
        replay(folder,stamp,tokenizer)
        folder.rename(out)
    return stamp


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action",required=True)
    init = actions.add_parser("init")
    init.add_argument("root",type=Path)
    init.add_argument("--n",type=int,choices=tuple(R["OLD"]),required=True)
    init.add_argument("--binary-sha256",required=True)
    init.add_argument("--sidecar",type=Path,required=True)
    for name in ("seal","replay"):
        sub = actions.add_parser(name)
        sub.add_argument("root",type=Path)
        sub.add_argument("--tokenizer",type=Path,required=True)
        if name=="seal":
            sub.add_argument("out",type=Path)
            sub.add_argument("--pin",required=True)
        else:
            sub.add_argument("--stamp",required=True)
    args = cli.parse_args()
    os.umask(0o077)
    if args.action=="init":
        print(json.dumps(register(args.root,args.n,args.binary_sha256,args.sidecar)))
    elif args.action=="seal":
        print(seal(args.root,args.out,args.pin,args.tokenizer))
    else:
        print(json.dumps(replay(args.root,args.stamp,args.tokenizer),indent=2,allow_nan=False))

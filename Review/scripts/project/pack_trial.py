"""Export only registered synthetic results and verify them by independent replay.

Keep this tool separate from the original campaign's evidence.py. Private
stderr, credentials, key-value cache bytes, source weights, executables, and
unrecognized paths never enter the package. Files are bound to a local
revision identifier, a preregistration and a digest of all measured inputs.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import tempfile

here = Path(__file__).resolve().parent
base = runpy.run_path(str(here/"evidence.py"))
check,parse,encode,compact = (base[k] for k in ("check","parse","encode","compact"))
work = base["classic"]["work"]
SCRIPTS = {"scaling":"scale", "restart":"hash_study", "layers":"layer_chat","arrivals":"arrivals",
           "boundary":"boundary_run","interruption":"decode_chat","ceiling":"ceiling"}
IDENT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def read(root,rel):
    path = Path(rel)
    check(not path.is_absolute() and not any(v in ("",".","..") for v in path.parts),"unsafe path")
    cursor = root
    for token in path.parts:
        cursor = cursor/token
        check(not cursor.is_symlink(),"symbolic link")
    check(cursor.is_file() and cursor.stat().st_size<(16<<20), "invalid result file")
    raw = cursor.read_bytes()
    check(not re.search(rb"/(?:Users|home|private|var)/|-----BEGIN |(?:AKIA|ASIA)[A-Z0-9]{16}|@oscilla\.",raw),
          "unexpected path or credential")
    return raw


def allow(kind,names):
    out = set()
    if kind=="ceiling":
        check(names in (["8192"],["32704"]),"wrong ceiling workload")
        for suffix,count in (("controls",4),("edits",5),("ceiling",1)):
            phase = names[0]+"-"+suffix
            out |= {phase+"/plan.json",phase+"/results.jsonl"}
            out |= {f"{phase}/{phase}-{i:02}.trace.json" for i in range(count)}
        return out
    if kind=="interruption":
        check(names==["8192-decode"],"wrong interruption workload")
        return {"8192-decode/plan.json","8192-decode/results.jsonl"}|{
            f"8192-decode/8192-decode-{i:02}.trace.json" for i in range(9)}
    if kind in ("scaling","restart","boundary"):
        out.add("plan.json")
        if kind=="scaling":
            for i in range(13 if names==["first"] else 12):
                for key in ("trace.json","results.jsonl"):
                    out.add(f"trial-{i:02}/{key}")
        elif kind=="boundary":
            for stage,count in (("controls",3),("loaded",2),("disk",4)):
                out.add(stage+"/results.jsonl")
                for i in range(count):
                    out.add(f"{stage}/{stage}-{i:02}.trace.json")
        else:
            for writer in ("serial","parallel"):
                out.add(writer+"/results.jsonl")
                for i in range(10):
                    out.add(f"{writer}/{writer}-{i:02}.trace.json")
    else:
        for name in ["8192-controls",*names]:
            check(re.fullmatch(r"8192-(controls|layer-(forward|reverse)|screen-[0-5]|(one|two)-[0-9])",name),
                  "phase outside selection")
            count = 4 if name=="8192-controls" or name.startswith("8192-layer-") else (
                5 if name.startswith("8192-screen-") else 21)
            out |= {name+"/plan.json",name+"/results.jsonl"}
            for i in range(count):
                out.add(f"{name}/{name}-{i:02}.trace.json")
    return out


def replay(kind,root,names,tokenizer,pin):
    api = runpy.run_path(str(here/(SCRIPTS[kind]+".py")))
    check(len(names)==len(set(names)) and all(type(n) is str for n in names),"duplicate phase")
    paths = allow(kind,names)
    for name in paths:
        raw = read(root,name)
        if name.endswith("trace.json"):
            check(set(parse(raw))==base["TRACE"],"unexpected monitor keys")
    if kind=="ceiling":
        data = api["replay"](root,int(names[0]),pin,tokenizer)
    elif kind=="interruption":
        plan = read(root,"8192-decode/plan.json")
        check(sha256(plan).hexdigest()==pin,"wrong interruption plan")
        data = api["replay"](root/"8192-decode",parse(plan)["binary_sha256"],tokenizer)
    elif kind in ("scaling","restart","boundary"):
        check(type(pin) is str and DIGEST.fullmatch(pin),"pre-registration digest required")
        data = api["replay"](root,pin,work["tokenizer"](tokenizer))
        if kind=="scaling":
            check(names==[data["wave"]],"one wave required")
        elif kind=="boundary":
            check(names==[str(data["prefix"])],"wrong completed prefix")
        else:
            check(names==[str(data["size"])],"incorrect length")
    else:
        check(pin is None and names,"expected a list of phases")
        data = api["replay"](root/"8192-controls",[root/n for n in names],tokenizer)
        check(not data.get("orders_pending") and not data.get("pending"),"partial study")
    check(not data["release_qualified"] and set(data["files"])==paths,"unknown files or inflated claim")
    for name,digest in data["files"].items():
        check(sha256(read(root,name)).hexdigest()==digest,"evidence changed while replaying")
    return data


def freeze(kind,source,out,rev,names,tokenizer,pin=None):
    check(kind in SCRIPTS and IDENT.fullmatch(rev) and not out.exists(),"choose a new package and a pinned revision")
    names = sorted(names)
    data = replay(kind,source,names,tokenizer,pin)
    index = encode(dict(schema=1,kind=kind,source_revision=rev,selection=names,plan_sha256=pin,
                        input_sha256=data["evidence_sha256"],report_sha256=sha256(encode(data)).hexdigest()))
    stamp = sha256(index).hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/"safe"
        folder.mkdir(mode=0o700)
        for name in data["files"]:
            dest = folder/name
            dest.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            dest.write_bytes(read(source,name))
        (folder/"verified.json").write_bytes(encode(data))
        (folder/"registry.json").write_bytes(index)
        verify(folder,stamp,tokenizer)
        folder.rename(out)
    return stamp


def verify(folder,stamp,tokenizer):
    raw = read(folder,"registry.json")
    check(sha256(raw).hexdigest()==stamp,"wrong package")
    info = parse(raw)
    check(info["schema"]==1 and IDENT.fullmatch(info["source_revision"]),"wrong provenance")
    data = replay(info["kind"],folder,info["selection"],tokenizer,info["plan_sha256"])
    check(data["evidence_sha256"]==info["input_sha256"] and encode(data)==read(folder,"verified.json")
          and sha256(encode(data)).hexdigest()==info["report_sha256"],"summary changed")
    contents = set()
    for f in folder.rglob("*"):
        check(not f.is_symlink(),"unexpected symlink")
        if not f.is_dir():
            contents.add(str(f.relative_to(folder)))
    check(contents==set(data["files"])|{"registry.json","verified.json"},"unexpected record")
    return data


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    s = p.add_subparsers(dest="action",required=True)
    save = s.add_parser("seal")
    save.add_argument("kind",choices=sorted(SCRIPTS))
    save.add_argument("source",type=Path)
    save.add_argument("out",type=Path)
    save.add_argument("--revision",required=True)
    save.add_argument("--phases",nargs="+",required=True)
    save.add_argument("--plan")
    test = s.add_parser("verify")
    test.add_argument("folder",type=Path)
    test.add_argument("--pin",required=True)
    a = p.parse_args()
    os.umask(0o077)
    if a.action=="seal":
        print(freeze(a.kind,a.source,a.out,a.revision,a.phases,a.tokenizer,a.plan))
    else:
        info = verify(a.folder,a.pin,a.tokenizer)
        print(info["evidence_sha256"],info["matched_ids"],"matched IDs")

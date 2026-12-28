"""Seal diagnostic pairs independently of model execution.

Only the enumerated synthetic inputs or outputs, numeric captures, fixed
driver reports and their digests can enter a diagnostic package. Keep
private stderr, personal data, model assets and project state outside it.
The printed registry digest is an integrity check against a trusted copy.
"""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import runpy
import tempfile

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def lib(name):
    return runpy.run_path(str(HERE/(name+".py")))


check, parse, encode = [lib("evidence")[k] for k in ("check","parse","encode")]
KINDS = ("wording","precision","heldout","aligned")
PINS = dict(wording="55d43bbdc24b4a87d0fb5c65ab2aedc1e1d7073ae9f669f9bdab420123cf40b6",
            precision="3ae770d31b941c01ff88f3f63a9db79aebfaf8125139ad8860e4f1d204326631")
IDENT = re.compile("[0-9a-f]{40}")
STAMP = re.compile("[0-9a-f]{64}")
RESULT = set(("decode_tps dense_prefill engine first_text_s grouped_prefill kv_allocated_bytes kv_bits "
              "overlapped_attention phys_footprint_peak_bytes prefill prefill_step prompt_ids resident_bytes "
              "reused_tokens split_prefill split_projections text token_ids ttft_s").split())


def digest(raw):
    return sha256(raw).hexdigest()


def raw(root,name):
    path = root/name
    check(not root.is_symlink() and not path.parent.is_symlink() and not path.is_symlink()
          and path.is_file() and 0<path.stat().st_size<16<<20,"invalid diagnostic source")
    data = path.read_bytes()
    check(not re.search(rb"/(?:Users|private|var|home)/|@oscilla\.|-----BEGIN |(?:AKIA|ASIA)[A-Z0-9]{16}",data),
          "unsafe record")
    return data


def sources(kind):
    if kind=="wording":
        return {"manifest.json","registration.json"}|{f"{i:02}.{k}.json" for i in range(8)
                                                       for k in ("result","ids","capture")}
    if kind=="precision":
        return {"records/plan.json"}|{f"records/{i:02}.{k}.json" for i in range(16)
                                      for k in ("result","trace")}
    if kind=="heldout":
        return {"stock.jsonl","candidate.jsonl"}
    check(kind=="aligned","unknown diagnostic kind")
    return {"report.json","streams.jsonl"}


def swift_value(value):
    # Preserve the original formatting of floating point counters elsewhere.
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("/","\\/").encode()


def rewrite_record(data,fields_in,fields_out):
    check(set(parse(data))==RESULT and set(fields_in)==set(fields_out)=={"prompt_ids","text"},
          "unexpected precision row")
    for k,value in fields_in.items():
        label = swift_value(k)+b":"
        source = label+swift_value(value)
        check(data.count(source)==1,"missing or duplicate CLI field")
        data = data.replace(source,label+swift_value(fields_out[k]))
    return data


def hide_prompt(data):
    row = parse(data)
    return rewrite_record(data,{k:row[k] for k in ("prompt_ids","text")},dict(prompt_ids=None,text=None))


def reconstruct(data,prompt,tok,expected):
    row = parse(data)
    check(row["text"] is None and row["prompt_ids"] is None and
          lib("kv_quality")["valid_ids"](row["token_ids"],64),"unexpected payload")
    payload = dict(prompt_ids=prompt,text=tok.decode(row["token_ids"]))
    full = rewrite_record(data,dict(prompt_ids=None,text=None),payload)
    check(digest(full)==expected,"reconstructed byte digest")
    return full


def precision_replay(root,pin,tok):
    # Recreate only in a temporary folder. The unchanged verifier checks the
    # original result bytes, device and chained trace for each request.
    study = lib("kv_quality")
    jobs = study["registered"](root/"records",pin)
    stimuli = study["prompts"](tok)
    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        records = temp/"records"
        records.mkdir(mode=0o700)
        (records/"plan.json").write_bytes(raw(root,"records/plan.json"))
        for job in jobs:
            name = f'{job["index"]:02}'
            trace = raw(root,f"records/{name}.trace.json")
            kept = raw(root,f"records/{name}.result.json")
            prompt = parse(stimuli[job["command"][1]])
            full = reconstruct(kept,prompt,tok,parse(trace)["result_sha256"])
            (records/f"{name}.result.json").write_bytes(full)
            (records/f"{name}.trace.json").write_bytes(trace)
        return study["replay"](temp,pin,tok)


def replay(root,kind,tokenizer,pins,revision=None):
    check(type(pins) is dict and all(type(v) is str and STAMP.fullmatch(v) for v in pins.values()),
          "malformed input digests")
    if kind in PINS:
        check(pins==dict(plan=PINS[kind]),"wrong pre-registration")
        tok = lib("evidence")["classic"]["work"]["tokenizer"](tokenizer)
        if kind=="precision":
            return precision_replay(root,pins["plan"],tok)
        for i in range(8):
            row = parse(raw(root,f"{i:02}.result.json"))
            check(set(row)==RESULT and tok.decode(row["token_ids"])==row["text"],"unexpected output payload")
        api = lib("quality_run")
        registered = raw(root,"registration.json")
        plan = api["plan"]()
        check(digest(registered)==pins["plan"] and api["encode"](plan)==registered,"stale runner")
        for i in plan["jobs"]:
            api["check_row"](parse(raw(root,f"{i:02}.capture.json")),i,root,plan)
        return dict(registration=pins["plan"],**api["study"]["score"](root,tok))
    if kind=="heldout":
        check(set(pins)=={"stock","candidate","executable"},"missing arm")
        return lib("heldout")["replay"](root/"stock.jsonl",pins["stock"],tokenizer,root/"candidate.jsonl",
                                        pins["candidate"],pins["executable"])
    check(kind=="aligned" and set(pins)=={"report","streams"},"missing comparison")
    check(digest(raw(root,"report.json"))==pins["report"] and digest(raw(root,"streams.jsonl"))==pins["streams"],
          "comparison changed")
    # The base command omits development-only fields. Keep both schemas strict
    # and ensure the public verifier matches the exact revision being reviewed.
    script = "milestone"
    if revision=="888664cc3d97e8681d0f29c0c21ce7994b4ffa1b":
        folder = HERE.parents[1]/"Research/ProjectStockMac"
        for name,pin in (("milestone.py","86c2d64024cc37b49604a36416021443330d952590c29fdf28a12a93e6ff9afe"),
                         ("milestone_capture.py","c7678bd8dafaeee77874e4a98febde3c3e658f25432a96aac6c763aa0b975902")):
            check(digest(raw(folder,name))==pin,"standard command verifier changed")
        script = "../../Research/ProjectStockMac/milestone"
    return lib(script)["replay"](root/"report.json",root/"streams.jsonl",tokenizer)


def registry(root,kind,tokenizer,revision,pins):
    check(kind in KINDS and type(revision) is str and IDENT.fullmatch(revision),"invalid source revision")
    files = {name:digest(raw(root,name)) for name in sorted(sources(kind))}
    result = replay(root,kind,tokenizer,pins,revision)
    return dict(schema=1,study=kind,source_revision=revision,pins=pins,files=files,
                review_sha256=digest(encode(result)),release_qualified=False),result


def verify(root,tokenizer,pin):
    data = raw(root,"study.json")
    check(digest(data)==pin,"changed study")
    header = parse(data)
    rebuilt,result = registry(root,header["study"],tokenizer,header["source_revision"],header["pins"])
    check(encode(rebuilt)==data and encode(result)==raw(root,"verified.json"),"summary mismatch")
    files = set()
    for p in root.rglob("*"):
        check(not p.is_symlink(),"unexpected link")
        if not p.is_dir():
            files.add(str(p.relative_to(root)))
    check(files==set(header["files"])|{"study.json","verified.json"},"unexpected study file")
    return result


def seal(source,out,kind,tokenizer,revision):
    check(not out.exists() and not out.is_symlink() and out.parent.is_dir(),"choose a new output")
    if kind in PINS:
        pins = dict(plan=PINS[kind])
    elif kind=="heldout":
        pins = {name:raw(source,name+".pin").decode("ascii").strip() for name in ("stock","candidate")}
        pins["executable"] = raw(source,"new.sha").decode("ascii").strip()
    else:
        pins = {k:digest(raw(source,k+ext)) for k,ext in (("report",".json"),("streams",".jsonl"))}
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)/"bundle"
        root.mkdir(mode=0o700)
        for name in sources(kind):
            to = root/name
            to.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            data = raw(source,name)
            if kind=="precision" and name.endswith(".result.json"):
                data = hide_prompt(data)
            to.write_bytes(data)
        header,result = registry(root,kind,tokenizer,revision,pins)
        (root/"study.json").write_bytes(encode(header))
        (root/"verified.json").write_bytes(encode(result))
        pin = digest(encode(header))
        verify(root,tokenizer,pin)
        root.rename(out)
    return pin


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    sub = p.add_subparsers(dest="mode",required=True)
    a = sub.add_parser("seal")
    a.add_argument("kind",choices=KINDS)
    a.add_argument("source",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--revision",required=True)
    b = sub.add_parser("verify")
    b.add_argument("output",type=Path)
    b.add_argument("--pin",required=True)
    os.umask(0o077)
    opts = p.parse_args()
    if opts.mode=="seal":
        print(seal(opts.source,opts.output,opts.kind,opts.tokenizer,opts.revision))
    else:
        v = verify(opts.output,opts.tokenizer,opts.pin)
        print(digest(encode(v)))

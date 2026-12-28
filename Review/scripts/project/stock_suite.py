"""Capture and replay the strict build checks without saving local paths.

Retain the two directly generated 4B token arrays. The quick C++ summaries
only expose the comparison digest. Preserve skipped cases in the first pass.
The opt-in diagnostics are evidence about experimental variants, not gates
that all experimental variants produce identical arithmetic.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

milestone = runpy.run_path(str(Path(__file__).with_name("milestone.py")))
fields, check, parse, fp = (milestone[s] for s in ("fields","check","parse","fingerprint"))
revision = "f7184693987515412daf57f0fc2f4e2066a57524"
gates = ("build","unit-tests","build-bench","build-oscilla","same-as-mlx","cpp-4b","cpp-14b")
counts = dict(OscillaSDKTests=4,OscillaRuntimeTests=43,OscillaEngineTests=6,OscillaKernelsTests=91)
launch = "OscillaKernelsTests"
pattern = re.compile(r"Test Case '-\[(Oscilla\w+Tests)\.(\w+ \w+)\]' (passed|failed|skipped) \(([\d.]+) seconds?\)")
tile = re.compile(r"\[EXP-0037 K2 lab\] lab ([\w -]+): (\d+)/(\d+) tiles bit-identical")
keys = ["api","mlx_swift_lm_commit","prefill_step","prompt_len","gen_len","token_ids"]


def encoded(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def tests(raw):
    out = {}
    for group,name,status,seconds in pattern.findall(raw):
        suite = out.setdefault(group,{})
        check(name not in suite, "duplicate test")
        suite[name] = dict(status=status,elapsed_s=float(seconds))
    return out


def extract(directory,base,repeat,commit):
    read = lambda name: parse((directory/name).read_bytes())
    strict = base.read_text()
    initial = (directory/"unit-tests.log").read_text()
    rerun = repeat.read_text()
    check(len(re.findall(r"check: 7 passed, 0 failed, 0 not run",strict))==1,"missing strict result")
    check(re.search(r"Executed 91 tests, with 0 failures",rerun) and "Test Suite 'All tests' passed" in rerun,
          "rerun incomplete")
    steps = re.findall(r"^PASS +([\w-]+) \((\d+) s\)",strict,re.M)
    check(tuple(k for k,_ in steps)==gates,"unexpected steps")
    diag = {label:dict(equal=int(equal),total=int(total)) for label,equal,total in tile.findall(rerun)}
    direct = {}
    for name in ("mlx","ours"):
        out = read(name+".json")
        direct[name] = {k:out[k] for k in keys}
    quick = {}
    for name in ("4b","14b"):
        out = read(name+".json")
        fields(out,model_type="qwen3",measured=False,memory_only=False,streaming=True,passed=True,
               mlx_revision=revision)
        case = out["cases"]["coding_prompt"]
        pair, = case["pairs"]
        quick[name] = dict(hidden=out["hidden"],layers=out["layers"],reuse=out["follow_up"]["reused"],
                           identical=out["follow_up"]["identical"],prompt_sha256=case["prompt_sha256"],
                           prompt_tokens=case["prompt_tokens"],coding=pair["identical"],digest=pair["tokens_sha256"])
    return dict(schema=1,revision=commit,driver=milestone["wrapper"]["DRIVER_PIN"],
                steps={key:int(t) for key,t in steps},first=tests(initial),kernels=tests(rerun),
                raw_log_sha256=[sha256(raw.read_bytes()).hexdigest() for raw in
                                (base,directory/"unit-tests.log",repeat)],tiles=diag,direct=direct,quick=quick)


def replay(d):
    fields(d,schema=1,driver=milestone["wrapper"]["DRIVER_PIN"])
    check(re.fullmatch(r"[0-9a-f]{40}",d["revision"]) and len(d["raw_log_sha256"])==3 and
          all(milestone["valid_hash"](h) for h in d["raw_log_sha256"]),"invalid provenance")
    check(set(d["steps"])==set(gates) and all(type(t) is int and t>=0 for t in d["steps"].values()),"bad build gates")
    a,b = d["first"],d["kernels"]
    check({k:len(v) for k,v in a.items()}==counts and set(b)=={launch} and
          set(b[launch])==set(a[launch]), "rerun did not cover identical test names")
    missed = 0
    for key,group in a.items():
        for name,record in group.items():
            check(record["status"]=="passed" or record["status"]=="skipped" and key==launch,
                  "failed or unrecovered test")
            missed += int(record["status"]=="skipped")
    check(all(r["status"]=="passed" for r in b[launch].values()), "incomplete second run")
    ids = []
    for label,api in (("mlx","iterator"),("ours","native")):
        report = d["direct"][label]
        fields(report,api=api,mlx_swift_lm_commit=revision,prefill_step=2048,gen_len=128,prompt_len=42)
        tokens = report["token_ids"]
        check(milestone["valid_ids"](tokens) and len(tokens)==128, "4B direct stream")
        ids.append(tokens)
    check(ids[0]==ids[1],"direct streams differ")
    prompt = milestone["fixtures"]()["coding_prompt"]
    for name,(width,layers) in (("4b",(2560,36)),("14b",(5120,40))):
        quick = d["quick"][name]
        fields(quick,hidden=width,layers=layers,reuse=65,identical=1,prompt_tokens=len(prompt),
               prompt_sha256=fp(prompt),coding=128)
        check(milestone["valid_hash"](quick["digest"]), "invalid comparison digest")
    check(d["quick"]["4b"]["digest"]==fp(ids[0]),"C++ regression differs from archived 4B streams")
    check(len(d["tiles"])>=4 and all(type(t["equal"]) is int and type(t["total"]) is int and
          0<=t["equal"]<=t["total"] for t in d["tiles"].values()),"invalid tile diagnostics")
    return dict(strict_steps=len(d["steps"]),initial_passed=sum(counts.values())-missed,
                initial_skipped=missed,rechecked=counts[launch],recheck_skipped=0,
                distinct_tests_passed_across_both=sum(counts.values()),
                directly_replayed_4b=128,coding_4b_cpp_matching_digest=True,
                coding_14b_cpp_digest_only=True,experimental_tile_differences=[
                    name for name,v in sorted(d["tiles"].items()) if v["equal"]!=v["total"]],
                release_qualified=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--extract",type=Path,metavar="LOG_DIRECTORY")
    parser.add_argument("--strict",type=Path)
    parser.add_argument("--rerun",type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--pin")
    a = parser.parse_args()
    if a.extract:
        data = encoded(extract(a.extract,a.strict,a.rerun,a.revision))
        result = replay(parse(data))
        with a.path.open("xb") as f:
            f.write(data)
    else:
        data = a.path.read_bytes()
        check(a.pin==sha256(data).hexdigest(),"wrong suite pin")
        result = replay(parse(data))
    print(json.dumps(dict(result,sha256=sha256(data).hexdigest()),indent=2))

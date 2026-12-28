"""Time the standard warm Mac command under the device lock and cross-check the full suite.

Exclude builds with local source edits. The one-command path is the existing
--strict preset. A separate full run and kernel repeat must cover omissions.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import re
import runpy
import subprocess
import time

api = runpy.run_path(str(Path(__file__).with_name("stock_suite.py")))
check, parse, encode, fields = (api[s] for s in ("check","parse","encoded","fields"))
RUNNER = "1ec4249a7c3f7d00dca6d40b459b2616738dc8b1aae8830835edbee02efaf98d"
SLOW = ("VerifyRowsGridTests","LongDraftTests","Integration58Tests","SpecDecodeTests","AttentionRowsTests")
REVISIONS = {"32e6b3b17b69e7575e9b793b388c6d5a978afe4d","888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"}
SUITES = api["gates"]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def test_index(first,fast):
    names = {}
    for suite,group in first.items():
        for name,row in group.items():
            if fast and any(fragment in name for fragment in SLOW):
                continue
            key = suite+"/"+name
            check(key not in names and row["status"] in ("passed","skipped"),"unexpected test")
            names[key] = row["status"]
    return names


def replay(d,full):
    api["replay"](full)
    fields(d,schema=1,revision=full["revision"],script=RUNNER,command=["bash","scripts/check.sh","--strict"],
           summary="7 passed, 0 failed, 0 not run",warm=True,power=["AC Power","AC Power"],swapouts=0)
    check(d["revision"] in REVISIONS and set(d)==set("schema revision script command summary warm power "
          "swapouts outputs_sha256 elapsed_ns wall_ns first steps stock_sha256".split()),"unexpected record")
    check(d["stock_sha256"]==sha256(encode(full)).hexdigest(),"wrong full comparison")
    check(set(d["steps"])==set(SUITES) and all(type(t) is int and 0<=t for t in d["steps"].values()),
          "unexpected steps")
    a,b = d["elapsed_ns"], d["wall_ns"]
    check(type(a) is type(b) is int and min(a,b)>0 and abs(a-b)<2e9 and
          abs(sum(d["steps"].values())-a*1e-9)<8,"clocks disagree")
    check(d["outputs_sha256"]==sha256(encode([full["direct"],full["quick"]])).hexdigest(),
          "different direct outputs or quick summaries")
    names = test_index(d["first"],False)
    check(names==test_index(full["first"],True) and names,"fast and full tests disagree")
    omitted = len(test_index(full["first"],False))-len(names)
    skipped = sum(v=="skipped" for v in names.values())
    return dict(elapsed_s=a*1e-9,within_budget=a<600_000_000_000,quick_passed=len(names)-skipped,
                quick_skipped=skipped,omitted_slow=omitted,all_distinct=144,release_qualified=False)


def read_host():
    text = lambda cmd:subprocess.check_output(cmd,text=True,timeout=10)
    power = text(["/usr/bin/pmset","-g","batt"]).splitlines()[0].split("'")[1]
    swap, = re.findall(r"^Swapouts:\s+(\d+)",text(["/usr/bin/vm_stat"]),re.M)
    return power,int(swap)


def capture(tree,log,full):
    check(all(os.getenv(s)=="1" for s in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")),
          "run in the registered M5 queue")
    api["replay"](full)
    def clean():
        git = lambda *args:subprocess.check_output(["git",*args],cwd=tree,text=True).strip()
        check(git("rev-parse","HEAD")==full["revision"] in REVISIONS and not git("status","--porcelain") and
              sha(tree/"scripts/check.sh")==RUNNER and
              sha(tree/"scripts/compare.py")==full["driver"],"wrong tree or changed sources")
        check((tree/".build/debug/OscillaKernelsTests.xctest").is_dir(),"expected prior build")
        for f in ("oscilla","BaselineBench"):
            check((tree/"Apps/BaselineBench/.build/xcode/Build/Products/Release"/f).is_file(),"missing product")
    clean()
    argv = ["bash","scripts/check.sh","--strict"]
    p0,s0 = read_host()
    check(p0=="AC Power","plug in power")
    with log.open("xb") as f:
        start,wall = time.perf_counter_ns(),time.time_ns()
        subprocess.run(argv,cwd=tree,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
        elapsed,observed = time.perf_counter_ns()-start,time.time_ns()-wall
    p1,s1 = read_host()
    clean()
    text = log.read_text()
    path, = re.findall(r"^check: 7 passed, 0 failed, 0 not run\s+logs: (.+)$",text,re.M)
    step = re.findall(r"^PASS +([\w-]+) \((\d+) s\)",text,re.M)
    check(tuple(k for k,_ in step)==SUITES,"invalid gate order")
    source = Path(path)
    first = api["tests"]((source/"unit-tests.log").read_text())
    direct = {}
    for name in ("mlx","ours"):
        out = parse((source/(name+".json")).read_bytes())
        direct[name] = {k:out[k] for k in api["keys"]}
    quick = {}
    for name in ("4b","14b"):
        out = parse((source/(name+".json")).read_bytes())
        fields(out,model_type="qwen3",measured=False,memory_only=False,streaming=True,passed=True,
               mlx_revision=api["revision"])
        case = out["cases"]["coding_prompt"]
        pair, = case["pairs"]
        quick[name] = dict(hidden=out["hidden"],layers=out["layers"],reuse=out["follow_up"]["reused"],
                           identical=out["follow_up"]["identical"],prompt_sha256=case["prompt_sha256"],
                           prompt_tokens=case["prompt_tokens"],coding=pair["identical"],digest=pair["tokens_sha256"])
    return dict(schema=1,revision=full["revision"],script=RUNNER,command=argv,warm=True,
                summary="7 passed, 0 failed, 0 not run",power=[p0,p1],swapouts=s1-s0,
                steps={k:int(v) for k,v in step},elapsed_ns=elapsed,wall_ns=observed,first=first,
                outputs_sha256=sha256(encode([direct,quick])).hexdigest(),stock_sha256=sha256(encode(full)).hexdigest())


if __name__=="__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("stock",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--tree",type=Path)
    p.add_argument("--log",type=Path)
    p.add_argument("--pin")
    a = p.parse_args()
    full = parse(a.stock.read_bytes())
    if a.tree:
        check(not a.output.exists() and not a.pin and a.log,"choose a fresh destination and log")
        data = capture(a.tree.resolve(),a.log,full)
        summary = replay(data,full)
        with a.output.open("xb") as f:
            f.write(encode(data))
    else:
        check(sha(a.output)==a.pin,"incorrect quick-check record")
        summary = replay(parse(a.output.read_bytes()),full)
    print(sha(a.output),summary)

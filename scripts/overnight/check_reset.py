"""After the main lock is free, compare cached memory on a long-to-short thread reset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

MIB = 2**20
ROW = 40*8*2*72
PREDICTIONS = 64
NAMES = ["document", "repeat", "short", "short2", "regrow"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",",":")).encode()).hexdigest()


def expected_slots(size, trim):
    def reserve(n):
        return ((n+PREDICTIONS+1024+511)//512)*512
    large = reserve(size)
    return [large, large, reserve(512), reserve(512), reserve(4096)] if trim else [large]*5


def swapouts():
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=8)
    return int(re.search(r"Swapouts:\s+(\d+)",raw)[1])


def paired_cases(api, tok, size):
    result = []
    for n, seed in [(size,24910+size),(size,24910+size),(512,503872),(512,503873),(4096,307115)]:
        ids, _ = api["prompt"](tok,n,seed,document="logbook")
        check(len(ids)==n, "Wrong prompt length")
        result.append((ids,seed))
    check(result[0] == result[1], "Repeated question changed")
    check(result[2][0] != result[3][0], "Independent prompts match")
    return result


def run(exe, trim, prompts, files, tok, api, timeout):
    command = [str(exe),"probe",str(files[0]),"--kv-bits","4","--grouped-prefill",
               "--max-tokens",str(PREDICTIONS)]
    for path in files[1:]:
        command += ["--independent-ids",str(path)]
    env = dict(os.environ,OS_TRIM_RESET="1" if trim else "0")
    before = swapouts()
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=timeout)
    check(result.returncode==0, "Engine error " + result.stderr[-220:])
    check(before==swapouts(), "Swap-out detected")
    answer = json.loads(result.stdout)
    replies = [answer]+answer.get("independent",[])
    digests = re.findall(r"state (\d+) (\d+) ([0-9a-f]{64})",result.stderr)
    check(len(digests)==len(replies)==len(prompts)==len(NAMES), "Incomplete probe")
    slots = expected_slots(len(prompts[0][0]),trim)
    out = []
    for i,((ids, seed),raw,(count, active, digest)) in enumerate(zip(prompts,replies,digests)):
        check(raw["prompt_ids"]==ids and int(count)==len(ids), "Wrong prompt")
        check(raw["kv_bits"]==4 and raw["grouped_prefill"], "Unexpected engine mode")
        check(int(active)==len(ids)*ROW, "Active buffer mismatch")
        check(len(raw["token_ids"])==PREDICTIONS, "Incomplete predictions")
        check(raw["kv_allocated_bytes"]==slots[i]*ROW, "Unexpected allocation at "+NAMES[i])
        check((raw["reused_tokens"]>0)==(i==1),"Unexpected reuse boundary")
        scored=api["score"](tok,raw["token_ids"],seed)
        out.append(dict(turn=NAMES[i],tokens=len(ids),input_sha256=stamp(ids),seed=seed,
                        cache_sha256=digest,active_bytes=int(active),output_sha256=stamp(raw["token_ids"]),
                        predictions=raw["token_ids"],reused=raw["reused_tokens"],
                        correct=scored["correct_positions"],visible=scored["answer"],
                        allocated_mib=raw["kv_allocated_bytes"]/MIB,
                        current_footprint_mib=raw["current_footprint_bytes"]/MIB,
                        lifetime_peak_mib=raw["phys_footprint_peak_bytes"]/MIB,
                        rss_mib=raw["resident_bytes"]/MIB))
    return out


def compare(pair):
    result = []
    for a,b in zip(pair["current"],pair["reclaim"]):
        keys = ("tokens","input_sha256","seed","cache_sha256","active_bytes","predictions",
                "reused","correct","visible")
        result.append(dict(turn=a["turn"],same=all(a[k]==b[k] for k in keys),
                           matches=sum(x==y for x,y in zip(a["predictions"],b["predictions"])),
                           saved_capacity_mib=a["allocated_mib"]-b["allocated_mib"],
                           footprint_difference_mib=a["current_footprint_mib"]-b["current_footprint_mib"]))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("--deadline",type=int)
    args=p.parse_args()
    sys.path.insert(0,str(Path("vendor").resolve()))
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file("profile/tokenizer.json")
    api=runpy.run_path("../pbench/fastfreshg2/scripts/long_context.py")
    exe=Path("../pbench/trimcheck/oscilla").resolve()
    for size in (8192,32704):
        prompts=paired_cases(api,tok,size)
        if args.prepare_only:
            print("Prepared",size,expected_slots(size,True))
            continue
        check(args.output and args.deadline and exe.is_file(),"Missing test inputs")
        dest=args.output/f"reset-{size}.json"
        check(not dest.exists(),"Existing result")
        with tempfile.TemporaryDirectory() as folder:
            files=[Path(folder)/f"turn-{i}.json" for i in range(len(prompts))]
            for file,(ids,_) in zip(files,prompts):
                file.write_text(json.dumps(ids))
            order=["current","reclaim"] if size==8192 else ["reclaim","current"]
            pair=dict(size=size,order=order,binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
            for name in order:
                remaining=args.deadline-time.time()
                check(remaining>(180 if size==8192 else 490),"Not enough time for another arm")
                check(shutil.disk_usage(".").free>6*2**30,"Low free space")
                pair[name]=run(exe,name=="reclaim",prompts,files,tok,api,min(670,remaining-20))
                print(size,name,[(r["turn"],r["allocated_mib"]) for r in pair[name]],flush=True)
            pair["checks"]=compare(pair)
            pair["passed"]=all(r["same"] for r in pair["checks"])
            with dest.open("x") as f:
                json.dump(pair,f,indent=2,allow_nan=False)
                f.write("\n")
            check(pair["passed"],"Output or cache changed")
            print("Passed",size,flush=True)


if __name__=="__main__":
    main()

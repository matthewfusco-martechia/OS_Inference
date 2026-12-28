"""Run one arm of a registered local MLX pool comparison under the device lock."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ORDER = ("controls","edits","00","01","02","03")


def require(test):
    if not test:
        raise ValueError("reclaim trial contract changed")


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("n",type=int,choices=(8192,32704))
    p.add_argument("name",choices=ORDER)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--stamp",required=True,help="Model and probe sidecar SHA-256")
    p.add_argument("--pin",required=True,help="Combined registration SHA-256")
    p.add_argument("--trial",required=True,help="Single ceiling plan SHA-256")
    p.add_argument("--fixtures",type=Path,required=True)
    a = p.parse_args()
    os.umask(0o077)
    require(all(os.environ.get(k)=="1" for k in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")))
    root = a.folder.resolve(strict=True)
    side = root/"registration.json"
    require(stamp(root/"plan.json")==a.pin and stamp(side)==a.stamp)
    require(stamp(a.binary)==json.loads(side.read_bytes())["binary_sha256"])
    index = ORDER.index(a.name)
    require(a.n==32704 or index<4)
    log = root/"clocks.jsonl"
    past = [json.loads(x) for x in log.read_bytes().splitlines()] if log.is_file() else []
    require(tuple(x["name"] for x in past)==ORDER[:index])
    require(all(x["mode"]==("clear" if x["name"] in ("01","02") else "baseline") for x in past))
    mode = "clear" if a.name in ("01","02") else "baseline"
    env = dict(os.environ,OS_PROJECT_RECLAIM_MODE=mode,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if index<2:
        destination = root/f"{a.n}-{a.name}"
        cmd = [HERE/"variant.py",a.fixtures,destination,str(a.n),a.name,"--binary",a.binary]
        target = destination
    else:
        destination = root/a.name
        cmd = [HERE/"ceiling.py","run",str(a.n),"--fixtures",a.fixtures,"--root",destination,
               "--binary",a.binary,"--stamp",a.stamp,"--sidecar",side,"--pin",a.trial]
        target = destination/f"{a.n}-ceiling"
    require(not destination.exists() and not destination.is_symlink())
    started = time.time_ns()
    require(not past or started>past[-1]["ended_ns"])
    subprocess.run([sys.executable,"-I","-B",*cmd],env=env,check=True)
    ended = time.time_ns()
    require(ended>started and (target/"results.jsonl").is_file())
    require(stamp(a.binary)==json.loads(side.read_bytes())["binary_sha256"])
    if index>=2:
        require(stamp(target/"plan.json")==a.trial)
    entry = dict(name=a.name,mode=mode,started_ns=started,ended_ns=ended)
    record = (json.dumps(entry,sort_keys=True,separators=(",",":"))+"\n").encode()
    with log.open("ab") as f:
        f.write(record)
        f.flush()
        os.fsync(f.fileno())


if __name__=="__main__":
    main()

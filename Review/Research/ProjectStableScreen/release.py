"""Recheck exclusive ownership and swap stability before an 8K private-chat capture."""
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time

STEP=Path(__file__).with_name("step.py")
if STEP.is_symlink() or sha256(STEP.read_bytes()).hexdigest()!="b57c5dca87fdd0500a1411f0b2efeddc2a03787fe8ed5fbfad82afa2c73ca9a6":
    raise ValueError("different preflight checks")
S=runpy.run_path(str(STEP))
check,read,held,swaps,note=(S[k] for k in ("check","read","held","swaps","note"))
ROOT,LOCK=S["ROOT"],S["LOCK"]
BASE=ROOT/".build/second"
CONTROL="bc3d68f06a979e64224ff79e3c5dcfc8337b16a82b061231686f82522178253e"
STUDIES={
    "bg":("ProjectBackgroundCheck","dd012e5b4fbb64535b253e18bf31abc0b86a44f652e02e6847d5e365ef99d93d"),
    "retain":("ProjectRetainedCheck","91f7051e289a0e55365dd377b398376a22f25002b6c71ea97c36526152a0271d"),
}


def ready(d,pin):
    check(d.parent==BASE and d.resolve(strict=True)==d and d.is_dir() and
          re.fullmatch(r"(bg|retain-(layer|decode|cancel-chat|cancel-agent))-8192-[0-9]{2}",d.name),
          "unexpected release slot")
    check(d.name!="bg-8192-01" and {x.name for x in d.iterdir()}=={"plan.json"},"already attempted")
    check(sha256(read(d/"plan.json")).hexdigest()==pin and read(d.with_suffix(".pin"))==(pin+"\n").encode(),
          "unknown launch pin")
    lane=d.name.split("-")[0]
    if lane=="bg":
        check(pin==CONTROL,"changed background control")
    study,h=STUDIES[lane]
    reader=ROOT/"Research"/study/"study.py"
    check(sha256(read(reader)).hexdigest()==h,"changed collector")
    return reader


def preflight(d,pin):
    held()
    reader=ready(d,pin)
    first=swaps()
    begin,wall=time.monotonic_ns(),time.time_ns()
    previous=first
    for _ in range(12):
        time.sleep(1)
        value=swaps()
        check(value>=previous,"counter reset")
        previous=value
        if value!=first:
            break
    held()
    check(ready(d,pin)==reader,"changed reader")
    last=swaps()
    delta=time.monotonic_ns()-begin
    check(last>=previous and 0<delta<20*10**9 and abs(time.time_ns()-wall-delta)<500_000_000,
          "unstable preflight clock or counter")
    check(first!=last or delta>=12*10**9,"short preflight")
    note(d,[0,-1,first,last,delta,97 if first!=last else 0])
    return reader if first==last else None


def main(args):
    check(len(args)>=2 and os.environ.get("OS_REQUIRE_POWER")=="1" and Path.cwd()==ROOT,
          "missing AC queue or arguments")
    d,pin=Path(args[0]),args[1]
    reader=preflight(d,pin)
    if reader is None:
        return 97
    # Only the pinned capture command is permitted. The lock repeats all resource checks.
    os.execv("/bin/bash",["/bin/bash",str(LOCK),"held",os.environ["PYTHON"],"-I","-B",
                          str(reader),"capture",str(d),"--pin",pin,*args[2:]])
    raise RuntimeError("unexpected exec return")


if __name__=="__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError,KeyError,ValueError,subprocess.SubprocessError) as exc:
        print("Release preflight failed",exc,file=sys.stderr)
        sys.exit(1)

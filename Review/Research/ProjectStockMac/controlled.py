"""One standard CLI comparison under the same AC and sleep guard as the kernel sweep."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import runpy
import signal
import subprocess
import sys

HERE=Path(__file__).resolve().parent
POWER=runpy.run_path(str(HERE.parent/"ProjectOutcomes/kernel_power.py"))
PIN={"milestone.py":"86c2d64024cc37b49604a36416021443330d952590c29fdf28a12a93e6ff9afe",
     "milestone_capture.py":"c7678bd8dafaeee77874e4a98febde3c3e658f25432a96aac6c763aa0b975902"}


def validate(base,output):
    for filename,digest in PIN.items():
        for f in (base/"scripts/project"/filename,HERE/filename):
            if f.is_symlink() or sha256(f.read_bytes()).hexdigest()!=digest:
                raise ValueError("Different aligned comparison wrapper")
    if not output.is_dir() or output.is_symlink():
        raise ValueError("Expected private output directory")
    for name in ("results.json","processes.jsonl"):
        if (output/name).exists() or (output/name).is_symlink():
            raise ValueError("Keep the previous capture")


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    d=ap.parse_args().output
    validate(Path.cwd(),d)
    holders=subprocess.check_output(["/usr/sbin/lsof","-t",POWER["LOCK"]],text=True,timeout=6).splitlines()
    if (holders!=[str(os.getppid())] or not POWER["powered"]() or
        any(os.getenv(k)!="1" for k in ("OS_REQUIRE_POWER","OS_LOCAL_M5_QUEUE","OS_CORE_QUEUE"))):
        raise SystemExit("Require the exclusive lane and AC")
    def stop(*args):
        raise RuntimeError("Interrupted standard comparison")
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    cmd=[sys.executable,"-I","-B","scripts/project/milestone.py","capture",
         "--output",d/"results.json","--raw",d/"processes.jsonl"]
    child=subprocess.Popen(cmd,start_new_session=True)
    try:
        observations=POWER["collect"](child,label="Standard aligned comparison")
        print(f"External power confirmed {observations+1} times through comparison exit")
    finally:
        POWER["finish"](child)


if __name__=="__main__":
    main()

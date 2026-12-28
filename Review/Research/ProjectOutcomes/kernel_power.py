"""Run the unmodified kernel correctness suite on AC, releasing the lane after a power loss."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

SOURCE=Path("scripts/project/kernel_regression.py")
DIGEST="2b3ee3a313c598131a9bebfe827ada6ce9b738466490be8f2903fcd7d59542d8"
LOCK="/private/tmp/oscilla-heavy-inference.lock"
PERIOD=8


def powered():
    state=subprocess.check_output(["/usr/bin/pmset","-g","batt"],timeout=4)
    details=subprocess.check_output(["/usr/sbin/ioreg","-rc","AppleSmartBattery","-d","1"],timeout=4)
    return b"'AC Power'" in state and b'"ExternalConnected" = Yes' in details


def collect(child,ready=powered,clock=time.time,*,label="Kernel suite"):
    start=previous=clock()
    count=0
    while True:
        try:
            status=child.wait(timeout=PERIOD)
        except subprocess.TimeoutExpired:
            status=None
        now=clock()
        if not 0<=now-previous<=PERIOD+12 or now-start>5400:
            raise RuntimeError("Power observation gap or 90-minute limit, keep incomplete")
        if not ready():
            raise RuntimeError("External power lost, keep incomplete")
        previous=now
        count+=1
        if status is not None:
            if status:
                raise RuntimeError(f"{label} exited with status {status}. Inspect its recorded verdict.")
            return count


def finish(child):
    # Only the private session created below can receive a signal.
    if child.poll() is not None:
        return
    if os.getpgid(child.pid)!=child.pid or child.pid==os.getpgrp():
        raise RuntimeError("Incorrect child group")
    try:
        os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:
        pass
    child.wait(timeout=15)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("log",type=Path)
    args=parser.parse_args()
    if (any(os.getenv(key)!="1" for key in ("OS_REQUIRE_POWER","OS_LOCAL_M5_QUEUE","OS_CORE_QUEUE"))
        or SOURCE.is_symlink() or sha256(SOURCE.read_bytes()).hexdigest()!=DIGEST
        or args.log.exists() or args.log.is_symlink()):
        raise SystemExit("No fresh, registered kernel suite")
    owners=subprocess.check_output(["/usr/sbin/lsof","-t",LOCK],text=True,timeout=6).splitlines()
    if owners!=[str(os.getppid())] or not powered():
        raise SystemExit("Suite requires external power and the shared lock")
    def interrupted(*_):
        raise RuntimeError("Interrupted kernel suite")
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupted)
    command=[sys.executable,"-I","-B",SOURCE,args.model,args.log,"--diagnostics"]
    child=subprocess.Popen(command,start_new_session=True)
    try:
        count=collect(child)
        print(f"External power confirmed {count+1} times through suite exit")
    finally:
        finish(child)


if __name__=="__main__":
    main()

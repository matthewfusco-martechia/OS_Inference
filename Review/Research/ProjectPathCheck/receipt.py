"""Poll while running and once more while the reader is explicitly held after all response clocks."""
import os
import select
import subprocess
import time


def check(test,why):
    if not test:
        raise ValueError(why)


def receive(child,trace,start,driver,swaps):
    pending = bytearray()
    due = time.monotonic()+.75
    while True:
        ready,_,_ = select.select([child.stdout],[],[],max(0.0,due-time.monotonic()))
        check(time.monotonic_ns()-start < 630_000_000_000,"experiment time limit")
        if ready:
            block = os.read(child.stdout.fileno(),65536)
            check(block and len(pending)+len(block)<1<<20,"missing or oversized host response")
            pending.extend(block)
        final = pending.endswith(b"\nready\n")
        if final or time.monotonic()>=due:
            if final:
                # Keep the same sampling cadence on both arms. The native probe
                # retains the reader until ACK. Its response clocks have stopped.
                time.sleep(max(0,due-time.monotonic()))
            check(driver.system_swaps()==swaps,"change in swap counter")
            trace["attempted"] += 1
            try:
                point = driver.observe(child.pid,start*1e-9)
                check("mapped file" in point["rows"],"missing memory row")
                trace["samples"].append(point)
            except (ValueError,KeyError,subprocess.SubprocessError,OSError):
                trace["missed"].append(round(time.monotonic()-start*1e-9,6))
                check(not final,"missing retained reader measurement")
            due = time.monotonic()+.75
        if final:
            t = time.monotonic_ns()-start
            check(child.stdin.write(b"x")==1,"receipt send failed")
            child.stdin.flush()
            child.wait(timeout=9)
            check(child.returncode==0 and not child.stdout.read(1),"failed process or unexpected output")
            return t,pending[:-6].splitlines()


def check_held(trace,audited,ack):
    last = trace["samples"][-1]["seconds"]
    check(audited*1e-9<=last<=ack*1e-9+1e-6 and all(t<=last for t in trace["missed"]),
          "missing final sample of live reader")


def coverage(trace,event,ack):
    """Very short direct turns can fall entirely between two process snapshots."""
    seconds = [s["seconds"] for s in trace["samples"]]
    gaps = [b-a for a,b in zip([0.]+seconds,seconds+[ack*1e-9])]
    during = sum(event["clock_ns"]*1e-9<=s<=event["end_ns"]*1e-9 for s in seconds)
    check(seconds and max(gaps)<=1.5,"process sampling gap over 1.5 seconds")
    check(event["mode"]=="alone" or during>0,"no loaded in-service sample")
    return dict(in_service_samples=during,largest_sampling_gap_s=max(gaps))

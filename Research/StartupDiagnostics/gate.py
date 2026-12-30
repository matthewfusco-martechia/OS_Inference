"""Offline child readiness protocol. The exclusive supervisor owns the pipes and deadlines."""
from pathlib import Path
import runpy

observe = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             "StartupFootprint/check.py"))["observe"]


def pair(values):
    if (type(values) is not list or len(values) != 2 or
            any(type(v) is not int or v < 0 for v in values)):
        raise ValueError("invalid counter pair")
    return tuple(values)


def admission(load, initial, current, record):
    """Preserve both readings and every simultaneous refusal before raising."""
    if type(load) is not dict or set(load) != {"cpu_idle_pct", "gpu_busy_pct"}:
        raise ValueError("load schema")
    cpu = pair(load["cpu_idle_pct"])
    gpu = load["gpu_busy_pct"]
    before, after = pair(initial), pair(current)
    if max(cpu) > 100 or type(gpu) is not int or not 0 <= gpu <= 100:
        raise ValueError("load range")
    causes = [f"cpu_idle_{i}" for i, value in enumerate(cpu) if value < 65]
    if gpu > 15:
        causes.append("gpu_busy")
    for name, a, b in zip(("swapins", "swapouts"), before, after):
        if a != b:
            causes.append(name)
    record(dict(cpu=cpu, gpu=gpu, before=before, after=after, causes=tuple(causes)))
    if causes:
        raise ValueError(",".join(causes))


def independent(sample):
    total = sample["rows"]["TOTAL"]
    mapped = sample["rows"]["mapped file"]
    rest = total["resident_bytes"] - mapped["resident_bytes"]
    return max(total["wired_bytes"], rest + max(mapped["wired_bytes"], mapped["resident_bytes"]))


def child(ready, control, work):
    """After runtime setup, before workload allocation. EOF cancels."""
    if ready.write(b"R") != 1:
        raise ValueError("ready pipe")
    ready.flush()
    if control.read(1) != b"G":
        raise ValueError("cancelled")
    return work()


def release(ready, control, sample, guard, record):
    """Use deadline-bounded pipes. Never discard or retry an incomplete observation."""
    if ready.read(1) != b"R":
        raise ValueError("not ready")
    if guard() is not True:
        raise ValueError("guard")
    first = sample()
    peak = observe(first, independent)
    if first["seconds"] > 1.5:
        raise ValueError("startup gap")
    record(first, peak)
    if guard() is not True:
        raise ValueError("guard")
    if control.write(b"G") != 1:
        raise ValueError("release pipe")
    control.flush()
    return peak

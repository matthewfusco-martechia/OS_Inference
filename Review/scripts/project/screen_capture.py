"""One disposable process and an auditable trace for new project screens.

Only synthetic input trials run here. Avoid importing a device sampler during
CPU replay. Keep the original project campaign and its hashes frozen.
"""
from pathlib import Path
import os
import runpy
import shutil
import subprocess
import tempfile
import time

ref = runpy.run_path(str(Path(__file__).with_name("chat.py")))
classic, check, parse = (ref[k] for k in ("classic", "check", "parse"))
emit = ref["work"]["encoded"]


def check_host(driver, model):
    check(os.environ.get("OS_CORE_QUEUE") == "1", "one exclusive device job required")
    check(driver.platform() == classic["HOST"], "wrong machine")
    check(driver.power() == "AC Power", "AC power required")
    check(shutil.disk_usage(driver.ROOT).free > 10 << 30, "low disk space")
    check(all(driver.file_hash(model/f) == h for f,h in ref["work"]["prior"]["PROFILE"].items()),
          "unexpected checkpoint")


def timing(driver, process, trace, start, swaps, timeout):
    while process.poll() is None:
        try:
            process.wait(timeout=.75)
            break
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic()-start > timeout or driver.system_swaps() > swaps:
            raise RuntimeError("time or swap limit")
        trace["attempted"] += 1
        try:
            trace["samples"].append(driver.observe(process.pid,start))
        except (subprocess.SubprocessError, OSError, KeyError, ValueError):
            trace["missed"].append(round(time.monotonic()-start,6))


def run(driver, binary, binary_sha256, fixtures, directory, label, spec, timeout=640):
    check(binary_sha256 == driver.file_hash(binary), "binary changed")
    trial = directory/label
    trial.mkdir(mode=0o700)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.pop("OS_RESEARCH_ARCHIVE",None)
    trace = dict(command=spec, binary_sha256=binary_sha256, power_start=driver.power(),
                 samples=[], attempted=0, missed=[])
    check(trace["power_start"]=="AC Power", "not on AC")
    swaps = driver.system_swaps()
    command = [str(binary), str(fixtures), "8192", spec[0], label, *spec[1:]]
    with tempfile.TemporaryFile() as output, (trial/"private.stderr").open("xb") as err:
        start, start_ns, wall = time.monotonic(), time.monotonic_ns(), time.time()
        with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=err) as p:
            try:
                timing(driver, p, trace, start, swaps, timeout)
            except BaseException:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                raise
            check(p.returncode == 0, f"{label} failed, inspect private stderr")
        end_ns, end_wall = time.monotonic_ns(), time.time()
        output.seek(0)
        lines = output.read().splitlines()
    trace.update(power_end=driver.power(), swapouts=driver.system_swaps()-swaps,
                 elapsed_s=(end_ns-start_ns)*1e-9, wall_s=end_wall-wall)
    trace["sampled_peak_bytes"] = max(map(classic["estimate"],trace["samples"]),default=0)
    rows = []
    for line in lines:
        row = parse(line)
        entry, clock = row.pop("entry_ns"), row.pop("clock_ns")
        check(type(clock) is int and type(entry) is int and start_ns < entry < clock < end_ns,
              "clock origins")
        row["entry_from_spawn_s"] = (entry-start_ns)*1e-9
        row["request_from_spawn_s"] = (clock-start_ns)*1e-9
        rows.append(row)
    (trial/"trace.json").write_bytes(emit(trace))
    (trial/"results.jsonl").write_bytes(b"".join(map(emit,rows)))
    check(binary_sha256 == driver.file_hash(binary), "binary changed during trial")
    check(rows and trace["swapouts"]==0 and trace["power_end"]=="AC Power"
          and abs(trace["wall_s"]-trace["elapsed_s"])<.1, "no result or compromised trial")
    print(label,len(rows),"rows",round(trace["elapsed_s"],3),"s",
          round(trace["sampled_peak_bytes"]/2**30,3),"GiB",len(trace["missed"]),"missed",flush=True)
    return rows,trace

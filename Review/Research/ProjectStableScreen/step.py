"""Preflight one unstarted 8K screen command under the existing parent lock."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
SLOT = ROOT / ".build/second/c-screen-8192-02"
STUDY = ROOT / "Research/ProjectCombinedCheck/study.py"
LOCK = ROOT.parent / "project-session/.build/project/exclusive.sh"
PLAN = "d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559"
STUDY_PIN = "48b464c96063e429731c8d1158c402f9bd7f183ff5174d2d5a08300ffe00cb8d"
LOCK_PIN = "216a374e5f5ac4e5259744086b6f049e85b117aaab195e6e8855e9ce7dbc7a78"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    check(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 16 << 20,
          "unsafe or missing input")
    return path.read_bytes()


def unstarted(folder, pin, i):
    check(folder.absolute() == folder.resolve(strict=True) == SLOT and folder.is_dir(),
          "wrong screen directory")
    check(pin == PLAN and 0 <= i < 42 and sha256(read(folder/"plan.json")).hexdigest() == pin,
          "wrong screen registration or index")
    names = {f"{j:02}.{suffix}" for j in range(i) for suffix in ("started", "json", "stderr")}
    # Check the names only for private stderr. Never open these files.
    check({p.name for p in folder.iterdir()} == names | {"plan.json"}, "not the next unstarted index")
    for j in range(i):
        check(read(folder/f"{j:02}.started") == (pin+"\n").encode(), "changed earlier marker")
    if i == 0:
        return None
    raw = read(folder/f"{i-1:02}.json")
    row = json.loads(raw)
    check((json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode() == raw,
          "invalid earlier capture")
    a, b = row["swap_before"], row["swap_after"]
    check(row["pin"] == pin and type(row["index"]) is int and row["index"] == i-1 and
          type(a) is type(b) is int and a == b >= 0, "invalid earlier swap baseline")
    return b


def held():
    check(all(os.environ.get(k) == "1" for k in ("OS_CORE_QUEUE", "OS_LOCAL_M5_QUEUE")),
          "missing queue authorization")
    check(Path(os.environ["LOCK"]).resolve(strict=True) == LOCK and
          sha256(read(LOCK)).hexdigest() == LOCK_PIN and sha256(read(STUDY)).hexdigest() == STUDY_PIN,
          "changed lock or collector")
    owners = subprocess.check_output(
        ["/usr/sbin/lsof", "-t", "/private/tmp/oscilla-heavy-inference.lock"], text=True, timeout=6)
    check(owners.splitlines() == [str(os.getppid())], "missing exclusive parent")


def swaps():
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=4)
    values = re.findall(r"^Swapouts:[ \t]+([0-9]+)\.?[ \t]*$", raw, re.M)
    check(len(values) == 1, "invalid system swap counter")
    return int(values[0])


def quiet(prior):
    initial = current = swaps()
    check(prior is None or initial >= prior, "system swap counter reset")
    seconds = 12 if prior is not None and initial > prior else 3
    start, wall = time.monotonic_ns(), time.time_ns()
    for _ in range(seconds):
        time.sleep(1)
        current = swaps()
        check(current >= initial, "system swap counter decreased")
        if current != initial:
            break
    elapsed = time.monotonic_ns()-start
    check(0 < elapsed <= (seconds+5)*10**9 and abs(time.time_ns()-wall-elapsed) < 500_000_000,
          "invalid stability interval")
    check(current != initial or elapsed >= seconds*10**9, "short stability interval")
    return initial, current, elapsed


def note(folder, values):
    path = folder.with_name(folder.name + ".preflight.jsonl")
    raw = (json.dumps(values, separators=(",", ":"))+"\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid(),
              "invalid change log")
        check(os.write(fd, raw) == len(raw), "incomplete log")
    finally:
        os.close(fd)


def main(args):
    check(len(args) == 5 and re.fullmatch(r"(0|[1-9][0-9]?)", args[2]), "expected D PIN INDEX P F")
    folder, pin, index, binary, fixtures = args
    root, i = Path(folder), int(index)
    env = os.environ
    check(all(env.get(k) for k in ("PYTHON", "TOKENIZER", "OSCILLA_MODEL_DIR", "LOCK")) and
          binary and fixtures and Path.cwd() == ROOT, "missing inputs or wrong working directory")
    held()
    prior = unstarted(root, pin, i)
    initial, current, elapsed = quiet(prior)
    held()
    check(unstarted(root, pin, i) == prior, "earlier capture changed")
    # Include the second ownership check in the preflight. The lock helper
    # and collector will still have their own later readiness/swap checks.
    final = swaps()
    check(final >= current, "system swap counter reset after rechecking the slot")
    changed = initial != final
    if changed or (prior is not None and prior != initial):
        note(root, [i, -1 if prior is None else prior, initial, final, elapsed, 97 if changed else 0])
    if changed:
        return 97
    # Replace this process so held sees the original lockf parent, checks
    # readiness again and execs the unmodified collector in the same lane.
    env["OS_REQUIRE_POWER"] = "1"
    os.execv("/bin/bash", ["/bin/bash", str(LOCK), "held", env["PYTHON"], "-I", "-B", str(STUDY),
                           "run", folder, "--pin", pin, "--index", index, "--binary", binary,
                           "--fixtures", fixtures, "--model", env["OSCILLA_MODEL_DIR"],
                           "--tokenizer", env["TOKENIZER"]])
    raise RuntimeError("unexpected exec return")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print("Stable-screen preflight failed:", exc, file=sys.stderr)
        sys.exit(1)

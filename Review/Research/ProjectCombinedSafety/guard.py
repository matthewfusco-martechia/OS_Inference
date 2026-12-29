"""Check the safety workload and every prior measurement before one locked dispatch."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXED = {
    8192: ("4eb6e748d52484ae4c98e2fcb8c75742cfd4abbce32172153c1f391fb23b848b", 32),
    32704: ("7524505d122625e9bebbd3aa2e9b35e8dc9885e707eebb8165d3cdc7c8c0c85b", 30),
}
STEP = HERE.parent / "ProjectStableScreen/step.py"
if sha256(STEP.read_bytes()).hexdigest() != "b57c5dca87fdd0500a1411f0b2efeddc2a03787fe8ed5fbfad82afa2c73ca9a6":
    raise ValueError("unreviewed lock checks")
S = runpy.run_path(str(STEP))
check, read, held, swaps = (S[k] for k in ("check", "read", "held", "swaps"))
STUDY = S["STUDY"]


def safety(plan, pin, count, report):
    """Require the pinned workload, the entire contiguous prefix and clean observations."""
    n = plan["n"]
    check(type(n) is int and n in FIXED and type(count) is int and
          0 <= count <= FIXED[n][1] and pin == FIXED[n][0], "unexpected safety slot")
    raw = (json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    check(sha256(raw).hexdigest() == pin and plan["profile"] == "safety" and
          len(plan["commands"]) == FIXED[n][1], "changed plan")
    if not count:
        check(report is None, "unexpected earlier observations")
        return
    check(report["pin"] == pin and report["profile"] == "safety" and
          report["n"] == n and type(report["verified"]) is int and
          report["verified"] == len(report["runs"]) == count and
          report["complete"] is (count == FIXED[n][1]), "missing or changed observations")
    ids = states = 0
    for i, row in enumerate(report["runs"]):
        cmd = plan["commands"][i]
        loaded = cmd[5] != "alone"
        check(row["command"] == cmd and row["loaded"] is loaded and
              row["contract"] is (cmd[5] == "contract") and row["forced"] is (cmd[2] == "forced"),
              "wrong safety case")
        calls = 3 if loaded else 1
        check(type(row["count"]) is int and row["count"] == calls and
              type(row["emitted"]) is int and calls <= row["emitted"] <= 64*calls and
              (not row["forced"] or row["emitted"] == 64*calls) and
              row["all_visible"] is True and row["ticket_ok"] is True, "delivery failure")
        if loaded:
            ids += row["emitted"]
            states += row["count"]
        check(row["power"] == "AC Power" and
              all(type(row[k]) is int and row[k] == 0 for k in ("missed_polls","swapouts")) and
              type(row["samples"]) is int and row["samples"] > 0 and
              row["sampled_below_12_gib"] is True and
              type(row["sampled_peak_bytes"]) is int and 0 < row["sampled_peak_bytes"] < 12 << 30,
              "resource or observation failure at "+str(i))
    check((report["matched_predictions"],report["matched_active_caches"]) == (ids,states),
          "loaded coverage")
    if report["complete"]:
        check(report["summary"]["observations_complete"] is True and
              report["summary"]["cancelled_retried"] == (4 if n==8192 else 2),
              "incomplete cancellation coverage")


def checked_prefix(folder, n, count):
    pin, total = FIXED[n]
    expected = ROOT / f".build/second/c-safety-{n}-01"
    check(folder.absolute() == expected == folder.resolve(strict=True) and folder.is_dir(),
          "wrong safety folder")
    names = {f"{j:02}.{suffix}" for j in range(count) for suffix in ("started","json","stderr")}
    check(0 <= count <= total and {p.name for p in folder.iterdir()} == names | {"plan.json"},
          "unexpected or incomplete earlier attempt")
    plan = read(folder/"plan.json")
    check(sha256(plan).hexdigest()==pin, "unregistered plan")
    for i in range(count):
        check(read(folder/f"{i:02}.started") == (pin+"\n").encode(), "changed start")
    report = prior = None
    if count:
        check(sha256(read(STUDY)).hexdigest()==S["STUDY_PIN"], "changed collector")
        raw = subprocess.check_output([os.environ["PYTHON"],"-I","-B",str(STUDY),"partial",
                                       str(folder),"--pin",pin,"--tokenizer",os.environ["TOKENIZER"]],
                                      timeout=90)
        report = json.loads(raw)
        last = json.loads(read(folder/f"{count-1:02}.json"))
        prior = last["swap_after"]
        check(type(prior) is int and prior == last["swap_before"] >= 0, "invalid prior swaps")
    safety(json.loads(plan),pin,count,report)
    return prior


def main(args):
    mode, length, i = args
    n, index = int(length), int(i)
    check(n in FIXED and str(n)==length and str(index)==i and 0 <= index <= FIXED[n][1] and
          mode in ("check","run") and Path.cwd() == ROOT, "invalid safety mode")
    pin, total = FIXED[n]
    folder = ROOT / f".build/second/c-safety-{n}-01"
    if mode == "check":
        checked_prefix(folder,n,index)
        print("Verified safety prefix",index,total)
        return 0
    check(index < total, "no further launch")
    held()
    prior = checked_prefix(folder,n,index)
    initial,current,elapsed = S["quiet"](prior)
    held()
    check(checked_prefix(folder,n,index) == prior, "changed stability window")
    final = swaps()
    check(final >= current, "system counter decreased")
    if initial != final or (prior is not None and prior != initial):
        S["note"](folder,[index,-1 if prior is None else prior,initial,final,elapsed,
                          97 if initial!=final else 0])
    if initial != final:
        return 97
    native = ROOT.parent/"project-combined"
    os.environ["OS_REQUIRE_POWER"]="1"
    os.execv("/bin/bash", ["/bin/bash",str(S["LOCK"]),"held",os.environ["PYTHON"],
                           "-I","-B",str(STUDY),"run",str(folder),"--pin",pin,"--index",i,
                           "--binary",str(native/".build/project/combined/project-probe"),
                           "--fixtures",str(ROOT.parent/"project-session/.build/project/fixtures"),
                           "--model",os.environ["OSCILLA_MODEL_DIR"],"--tokenizer",os.environ["TOKENIZER"]])
    raise RuntimeError("unexpected exec return")


if __name__=="__main__":
    sys.exit(main(sys.argv[1:]))

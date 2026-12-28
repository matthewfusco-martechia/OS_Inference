"""Run exactly one registered pair. Reacquire the lane for unstarted work after a resource change."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def cursor(kind, folder, pin, index):
    """Distinguish preflight refusal from a launch. The child's verifier checks payloads."""
    require(kind in {"warm", "prefix", "transition", "boundaries", "packed"}, "study")
    require(index >= 0 and index % 2 == 0, "start at a pair boundary")
    path = Path(folder)
    items = list(path.iterdir())
    require(not path.is_symlink() and all(f.is_file() and not f.is_symlink() for f in items), "non-file")
    raw = (path / "plan.json").read_bytes()
    require(sha256(raw).hexdigest() == pin, "changed registration")
    plan = json.loads(raw)
    study = plan.get("study") or ("packed" if plan.get("profile") == "projection" else None)
    n = len(plan["commands"])
    require(study == kind and index+1 < n <= 1000 and n % 2 == 0, "wrong pair")
    files = {x.name for x in items}
    count = sum(x.endswith(".json") for x in files)-1
    require(index <= count <= index+2, "wrong position")
    expected = {"plan.json"} | {f"{i:02}.{ext}" for i in range(count) for ext in ("started","stderr","json")}
    require(files == expected, "interrupted or unregistered launch")
    for i in range(index, count):
        require((path/f"{i:02}.started").read_bytes() == (pin+"\n").encode(), "wrong launch pin")
    return count


def step(argv, env, call=subprocess.call):
    kind,folder,pin,num,native,binary,fixtures = argv
    index = int(num)
    require(str(index) == num, "canonical pair number")
    gate = ["/bin/bash",env["LOCK"]]
    current = cursor(kind, folder, pin, index)
    require(current != index+2, "already finished")
    if current == index:
        rc = call(gate+["/bin/bash","scripts/project/sender_pair.sh",*argv])
        if rc == 0:
            require(cursor(kind,folder,pin,index) == index+2, "incomplete pair")
            return 0
        if rc != 69:
            return rc
        current = cursor(kind,folder,pin,index)
        require(current != index+2, "unexpected post-launch refusal")
    # A second-arm gap stays in the raw wall clock timestamps. The ordinary
    # single-job path verifies all earlier results before writing a new marker.
    for i in range(current,index+2):
        print(f"Reacquiring exclusive lane for unused {kind} index={i}", flush=True)
        require(cursor(kind,folder,pin,index) == i, "another runner advanced the study")
        rc = call(gate+[env["PYTHON"],"-I","-B",f"Research/ProjectPathCheck/{kind}.py","run",folder,
                        "--tokenizer",env["TOKENIZER"],"--model",env["OSCILLA_MODEL_DIR"],
                        "--fixtures",fixtures,"--binary",binary,"--native",native,"--pin",pin,
                        "--index",str(i)])
        if rc:
            return rc
    require(cursor(kind,folder,pin,index) == index+2, "incomplete pair")
    return 0


if __name__ == "__main__":
    sys.exit(step(sys.argv[1:], os.environ))

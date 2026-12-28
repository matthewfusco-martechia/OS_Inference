"""Pair one clean reference with one Metal diagnostic on identical prepared IDs.

From private pbench register OUT, retain the printed SHA256 and use --index
0 through 3. The pinned schedule runner enforces serial execution, installed
route settings, memory samples, clocks and power. Private process logs stay
outside records/.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE/"project_gpu_stage.py"))
run = runpy.run_path(str(HERE/"schedule_run.py"))
check, digest, encode, stage = (base[k] for k in ("check", "digest", "encode", "base"))
RECEIPT = "6fc43aa897cf400cc5e92de4f89d935bd13e93ad185dc1d02119454e8f7e87ff"
ORDER = [f"dictionary-{arm}-{n}" for n in (8192, 32704) for arm in ("current", "gpu")]


def plan(root):
    path = root/"project_gpu_stage.json"
    check(digest(path) == RECEIPT, "Unexpected GPU builds")
    manifest = json.loads(path.read_bytes())
    for path, pin in manifest["staged"].items():
        check(digest(root/path) == pin, "Changed build input " + path)
    for path, pin in manifest["sources"].items():
        check(digest(HERE/path) == pin, "Changed source " + path)
    check(digest(root/"lib/Cmlx.o") == manifest["mlx_object"], "Different MLX objects")
    refs = stage["controls"]()
    builds = {}
    for n, bench in base["NAMES"].items():
        current = refs[str(n)]["reference"]
        check(digest(root/current["build"]/"oscilla") == current["binary"], "Different installed route")
        gpu = dict(current, build=bench, binary=digest(root/bench/"oscilla"))
        check(gpu["binary"] != current["binary"], "No diagnostic executable")
        builds[str(n)] = dict(current=current, gpu=gpu)
    return dict(builds=builds, schedule=ORDER, stage_sha256=RECEIPT,
                scripts={key:digest(HERE/key) for key in ("project_gpu_run.py", "schedule_run.py", "low_run.py")})


def register(output):
    data = encode(plan(Path.cwd()))
    output.mkdir(parents=True, mode=0o700)
    (output/"private").mkdir(mode=0o700)
    (output/"records").mkdir(mode=0o700)
    (output/"records/plan.json").write_bytes(data)
    return sha256(data).hexdigest()


def trial(output, pin, index):
    check(index in range(len(ORDER)), "Unexpected job number")
    folder = output/"records"
    check(sha256(encode(plan(Path.cwd()))).hexdigest() == pin, "Changed pre-registered inputs")
    for name in ORDER[:index]:
        if "-gpu-" in name:
            check((folder/(name+".metal.json")).is_file(), "Incomplete earlier command profile")
    run["run"](output, pin, index)
    name = ORDER[index]
    _, arm, n = name.split("-")
    log = output/"private"/name/f"dictionary-{'core' if arm == 'gpu' else 'reference'}-{n}.stderr"
    traces = [line for line in log.read_bytes().splitlines() if line.startswith(b"PROJECTGPU ")]
    check(len(traces) == int(arm == "gpu"), "Expected one profile only in the diagnostic")
    if traces:
        control = json.loads((folder/f"dictionary-current-{n}.json").read_bytes())
        row = json.loads((folder/(name+".json")).read_bytes())
        check(all(control[k] == row[k] for k in ("prompt_sha256", "token_ids", "tokens_sha256", "marker")),
              "Profile changed outputs")
        raw = traces[0][len(b"PROJECTGPU "):]
        data = json.loads(raw)
        check(data["n"] == int(n) and len(data["rows"]) == (1521 if n == "8192" else 5577),
              "Missing Metal events")
        with (folder/(name+".metal.json")).open("xb") as f:
            f.write(raw + b"\n")
        print(name, len(data["rows"]), "Metal commands")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--init", action="store_true")
    p.add_argument("--pin")
    p.add_argument("--index", type=int)
    args = p.parse_args()
    if args.init:
        print(register(args.output.resolve()))
    else:
        if not args.pin or args.index is None:
            p.error("Specify --init or --pin PIN --index N")
        trial(args.output.resolve(), args.pin, args.index)

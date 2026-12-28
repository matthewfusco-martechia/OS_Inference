"""Pre-register one exact executable and run the synthetic wording study.

Each trial needs the shared serial hardware lock and a separate clean process.
This is an accuracy comparison. Use the separate paired harness for timing.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import time

HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE/"quality.py"))
driver = runpy.run_path(str(HERE/"campaign.py"))
check, parse = study["check"], study["parse"]
encode = lambda obj: (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()
digest = driver["file_hash"]
BASELINE = "7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90"
STUDY = "977add8f4d11d9cbc11ccb34765c459913faecdb96752fd18adbcf690ee0f87e"
PLAN = "13e1e401a9520c23b1ce6e5e7dad0d0c294b5fcd7fd323ed1739f17c853ddf15"


def plan():
    check(digest(HERE/"quality.py") == STUDY and digest(study["REGISTERED"]) == PLAN, "study drift")
    return dict(schema=1, runner=digest(Path(__file__)), evaluator=STUDY, binary=BASELINE, manifest=PLAN,
                host=dict(device="Apple M5 Pro", os="27.2", ram=48 << 30),
                profile=study["WORK"]["prior"]["PROFILE"], jobs=list(range(8)),
                options=["--kv-bits", "4", "--max-tokens", "64"])


def check_row(record, index, folder, spec):
    key = f"{index:02}"
    output = (folder/(key+".result.json")).read_bytes()
    check(set(record) == {"index","binary","sha256","elapsed_s","wall_s","power","swapouts"} and
          record["sha256"] == sha256(output).hexdigest() and record["index"] == index and
          record["binary"] == spec["binary"] and record["power"] == "AC Power" and
          record["swapouts"] == 0 and record["elapsed_s"] > 0 and
          abs(record["wall_s"]-record["elapsed_s"]) < .1, "missing provenance for "+key)
    row = parse(output)
    study["fields"](row, key, prompt_ids=parse((folder/(key+".ids.json")).read_bytes()),
                    kv_bits=4, prefill="mlx", grouped_prefill=False, split_prefill=False, reused_tokens=0)
    check(len(row["token_ids"]) == 64, "incorrect output allowance")


def run(folder, cli, model, spec, index):
    check(os.environ.get("OS_CORE_QUEUE") == "1" and driver["platform"]() == spec["host"], "host or queue")
    check(digest(cli) == spec["binary"] and digest(folder/"manifest.json") == spec["manifest"], "asset drift")
    tok = study["WORK"]["tokenizer"](model/"tokenizer.json")
    registered, inputs, _ = study["registered"](tok)
    check(registered["profile"] == spec["profile"], "model plan mismatch")
    check(all(digest(model/name) == pin for name,pin in spec["profile"].items()), "checkpoint drift")
    for i in range(index):
        check_row(parse((folder/f"{i:02}.capture.json").read_bytes()), i, folder, spec)
    key = f"{index:02}"
    ids, output = folder/(key+".ids.json"), folder/(key+".result.json")
    check(ids.read_bytes() == inputs[ids.name] and not output.exists(), "changed or repeated input")
    check(driver["power"]() == "AC Power", "AC required")
    before, start, wall = driver["system_swaps"](), time.monotonic(), time.time()
    env = {k:v for k,v in os.environ.items() if k in
           ("TMPDIR","HOME","LANG","PATH","TOKENIZERS_PARALLELISM","HF_HUB_OFFLINE")}
    env["OSCILLA_MODEL_DIR"] = str(model)
    with output.open("xb") as out, (folder/(key+".stderr")).open("xb") as log:
        with subprocess.Popen([cli, "probe", ids, *spec["options"]], stdout=out, stderr=log,
                              stdin=subprocess.DEVNULL, env=env) as proc:
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        check(time.monotonic()-start < 360 and driver["system_swaps"]() == before
                              and driver["power"]() == "AC Power", "time, swap or power guard")
                check(proc.returncode == 0, "probe error")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise
    record = dict(index=index, elapsed_s=time.monotonic()-start, wall_s=time.time()-wall,
                  power=driver["power"](), swapouts=driver["system_swaps"]()-before,
                  binary=digest(cli), sha256=digest(output))
    (folder/(key+".capture.json")).write_bytes(encode(record))
    check_row(record, index, folder, spec)
    print(key, record["sha256"], "64 IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--pin")
    parser.add_argument("--index", type=int, choices=range(8))
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    spec = plan()
    folder = args.folder.resolve()
    registration = folder/"registration.json"
    if args.init:
        check(args.index is None and not registration.exists(), "registration exists")
        check(digest(args.cli) == BASELINE and digest(folder/"manifest.json") == PLAN, "check binary or manifest")
        with registration.open("xb") as out:
            out.write(encode(spec))
        print(digest(registration))
    else:
        check(digest(registration) == args.pin and registration.read_bytes() == encode(spec), "registration drift")
        if args.index is not None:
            run(folder, args.cli, Path(os.environ["OSCILLA_MODEL_DIR"]), spec, args.index)
        else:
            for i in spec["jobs"]:
                check_row(parse((folder/f"{i:02}.capture.json").read_bytes()), i, folder, spec)
            result = study["score"](folder, study["WORK"]["tokenizer"](args.tokenizer))
            print(json.dumps(dict(registration=args.pin, **result), allow_nan=False, indent=2))

"""Run the registered short study via a separately pinned native probe.

Use the shared serial queue. The only child command is a pinned CLI reading
a frozen ID array. The runner neither scores nor executes its output.
"""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE / "heldout.py"))
registration = runpy.run_path(str(HERE / "registration.py"))
parse, check, compact = (study[k] for k in ("parse", "check", "compact"))
OMIT = {"text", "ttft_s", "first_text_s", "decode_tps", "phys_footprint_peak_bytes", "resident_bytes"}


def run(output, binary, candidate_sha256=None):
    check(os.environ.get("OS_CORE_QUEUE") == "1", "use the shared inference queue")
    plan = study["manifest"]()
    header = study["header"](plan, candidate_sha256)
    model = Path(os.environ["OSCILLA_MODEL_DIR"])
    check(not output.exists() and binary.is_file() and os.access(binary, os.X_OK), "need a new output and executable")
    registered = registration["inspect"](model, binary)
    check(all(registered[k] == header[k] for k in ("checkpoint_sha256", "binary_sha256")),
          "unregistered checkpoint or executable")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with tempfile.TemporaryDirectory() as tmp, output.open("xb") as records:
        def write(item):
            records.write((compact(item)+"\n").encode())
            records.flush()
            os.fsync(records.fileno())

        write(header)
        path = Path(tmp)/"prompt.ids.json"
        for job in plan["cases"]:
            path.write_bytes(compact(job["prompt_ids"]).encode())
            check(sha256(binary.read_bytes()).hexdigest() == header["binary_sha256"], "changed executable")
            command = [binary, "probe", path, "--max-tokens", str(plan["forced_greedy_ids"]),
                       "--kv-bits", str(plan["kv_bits"])]
            child = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=300, check=True)
            check(sha256(binary.read_bytes()).hexdigest() == header["binary_sha256"], "changed executable")
            result = parse(child.stdout)
            check(type(result) is dict and OMIT <= result.keys() and "case" not in result, "unexpected CLI output")
            row = {k: v for k, v in result.items() if k not in OMIT}
            row["case"] = job["name"]
            study["validate"](job, row)
            write(row)
    return sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--candidate-sha256", help="For a candidate only. Pin the separate executable before running.")
    args = p.parse_args()
    os.umask(0o077)
    try:
        print(run(args.output, args.binary.resolve(), args.candidate_sha256))
    except study["support"]["Invalid"] as error:
        raise SystemExit(str(error)) from None
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError, RecursionError):
        raise SystemExit("Short study interrupted. Any partial records remain diagnostic only.") from None

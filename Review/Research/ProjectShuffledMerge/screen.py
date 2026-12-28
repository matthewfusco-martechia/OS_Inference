"""One final synthetic BF16 merge screen. Reuse the stock comparison and its exact gate."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
GENERATOR = "aa125b6ea20c47bb262766a5692db42be26b81fbd2016ad62e98647db256f22b"
STAGE = "9e83284120b59491757b5caf8f9324123cc7331f377e1fb10793777728da8587"
METAL = ["a6f3528ee8fade472498bc45d42fb3ea5ece9544a654e58a0a14bbcd2947bbcc",
         "c6f90042469c32922f203550edface596241a8f9edce7b65dc123fdabde99f35"]
# Ordered source-independent numerical witnesses of the 63 stock inputs and references in merge-01.
WITNESS = "33e91fe105a74928704b9ea9192655741e042198a36b0f31f260041cc81c2ff5"
source = HERE / "stage.py"
if source.is_symlink() or sha256(source.read_bytes()).hexdigest() != GENERATOR:
    raise ValueError("unexpected shuffle generator")
G = runpy.run_path(str(source))
P = runpy.run_path(str(G["BASE"] / "screen.py"))
parse, encode, digest, check, get = [P[k] for k in ("parse", "encode", "digest", "check", "get")]


def bind(f, **overrides):
    # A fresh global dictionary leaves the original verifier and its registration intact.
    return FunctionType(f.__code__, f.__globals__ | overrides, f.__name__, f.__defaults__)


def plan(binary):
    prior = parse(P["plan"](binary))
    check(prior["stage"] == G["PARENT"] and prior["scripts"] == G["PINS"], "base changed")
    return encode(dict(prior, variant=G["NEW"], stage=STAGE, metal=METAL, parent=G["PARENT"],
                       numerical_sha256=WITNESS, overlay={"stage.py": GENERATOR,
                       "screen.py": digest(get(HERE / "screen.py")), "probe.mm": digest(G["probe"]())}))


def registration(root):
    seal = get(root / "manifest.json")
    check(digest(seal) == STAGE, "changed stage")
    files = {k: get(root / k) for k in parse(seal)["staged"]}
    check(G["manifest"](files) == seal and files["probe.mm"] == G["probe"]()
          and [digest(files[k]) for k in ("stock.metal", "shuffled.metal")] == METAL, "changed trial")
    return plan(digest(get(root / "bench")))


def analyze(report):
    result = bind(P["analyze"], METAL=METAL)(report)
    stamps = [[r["n"], r["input"], r["oracle"]] for r in report["rows"]]
    check(digest(encode(stamps)) == WITNESS, "different stock partials, sums, maxima or outputs")
    return dict(result, variant=G["NEW"], numerical_sha256=WITNESS)


run = bind(P["run"], registration=registration)
replay = bind(P["replay"], plan=plan, analyze=analyze)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("init", "run", "replay"):
        command = sub.add_parser(mode)
        command.add_argument("root", type=Path)
        if mode != "init":
            command.add_argument("--pin", required=True)
        if mode == "replay":
            command.add_argument("--evidence", required=True)
    args = parser.parse_args()
    if args.mode == "init":
        raw = registration(args.root)
        box = args.root / "records"
        box.mkdir(mode=0o700)
        with (box / "plan.json").open("xb") as f:
            f.write(raw)
        print(digest(raw))
    else:
        check(P["valid"](args.pin), "pin required")
        if args.mode == "run":
            run(args.root, args.pin)
        print(json.dumps(replay(args.root, args.pin, getattr(args, "evidence", None)),
                         allow_nan=False, sort_keys=True))

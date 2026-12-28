"""Supplement the original five-file hardware plan with all ten lease inputs.

Register before timing. Retain the printed SHA-256 outside the sidecar and
verify again after the run. Replay checks only the pinned metadata and optional
phase plans. It cannot prove that a particular binary or machine produced a run.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
import stat


HERE = Path(__file__).resolve().parent
chat = runpy.run_path(str(HERE / "chat.py"))
classic = chat["classic"]
parse, check, compact = (classic[k] for k in ("parse", "check", "compact"))
PROFILE = classic["work"]["prior"]["PROFILE"]
PHASES = {**classic["PHASES"], **chat["ORDERS"]}
EXTRA = {
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
INPUTS = {**PROFILE, **EXTRA}
ORDER = ["config.json", "tokenizer.json", *EXTRA, "model.safetensors.index.json",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


def registration(binary):
    check(type(binary) is str and re.fullmatch("[0-9a-f]{64}", binary) and binary != "0"*64, "probe digest")
    check(len(ORDER) == len(INPUTS) == 10 and set(ORDER) == INPUTS.keys(), "lease inventory")
    # Match CheckpointLease.fingerprint() including big-endian frame lengths.
    frames = b"".join((32).to_bytes(4, "big") + bytes.fromhex(INPUTS[k]) for k in ORDER)
    return dict(schema=1, binary_sha256=binary, inputs_sha256=INPUTS, order=ORDER,
                checkpoint_sha256=sha256(frames).hexdigest(), driver_sha256=classic["DRIVER"],
                manifest_sha256=classic["verify"]["MANIFEST_PIN"],
                execution="qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1")


def stamp(st):
    check(stat.S_ISREG(st.st_mode) and st.st_size > 0, "missing or empty input")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def inspect(model, binary):
    # Keep descriptors open through the final pathname checks. Never serialize
    # the local filesystem stamps, names of parent folders or executable path.
    with ExitStack() as stack:
        files = {}
        for name, path in [("probe", binary)] + [(k, model/k) for k in ORDER]:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            fh = stack.enter_context(os.fdopen(fd, "rb"))
            files[name] = path, fh, stamp(os.fstat(fd))
        hashes = {}
        for name, (_, fh, _) in files.items():
            h = sha256()
            while block := fh.read(4 << 20):
                h.update(block)
            hashes[name] = h.hexdigest()
            if name != "probe":
                check(hashes[name] == INPUTS[name], "wrong lease input " + name)
        for path, fh, initial in files.values():
            check(stamp(os.fstat(fh.fileno())) == initial == stamp(path.stat()), "input changed")
        return registration(hashes["probe"])


def encode(data):
    return (compact(data) + "\n").encode()


def register(sidecar, model, binary):
    raw = encode(inspect(model, binary))
    with sidecar.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def replay(sidecar, pin, phases=(), *, model=None, binary=None):
    raw = sidecar.read_bytes()
    check(sha256(raw).hexdigest() == pin, "wrong sidecar pin")
    data = registration(parse(raw)["binary_sha256"])
    check(encode(data) == raw, "wrong lease registration")
    check((binary is None) == (model is None), "incomplete live check")
    if model is not None:
        check(inspect(model, binary) == data, "different binary or checkpoint")
    plans = {}
    for folder in phases:
        plan_bytes = (folder / "plan.json").read_bytes()
        plan = parse(plan_bytes)
        n, phase = plan["size"], plan["phase"]
        check(type(n) is int and n in (8192, 32704) and phase in PHASES and
              folder.name == f"{n}-{phase}" and folder.name not in plans, "wrong phase")
        wanted = dict(phase=phase, size=n, schedule=PHASES[phase], platform=classic["HOST"],
                      driver_sha256=data["driver_sha256"], binary_sha256=data["binary_sha256"],
                      manifest_sha256=data["manifest_sha256"], model=PROFILE,
                      cache_policy="warm files, new process for each command")
        check(compact(plan) == compact(wanted), "phase does not match registration")
        plans[folder.name] = sha256(plan_bytes).hexdigest()
    return dict(sidecar_sha256=pin, binary_sha256=data["binary_sha256"],
                checkpoint_sha256=data["checkpoint_sha256"], checked_live_inputs=model is not None,
                checked_plan_sha256=plans)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for name in ("register", "verify", "replay"):
        cmd = modes.add_parser(name)
        cmd.add_argument("sidecar", type=Path)
        if name != "replay":
            cmd.add_argument("--binary", type=Path, required=True)
        if name != "register":
            cmd.add_argument("--pin", required=True)
            cmd.add_argument("--phase", type=Path, action="extend", nargs="+", default=[])
    args = p.parse_args()
    os.umask(0o077)
    try:
        live = {} if args.mode == "replay" else dict(model=Path(os.environ["OSCILLA_MODEL_DIR"]),
                                                     binary=args.binary)
        if args.mode == "register":
            print(register(args.sidecar, **live))
        else:
            print(compact(replay(args.sidecar, args.pin, args.phase, **live)))
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as error:
        # Never print exception arguments from untrusted plans or local paths.
        raise SystemExit("Registration failed (" + type(error).__name__ + ")") from None

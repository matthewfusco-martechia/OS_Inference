"""Generate only a private interactive host variant over the frozen 32K B experiment."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
NAME = "prefix-check-01"
N = 32704
STAGER = "b33ac4ff02e9e6071ef1b9dd8bc40a6b869114928a59519a8d6616e56560643b"
PARENT = "388d72d46ef3948177f1c9534f84ede6799a43e34a42e8d798f0474a7dcc050a"
OVERLAY = "7b66a411ff7b312f9d6cabcd0cc999c0df626afc2e463c556b3aeed6f570f833"
OLD = "541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7"
# Complete private log lines rotated to the end, token boundary, ticket, changed ID count, hash.
VARIANTS = (
    (19, 30899, "694821", 1901, "261a37c6e154ca992f5f4fc18e02a85fb9c54d284608c8749f26ba23f62c1b09"),
    (61, 31433, "381594", 1861, "0b6baf6debfcb508e477509acdd750442a71e16ef56448f3fb55672d1156551f"),
    (101, 31950, "527816", 1843, "d224a78fc3562be5648c83614218378d62be3afe605dc5addf166c5bf1c34f2d"),
)


def check(test, why):
    if not test:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin):
    check(not path.is_symlink() and path.is_file(), "missing source")
    raw = path.read_bytes()
    check(digest(raw) == pin, "source drift " + path.name)
    return raw


def schedule():
    sequence = []
    def register(j, arm, value):
        label = f"bcheck-{j}-{len(sequence):02}"
        sequence.append(dict(index=j, arm=arm, command=["interactive", label, "decode", str(value)]))
    # Controls and word audits never enter the timed table. B acts only after A.
    for arm in ("direct", "audit"):
        for j in range(3):
            register(j, arm, 1)
    for j, (value, order) in enumerate(((1, "SRRS"), (8, "RSSR"), (1, "SRRS"))):
        for entry in order:
            register(j, "stock" if entry == "S" else "resident", value)
    return sequence


def host(base, change):
    lines = []
    for run in schedule():
        _, label, _, value = run["command"]
        _, cut, ticket, _, pin = VARIANTS[run["index"]]
        digits = [int(d) + 15 for d in ticket]
        option = {"audit": '"audit"', "resident": '"1"', "stock": "nil", "direct": "nil"}[run["arm"]]
        direct = str(run["arm"] == "direct").lower()
        lines.append(f'            "{label}": PrefixInput(cut: {cut}, ticket: {digits}, pin: "{pin}", '
                     f'option: {option}, ordinal: {value}, direct: {direct}),')
    ext = read(HERE / "transfer.swift.in", OVERLAY).decode()
    ext = change(change(ext, "@TABLE@", "\n".join(lines)), "@OLD@", OLD)
    base = change(base, "import MLX\n", "import MLX\nimport CryptoKit\nimport OscillaEngine\n\n" + ext)
    base = change(base, "    let cases = try Fixture.load(", """    let input = try PrefixInput.checked(args[4], env["OS_PROJECT_PREFIX_ATTENTION"], n, mode, value, ack)
    var cases = try Fixture.load(""")
    base = change(base, "    let directory = URL(", """    cases[1] = try input.alternate(cases)
    let directory = URL(""")
    base = change(base, "prefixTrial: transfer)", "prefixTrial: input.direct ? nil : transfer)")
    return change(base, "    let inbox = try reader.connectLive(", """    if input.direct {
        try unsharedReference(reader, lease, cases[1], args[4], profile, emit)
        return
    }
    let inbox = try reader.connectLive(""")


def compose(native, pbench=None):
    src = native / "Research/ProjectPrefixAttention/stage.py"
    read(src, STAGER)
    frozen = runpy.run_path(str(src))
    pins = frozen["parents"]()
    out = native / ".build/project" / NAME
    check(out.resolve() == out, "stage symlink")
    parent = pbench / "sourcem5attnl" if pbench is not None else out
    files = frozen["local"]("prefix-01", pins) | frozen["external"](parent, pbench is None)
    old = {k: digest(v) for k, v in files.items()}
    encode, change = frozen["encode"], frozen["change"]
    manifest = dict(schema=1, name="prefix-01", parent=frozen["PARENT"], pilot=frozen["PILOT"],
                    sources=pins, generated=frozen["SRC"], generator=STAGER, staged=old)
    check(digest(encode(manifest)) == PARENT, "changed prefix pilot")
    key = "InteractiveContract.swift"
    files[key] = host(files[key].decode(), change).encode()
    build = change(files["build.sh"].decode(), '"prefix-01"', f'"{NAME}"')
    build = change(build, 'Research/ProjectPrefixAttention/stage.py --check --name "$2"',
                   '"$CHECK/stage.py" --check --native "$PWD"')
    files["build.sh"] = build.encode()
    hashes = {k: digest(v) for k, v in files.items()}
    check({k for k in old if old[k] != hashes[k]} == {key, "build.sh"}, "unexpected pilot changes")
    files["manifest.json"] = encode(dict(schema=1, name=NAME, parent=PARENT, generator=digest(
        Path(__file__).read_bytes()), overlay=OVERLAY, staged=hashes, variants=VARIANTS, jobs=schedule()))
    return out, files


def stage(native, pbench=None, dry=False):
    out, files = compose(native.resolve(strict=True), pbench)
    if not dry:
        if pbench is not None:
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            for name, raw in files.items():
                with (out / name).open("xb") as f:
                    f.write(raw)
        for name, raw in files.items():
            read(out / name, digest(raw))
    return digest(files["manifest.json"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pbench", type=Path)
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    check(not args.dry or args.pbench, "--dry needs --pbench")
    print(stage(args.native, args.pbench, args.dry))

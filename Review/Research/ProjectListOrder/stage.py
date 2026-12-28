"""Copy one pinned source stage, replacing only its synthetic CLI input table."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

PARENT = {"g64": "bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
          "k32": "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"}
INPUTS = {
    "original": "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "exchange": "72f8f8c00ef7c0a03bc0e7aa47fb6d9db2ee79955b79ae263f12fea897ca3ac1",
    "sham": "12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af",
}
COMMAND = "Apps/BaselineBench/Sources/oscilla/Command.swift"


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("expected ordinary source file")
    data = path.read_bytes()
    if digest(data) != pin:
        raise ValueError("stage identity changed")
    return data


def table(prompts):
    return "\n".join(f'        "{v}": {k.split("/")[0]},' for k, v in sorted(prompts.items())).encode()


def render(arm, parent):
    parent = parent.resolve(strict=True)
    base = json.loads(read(parent/"stage.json", PARENT[arm]))
    files = {k: read(parent/k, h) for k, h in base["output"].items()}
    prompts = {"32704/" + k: v for k, v in INPUTS.items()}
    old, new = table(base["prompts"]), table(prompts)
    if files[COMMAND].count(old) != 1:
        raise ValueError("CLI allowlist drift")
    files[COMMAND] = files[COMMAND].replace(old, new)
    output = {k: digest(v) for k, v in files.items()}
    if [k for k in output if output[k] != base["output"][k]] != [COMMAND]:
        raise ValueError("unexpected change outside allowlist")
    receipt = dict(base, list_order_parent=PARENT[arm], prompts=prompts, output=output,
                   list_order_stage=digest(Path(__file__).read_bytes()))
    raw = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return files, raw


def stage(arm, parent, out=None):
    files, receipt = render(arm, parent)
    if out is not None:
        root = out.absolute()
        if (".build" not in root.parent.parts or ".." in root.parts or root.resolve() != root
                or parent.resolve() in root.parents):
            raise ValueError("choose a separate new private stage under .build")
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, blob in {**files, "stage.json": receipt}.items():
            dest = root/name
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with dest.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name == "build.sh" else 0o600)
                f.write(blob)
    return digest(receipt)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=PARENT)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    print(stage(args.arm, args.parent, args.out))

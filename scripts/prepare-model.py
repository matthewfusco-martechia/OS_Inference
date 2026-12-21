"""Create a word-aligned MLX checkpoint without modifying the original model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct


def prepare(source, destination):
    index = source / "model.safetensors.index.json"
    files = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
             if index.exists() else ["model.safetensors"])
    if not files or any(Path(f).name != f or not f.endswith(".safetensors") for f in files):
        raise ValueError("invalid shard list")
    destination.mkdir(exist_ok=False)
    for p in source.iterdir():
        if p.is_file() and (p.suffix in {".json", ".txt", ".jinja", ".md"} or p.name == "LICENSE"):
            shutil.copyfile(p, destination / p.name)
    for name in files:
        src, dst = source / name, destination / name
        with src.open("rb") as reader:
            size, = struct.unpack("<Q", reader.read(8))
            if not 0 < size <= 100_000_000:
                raise ValueError("invalid safetensors header")
            header = reader.read(size)
            info = json.loads(header)
            for key, tensor in info.items():
                if key != "__metadata__" and tensor["data_offsets"][0] % 4:
                    raise ValueError(f"{key} has an unaligned data offset")
            padding = -size % 4
            if not padding:
                # Share the read-only weight file, including for multi-GB checkpoints.
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
                print(name, "already aligned")
                continue
            payload = hashlib.sha256()
            with dst.open("xb") as writer:
                writer.write(struct.pack("<Q", size + padding))
                writer.write(header + b" " * padding)
                while block := reader.read(8 << 20):
                    payload.update(block)
                    writer.write(block)
            with dst.open("rb") as check:
                check.seek(8 + size + padding)
                actual = hashlib.sha256()
                while block := check.read(8 << 20):
                    actual.update(block)
            if payload.digest() != actual.digest():
                raise ValueError(f"{name} payload changed")
            print(name, "padded header by", padding, "bytes, verified payload", payload.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="new directory on the same disk")
    args = parser.parse_args()
    prepare(args.source, args.destination)

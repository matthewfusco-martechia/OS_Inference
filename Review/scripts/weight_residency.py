"""Check page residency for the local model files without faulting in their contents.

This is global file-cache residency. It overlaps other memory counters, does
not belong to a single process, and must not be added to the process peak.
Use only outside a timed session.
"""
import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import sys
import time


def resident_bytes(file):
    page = mmap.PAGESIZE
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    libc.mincore.restype = ctypes.c_int
    with file.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        length = len(mapping)
        flags = (ctypes.c_ubyte * ((length + page - 1) // page))()
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if libc.mincore(address, length, flags):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        # MINCORE_INCORE is bit 0. Count only actual file bytes on the last page.
        resident = bytes(flags).translate(bytes(i & 1 for i in range(256)))
        return length, resident.count(1) * page - (resident[-1] * (-length % page))


def sample(root):
    if sys.platform != "darwin":
        raise RuntimeError("macOS mincore required")
    index = root / "model.safetensors.index.json"
    names = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or any(name != Path(name).name or not name.endswith(".safetensors") for name in names):
        raise ValueError("Invalid weight filenames")
    counts = [resident_bytes(root / name) for name in sorted(names)]
    return dict(unix=time.time(), weight_bytes=sum(c[0] for c in counts),
                weight_resident_bytes=sum(c[1] for c in counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = sample(Path(os.environ["OSCILLA_MODEL_DIR"]))
    args.output.write_text(json.dumps(result, indent=2) + "\n")

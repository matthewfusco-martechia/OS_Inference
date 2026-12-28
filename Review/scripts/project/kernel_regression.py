"""Re-run the macOS kernel bundle against the original 0.6B checkpoint.

Run under the benchmark lock after scripts/check.sh --strict --full.
The old tests look in a single hardcoded cache location. Only the child sees
the temporary fixture home. Leave the actual user cache completely untouched.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import tempfile


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("log", type=Path)
    ap.add_argument("--diagnostics", action="store_true", help="also exercise four opt-in development checks")
    args = ap.parse_args()
    os.umask(0o077)
    root = Path(__file__).resolve().parents[2]
    artifacts = root/".build/project"
    artifacts.mkdir(parents=True, exist_ok=True)
    bundle = root/".build/debug/OscillaKernelsTests.xctest"
    if not bundle.is_dir() or os.environ.get("OS_CORE_QUEUE") != "1":
        ap.error("build the test bundle and acquire the hardware lock first")
    model = args.model.resolve()
    for f, pin in (("config.json", "15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f"),
                   ("model.safetensors", "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2")):
        if digest(model/f) != pin:
            ap.error("wrong model artifact " + f)
    executable = subprocess.check_output(["xcrun", "--find", "xctest"], text=True).strip()
    with tempfile.TemporaryDirectory(dir=artifacts) as tmp:
        snaps = Path(tmp)/".cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots"
        snaps.mkdir(parents=True)
        (snaps/"local").symlink_to(model, target_is_directory=True)
        env = dict(os.environ, HOME=tmp, CFFIXED_USER_HOME=tmp, HF_HUB_OFFLINE="1")
        for k in ("OSCILLA_EXP0037_DIAG", "OSCILLA_EXP0041_DIAG"):
            env[k] = "1" if args.diagnostics else "0"
        with args.log.open("xb") as file:
            result = subprocess.run([executable, bundle], cwd=root, env=env, stdout=file, stderr=subprocess.STDOUT)
    raw = args.log.read_text(errors="replace")
    totals = re.findall(r"Executed (\d+) tests?, (?:with (\d+) tests? skipped and |with )(\d+) failures?", raw)
    if not totals:
        raise SystemExit("incomplete XCTest result")
    count, skipped, failed = (int(s or 0) for s in totals[-1])
    print(f"{count} discovered, {skipped} skipped, {failed} failed, diagnostics={args.diagnostics}")
    if count != 91 or result.returncode or failed or skipped != (0 if args.diagnostics else 4):
        raise SystemExit("kernel regression incomplete, inspect local output")


if __name__ == "__main__":
    main()

"""One offline, text-only Inkling request. Only print the final answer."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling_compare import BINARY, LOCK, model_info
from inkling_profiles import PROFILES, environment, variant


def prepare(tokenizer, text):
    # Exact single-user, no-tools template at reasoning_effort=none.
    def encode(s):
        ids = tokenizer.encode(s, add_special_tokens=False).ids
        if any(t >= 200000 for t in ids):
            raise ValueError("reserved marker in text")
        return ids

    return [
        200002,
        200004,
        *encode("Thinking effort level: 0"),
        200010,
        200000,
        200004,
        *encode(text),
        200010,
    ]


def answer(tokenizer, ids):
    if 200004 not in ids:
        raise ValueError("No visible answer before the output limit")
    tail = ids[ids.index(200004) + 1 :]
    end = next((i for i, t in enumerate(tail) if t >= 200000), len(tail))
    if not end:
        raise ValueError("Empty response")
    return tokenizer.decode(tail[:end])


def main():
    args = argparse.ArgumentParser()
    args.add_argument("prompt")
    args.add_argument("--limit", type=int, default=512)
    args.add_argument(
        "--profile",
        choices=PROFILES,
        default="standard",
        help="Select native kernels for this process. The large-buffer profile uses more memory.",
    )
    a = args.parse_args()
    model = Path(os.environ["OSCILLA_MODEL_DIR"]).resolve()
    model_info(model)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids = prepare(tokenizer, a.prompt)
    if not 2 <= a.limit <= 4096 or len(ids) + a.limit > 8192:
        args.error("Require 2–4096 new tokens and at most 8192 total")
    with tempfile.TemporaryDirectory() as temp:
        fixture = Path(temp) / "request.json"
        fixture.write_text(json.dumps([dict(name="ask", ids=ids, limit=a.limit)]))
        env = environment(variant(PROFILES[a.profile]))
        cmd = [str(BINARY), str(model), str(fixture)]
        if env.get("OSCILLA_SUITE_LOCK") != LOCK:
            cmd = ["/usr/bin/lockf", "-k", LOCK, *cmd]
        out = subprocess.check_output(cmd, text=True, env=env)
        row = json.loads(next(s for s in out.splitlines() if s.startswith("{")))
        if row["mode"] != "oscilla-hybrid" or row["nativeBlocks"] == 0:
            raise RuntimeError("Expected native expert execution")
        print(answer(tokenizer, row["tokens"]))
        if row["tokens"][-1] != 200006:
            print("Output limit reached", file=sys.stderr)


if __name__ == "__main__":
    main()

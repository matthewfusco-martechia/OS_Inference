"""Operation timing sweep with real 4-bit weights and identical random BF16 inputs."""

import json
import random
import statistics
import time
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling_compare import LOCK, ROOT, check, model_info

if os.environ.get("OSCILLA_SUITE_LOCK") != LOCK:
    os.execv(
        "/usr/bin/lockf",
        [
            "lockf",
            "-k",
            LOCK,
            "/usr/bin/env",
            "OSCILLA_SUITE_LOCK=" + LOCK,
            sys.executable,
            "-I",
            *sys.argv,
        ],
    )
import mlx.core as mx
import numpy as np

model = Path(os.environ["OSCILLA_MODEL_DIR"])
model_info(model)
source = (ROOT / "Sources/OscillaEngine/Inkling/Dense4.metal.inc").read_text()
kernel = mx.fast.metal_kernel(
    name="osc_dense4_g64",
    input_names=["x", "weights", "sc", "bi"],
    output_names=["out"],
    source=source,
)
info = {}
for path in model.glob("*.safetensors"):
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        for k, v in header.items():
            if k != "__metadata__":
                info[k] = (path, f.tell(), v)


def load(k):
    p, b, v = info[k]
    z = mx.array(
        np.fromfile(
            p,
            dtype={"BF16": "<u2", "U32": "<u4"}[v["dtype"]],
            count=int(np.prod(v["shape"])),
            offset=b + v["data_offsets"][0],
        ).reshape(v["shape"])
    )
    return z.view(mx.bfloat16) if v["dtype"] == "BF16" else z


mx.random.seed(411)
rng = random.Random(411)
for op, parts in [("q", ["q", "r", "gate", "k", "v"]), ("o", ["o"]), ("head", [])]:
    names = ["model.language_model.layers.0.self_attn." + v + "_proj" for v in parts] or ["lm_head"]
    w, s, b = [
        mx.concatenate([load(n + "." + suffix) for n in names], axis=0)
        for suffix in ["weight", "scales", "biases"]
    ]
    n, k = w.shape[0], s.shape[1] * 64
    inputs = [mx.random.normal((1, k)).astype(mx.bfloat16) for _ in range(6 if not parts else 32)]
    mx.eval(w, s, b, *inputs)

    def run(r, g):
        if r == 0:
            return [mx.quantized_matmul(x, w, s, b, bits=4, group_size=64) for x in inputs]
        return [
            kernel(
                inputs=[x, w, s, b],
                template=[("K", k), ("R", r), ("S", g)],
                grid=(n // r * 32, 1, 1),
                threadgroup=(g * 32, 1, 1),
                output_shapes=[(1, n)],
                output_dtypes=[mx.bfloat16],
            )[0]
            for x in inputs
        ]

    ref = run(0, 0)
    mx.eval(*ref)
    configs = [(0, 0)] + [(r, g) for r in [2, 4, 8] for g in [1, 2, 4, 8] if n % (r * g) == 0]
    data = {c: [] for c in configs}
    for c in configs:
        check(mx.array_equal(mx.stack(run(*c)), mx.stack(ref)).item(), str((op, c)))
    for j in range(15):
        rng.shuffle(configs)
        for c in configs:
            out = run(*c)
            t = time.perf_counter()
            mx.eval(*out)
            if j >= 3:
                data[c].append((time.perf_counter() - t) * 1e6 / len(inputs))
    for c, v in sorted(data.items(), key=lambda pair: statistics.median(pair[1])):
        print(op, *c, round(statistics.median(v), 2), flush=True)

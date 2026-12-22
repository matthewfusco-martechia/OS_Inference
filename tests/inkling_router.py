"""Exercise tie order and unbiased routing weights on Apple silicon with Python MLX."""

from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inkling_compare import LOCK, ROOT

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

pick = mx.fast.metal_kernel(
    name="osc_route8",
    input_names=["scores", "bias"],
    output_names=["out_ids", "out_w"],
    source=(ROOT / "Sources/OscillaEngine/Inkling/Route.metal.inc").read_text(),
)
random = np.random.default_rng(628)
ones = np.ones(128, dtype=np.float32)
ids = np.arange(128)
cases = [
    (ones, 0 * ones),
    (0 * ones, ones),
    (ones, (ids % 32 == 31).astype(np.float32)),
    (ids.astype(np.float32) / 128, -ids.astype(np.float32) / 128),
]
for _ in range(64):
    # Dyadic inputs yield ties with exactly representable sums.
    cases.append(
        (
            random.integers(0, 17, 128).astype(np.float32) / 16,
            random.integers(-8, 8, 128).astype(np.float32) / 16,
        )
    )
for scores, bias in cases:
    selected, weights = pick(
        inputs=[mx.array(scores), mx.array(bias)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(8,), (8,)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    expected = np.argsort(-(scores + bias), kind="stable")[:8]
    raw = scores[expected]
    np.testing.assert_array_equal(np.asarray(selected), expected)
    np.testing.assert_allclose(
        np.asarray(weights), raw / (raw.sum() + 1e-20) * 8, rtol=1e-6, atol=0
    )
print(f"Passed {len(cases)} routing cases")

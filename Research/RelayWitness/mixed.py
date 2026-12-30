"""Offline paired review. Inputs must come from externally authenticated observations."""
from fractions import Fraction
from pathlib import Path
import re
import runpy

SHAPES = runpy.run_path(str(Path(__file__).resolve().parents[1] / "RelayPanel/test_panel.py"))["SHAPES"]
ORDER = ("control", "relay", "relay", "control")
CLOCKS = ("start", "prepared", "submitted", "synchronized", "drained")
REQUIRED = ("exact_coefficients", "exact_signed_k16", "exact_activated_rows",
            "exact_final", "exact_attention", "exact_active_state", "guards")


def reads(tile):
    # BF16 activation requests by column group. Two chunks across two layers.
    # Count gate and up separately in both paths. No cache or DRAM assumption.
    return 4 * sum(2048 * k * 2 * (n // tile) for n, k in SHAPES.values())


def score(rows, expected):
    if len(rows) != 4 or not re.fullmatch("[0-9a-f]{64}", expected) or expected == "0"*64:
        raise ValueError("incomplete comparison")
    elapsed = []
    for i, (row, backend) in enumerate(zip(rows, ORDER, strict=True)):
        if (type(row["index"]) is not int or row["index"] != i or row["path"] != backend
                or row["workload"] != expected or any(row[key] is not True for key in REQUIRED)
                or type(row["peak"]) is not int or not 0 < row["peak"] < 12 << 30):
            raise ValueError("identity, correctness or resource refusal")
        clock = [row[k] for k in CLOCKS]
        if (any(type(t) is not int or t < 0 for t in clock)
                or any(a >= b for a,b in zip(clock,clock[1:]))):
            raise ValueError("incomplete clock")
        elapsed.append(clock[-1] - clock[0])
    ratios = [Fraction(elapsed[1],elapsed[0]), Fraction(elapsed[2],elapsed[3])]
    return dict(elapsed_ns=elapsed, ratios=ratios, faster_in_both=max(ratios)<1,
                logical_input_bytes=dict(control=reads(64), relay=reads(32)),
                whole_request_eligible=False)

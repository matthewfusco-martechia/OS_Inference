"""Classify incomplete startup observations without changing the original estimator."""
import math
from hashlib import sha256
from pathlib import Path
import runpy

PATH = Path(__file__).resolve().parents[2]/"scripts/project/report.py"
if sha256(PATH.read_bytes()).hexdigest() != "f7dddd78d02c1e6f4f833052a5054fdb8159423aedfbdf4d68bff75f113cdc93":
    raise ValueError("estimator revision")
estimate = runpy.run_path(str(PATH))["estimate"]
LIMIT = 12 << 30


def observe(sample, independent):
    """Require both estimates. A refused observation cannot earn coverage."""
    if type(sample) is not dict or set(sample) != {"rows", "seconds"}:
        raise ValueError("sample schema")
    time = sample["seconds"]
    if type(time) not in (int, float) or not 0 <= time <= 120 or not math.isfinite(time):
        raise ValueError("sample time")
    rows = sample["rows"]
    if type(rows) is not dict or "TOTAL" not in rows:
        raise ValueError("missing total")
    if "mapped file" not in rows:
        raise ValueError("missing mapped file")
    if any(type(row) is not dict for row in rows.values()):
        raise ValueError("row schema")
    try:
        n = estimate(sample)
    except ValueError as exc:
        raise ValueError("invalid memory counters") from exc
    other = independent(sample)
    if type(n) is not int or type(other) is not int or n != other:
        raise ValueError("estimates disagree")
    if not 0 < n < LIMIT:
        raise ValueError("memory limit")
    return n

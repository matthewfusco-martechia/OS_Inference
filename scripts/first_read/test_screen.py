"""Offline regression checks using the compact attention3 archive."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys

api = runpy.run_path(str(Path(__file__).with_name("verify_screen.py")))


def reject(name, validate, records, change):
    bad = deepcopy(records)
    change(bad)
    try:
        validate(bad)
    except (api["qa"]["Invalid"], ValueError):
        return
    raise AssertionError("Accepted invalid " + name)


def test(folder):
    screens = api["load"](folder / "screens.json")
    profiles = api["load"](folder / "profiles.json")
    verify = lambda rows: api["verify"](folder, rows)
    compare = api["layers"]["compare"]
    verify(screens)
    compare(profiles)
    cases = {
        "measurement order": lambda rows: rows.reverse(),
        "duplicated audit": lambda rows: rows.append(rows[-1]),
        "reused prefix": lambda rows: rows[0].update(reused_tokens=1),
        "time": lambda rows: rows[1].update(ttft_s=1),
        "late memory": lambda rows: rows[1].update(late_gib=23.99),
        "swap": lambda rows: rows[1].update(swapouts_pages=1),
        "digest": lambda rows: rows[1].update(binary_sha256="a"*64),
        "answer score": lambda rows: rows[1].update(exact_answer=not rows[1]["exact_answer"]),
        "last prediction": lambda rows: rows[2]["token_ids"].pop(),
        "audit bytes": lambda rows: rows[2].update(active_bytes=1),
        "audit digest": lambda rows: rows[2].update(cache_sha256="b"*64),
        "audit binary": lambda rows: rows[2].update(binary_sha256=rows[1]["binary_sha256"]),
    }
    for name, change in cases.items():
        reject(name, verify, screens, change)
    probes = {
        "probe rank": lambda rows: rows.reverse(),
        "probe prompt": lambda rows: rows[3].update(prompt_sha256="c"*64),
        "probe median": lambda rows: rows[2]["median"].update(state=0),
        "probe timing sum": lambda rows: rows[3]["rows"][0].update(wait1=1e6),
        "probe peak": lambda rows: rows[1].update(max_active=1),
        "probe memory": lambda rows: rows[2]["per_stage_peak_mlx_bytes"]["merge"].update(combined=0),
        "probe binary": lambda rows: rows[-1].update(binary_sha256="d"*64),
    }
    for name, change in probes.items():
        reject(name, compare, profiles, change)
    print(f"PASS   valid archive and {len(cases)+len(probes)} rejected changes")


if __name__ == "__main__":
    test(Path(sys.argv[1]))

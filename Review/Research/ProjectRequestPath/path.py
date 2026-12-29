"""Read-only host source proposal. No launcher or checkpoint input."""
from hashlib import sha256
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
REG = "scripts/project/registration.py"
PIN = "e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5"
PINS = {
    "ac-02": "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    "fast-k32-02": "ddf76e2d039a38881a467332702aef8b206bd02eaa845a27e104024f5627a042",
    "tight-01": "1a3c09f2f648af2c820febfa35d11cf6316b874f4d41247c20be90a970db6537",
    "tail-8192": "94a1f7d35768ddee08c83377cba90f766b0349f494111dc455ad75db50e9e1bd",
    "tail-32704": "5e629ce1654be93910fb3d83c765219b0c37794183d2f038941eaa6eb0e2da22",
    "hash-8192": "c7ab45dd1e330955bcab84804b5daec96861a299e8d7f663af22336a0e3c0e6d",
    "hash-32704": "6c1d7a347bdf735defcffe8a84612beb3109536c713780bb96dfbc8d0511cb48",
}
OLD = b'''        hashes = {}
        for name, (_, fh, _) in files.items():
            h = sha256()
            while block := fh.read(4 << 20):
                h.update(block)
            hashes[name] = h.hexdigest()
            if name != "probe":
                check(hashes[name] == INPUTS[name], "wrong lease input " + name)
'''
NEW = b'''        from concurrent.futures import ThreadPoolExecutor

        def digest_file(fh):
            h = sha256()
            while block := fh.read(4 << 20):
                h.update(block)
                del block
            return h.hexdigest()

        def record(name, value):
            hashes[name] = value
            if name != "probe":
                check(hashes[name] == INPUTS[name], "wrong lease input " + name)

        hashes = {}
        left, right = ORDER[-2:]
        check(len(files) == 11 and left != right, "lease inventory")
        for name in ["probe", *ORDER[:-2]]:
            record(name, digest_file(files[name][1]))
        # One descriptor per independent message. Join before path validation,
        # before registration and before closing even on a failed comparison.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(digest_file, files[right][1])
            record(left, digest_file(files[left][1]))
            record(right, future.result())
'''


def transform(source, *, parallel=False):
    """Return source bytes only. Never install into an existing registration."""
    if (type(parallel) is not bool or type(source) is not bytes or
            sha256(source).hexdigest() != PIN or source.count(OLD) != 1):
        raise ValueError("unknown registration source or mode")
    return source.replace(OLD, NEW) if parallel else source


def read(name):
    cycle = "project-cycle" if name.startswith(("tail-", "hash-")) else "project-cycle2"
    raw = (ROOT / "docs/prefill" / cycle / "evidence" / name / "verified.json").read_bytes()
    if sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("changed evidence")
    return json.loads(raw)


def review():
    candidate = transform((ROOT / REG).read_bytes(), parallel=True)
    result = {"proposed_registration_sha256": sha256(candidate).hexdigest(),
              "measured_fresh_saving_s": None, "launch": False, "release": False}
    ac, tight, fast = (read(k) for k in ("ac-02", "tight-01", "fast-k32-02"))
    for n, route in ((8192, "m5extended"), (32704, "m5attnl")):
        trace, reopen = read("tail-"+str(n)), read("hash-"+str(n))
        z = ac["lengths"][str(n)]
        covered = round(1e9*trace["gpu"]["covered_s"])
        whole = round(1e9*trace["profile_s"])
        paired = [p["serial_fingerprint_s"] - p["parallel_fingerprint_s"]
                  for p in reopen["pairs"]]
        rows = [r for r in tight["rows"] if r["route"] == route]
        if (len(rows) != 4 or len(paired) != 6 or not tight["complete"] or
                trace["n"] != n or trace["matched_predictions"] != 64 or
                not 0 < covered < whole):
            raise ValueError("wrong scope")
        result[str(n)] = {
            "ac_current_first_s": z["mean_s"]["current"],
            "ac_remaining_to_30_s": round(z["mean_s"]["current"] - z["target30_s"], 9),
            "trace_uncovered_ns": whole-covered,
            "trace_uncovered_pct": round(100*(whole-covered)/whole, 4),
            "trace_held_token_s": trace["tail"]["token_s"],
            "trace_command_gaps_s": trace["gpu"]["gaps_s"],
            "tight_guard_ns": [[r["index"], r["preflight_ns"],r["postflight_ns"]] for r in rows],
            "separate_reopen_fingerprint_delta_mean_s": round(sum(paired)/len(paired), 9),
            "separate_reopen_strict": [reopen["correct_tasks"],len(reopen["trials"])],
        }
    timed = [r for r in fast["rows"] if not r["audit"] and r["arm"] == "native"]
    if not fast["complete"] or len(timed) != 4:
        raise ValueError("missing forced K32 observations")
    result["k32_32704"] = {"forced_native_strict": [sum(r["strict"] for r in timed), len(timed)],
                           "observed_correct_stop_s": None}
    return result


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, sort_keys=True))

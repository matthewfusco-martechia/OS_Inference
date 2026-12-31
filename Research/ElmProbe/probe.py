"""Disabled, in-memory contract for four previously scored edits. No device API."""
import json
import math
import struct
from hashlib import sha256
from pathlib import Path

ROOT = Path("Review/docs/prefill/project-cycle2/evidence/diag-k32-02")
PLAN = "70e1383f4452f03ea1b3035b4e8b2ffc180761d2f5a9436b0a9172f4a442e02b"
REPORT = "26c99130ebdf163786e5d279752b4ad837b798d54f521be41635cfe2d1e008cc"
VOCAB = 151936
INDICES = range(8, 16)
ORDER = [(i, mode) for mode in ("off", "on") for i in INDICES]
ROLES = {"g64": (64, 46080), "k32": (32, 48640)}
DISABLED = dict(launch_allowed=False, timing_eligible=False, additional_credit=0)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path, pin=None):
    need(path.resolve(strict=True) == path.absolute() and path.stat().st_size < 1 << 20, "path")
    raw = path.read_bytes()
    need(pin is None or digest(raw) == pin, "archive drift")
    return json.loads(raw)


def references():
    info = read(ROOT/"verified.json", REPORT)
    plan = read(ROOT/"data/plan.json", PLAN)
    need(info["plan_sha256"] == PLAN and info["complete"] is True, "diagnostic")
    target = info["rows"][12]["expected"]["Elm"]
    rival = info["rows"][13]["visible_text"]
    need(info["rows"][13]["details"]["other_station"] == "Maple", "rival")
    refs = []
    for i in INDICES:
        job, row = plan["jobs"][i], info["rows"][i]
        ids = read(ROOT/f"data/{i:02}.result.json")["token_ids"]
        group = job["group"]
        need(job["index"] == i and row["document"] == 1 and job["n"] == 32704
             and group == row["group"] and job["name"] == row["name"]
             and digest(encode(ids)) == row["predictions_sha256"] and len(ids) == 64
             and ids[6] == 151645 and all(15 <= t <= 24 for t in ids[:6])
             and list(row["expected"].values()) == [target], "reference")
        exact = ids[:6] == [15 + int(c) for c in target]
        need(row["exact"] is exact and exact == (i not in (12, 13)), "prior score")
        refs.append(dict(index=i, station=row["details"]["station"], position=row["position"],
                         group=group, prompt=job["prompt_file_sha256"], checkpoint=job["checkpoint"],
                         stage=plan["stage"][group], ids=ids, exact=exact))
    return refs, [(15 + int(a), 15 + int(b)) for a, b in zip(target[:2], rival[:2])]


def state(ref, record):
    """Independently rebuild the v1 roots from the exported ordered digests."""
    k, width = ROLES[ref["group"]]
    meta = dict(schema=1, profile=ref["group"], key=k, value=64, checkpoint=ref["checkpoint"],
                prompt_sha256=ref["prompt"], pitch=33792)
    need(set(record) == set(meta) | {"prefill", "final", "prefix_after_decode"}
         and encode({k: record[k] for k in meta}) == encode(meta), "state identity")
    seen = set()
    for name, n in (("prefill", 32704), ("final", 32767)):
        mark = record[name]
        planes = mark["planes"]
        need(len(planes) == len(set(planes)) == 240 and not seen.intersection(planes)
             and all(len(x) == 64 and int(x, 16) > 0 and bytes.fromhex(x).hex() == x
                     for x in planes), "plane list")
        seen.update(planes)
        header = f"oscilla-kv-v1|{ref['checkpoint']}|{ref['prompt']}|32704|{n}|40|8|4|{k}|64\n"
        root = digest((header + "root\n" + "\n".join(planes) + "\n").encode())
        need(mark == dict(active_tokens=n, active_bytes=n*width, planes=planes, sha256=root), "root")
    need(record["prefix_after_decode"] == record["prefill"]["sha256"], "prefix")


def decision(raw, dtype, emitted, digits):
    """Consume private little-endian words without retaining the vector."""
    need(dtype in ("bf16", "fp32") and type(raw) is bytes
         and len(raw) == VOCAB * (2 if dtype == "bf16" else 4), "logit extent")
    # BF16 words are the high half of an IEEE binary32 word.
    if dtype == "bf16":
        padded = bytearray(VOCAB * 4)
        padded[2::4], padded[3::4] = raw[::2], raw[1::2]
        raw = padded
    values = struct.unpack(f"<{VOCAB}f", raw)
    need(all(map(math.isfinite, values)), "nonfinite")
    peak = max(values)
    need(values.index(peak) == emitted and values.count(peak) == 1, "winner or tie")
    a, b = (values[t] for t in digits)
    return dict(winner=emitted, target=a, rival=b, margin=a-b, dtype=dtype)


def observe(ref, ids, sample, digits):
    first, page = sample["mlx"], sample["metal"]
    need(set(sample) == {"mlx", "metal"} and set(first) == {"winner", "row", "dtype"}
         and first["winner"] == ids[0] and type(page) is bytes and len(page) == 311296, "capture")
    n = VOCAB * 2
    witness = struct.unpack_from("<IIiIIII", page, n)
    need(witness == (32704, 32705, -1, 1, ids[1], ids[0], ids[1])
         and page[n+28:] == b"\xff" * (len(page)-n-28), "feedback")
    return dict(index=ref["index"], group=ref["group"],
                opening=decision(first["row"], first["dtype"], ids[0], digits[0]),
                second=decision(page[:n], "bf16", ids[1], digits[1]))


class Study:
    """One non-resumable validation pass. External custody must independently bind observations."""
    def __init__(self):
        self.refs, self.digits = references()
        self.controls, self.results = {}, []
        self.cursor = 0
        self.failed = False

    def accept(self, row):
        need(not self.failed and self.cursor < len(ORDER), "closed")
        self.failed = True
        i, mode = ORDER[self.cursor]
        ref = self.refs[i-8]
        need(set(row) == {"index", "mode", "prompt", "group", "stage", "ids", "state",
                          "scores", "reuse", "assisted"}, "schema")
        need(row["index"] == i and row["mode"] == mode and row["group"] == ref["group"]
             and row["stage"] == ref["stage"] and row["prompt"] == ref["prompt"]
             and row["assisted"] is False and type(row["reuse"]) is int and row["reuse"] == 0,
             "order or route")
        need(encode(row["ids"]) == encode(ref["ids"]), "prediction drift")
        state(ref, row["state"])
        fingerprint = digest(encode(row["state"]))
        if mode == "off":
            need(row["scores"] is None, "observed control")
            self.controls[i] = fingerprint
        else:
            need(self.controls[i] == fingerprint, "active state drift")
            self.results.append(observe(ref, row["ids"], row["scores"], self.digits))
        self.cursor += 1
        self.failed = False

    def finish(self):
        need(not self.failed and self.cursor == len(ORDER), "incomplete")
        # Both readers must have consumed the same first ID for this comparison.
        k, g = self.results[4:6]
        need((k["index"], g["index"]) == (12, 13) and
             k["opening"]["winner"] == g["opening"]["winner"] == self.digits[0][1],
             "different opening history")
        return dict(observations=self.results,
                    second_margin_flipped=g["second"]["margin"] < 0 < k["second"]["margin"],
                    **DISABLED)


if __name__ == "__main__":
    refs, digits = references()
    print(json.dumps(dict(archive=REPORT, cases=len(refs)//2, targets_and_rivals=digits,
                          order=ORDER, measurements=None, **DISABLED), sort_keys=True))

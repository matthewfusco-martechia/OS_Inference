"""Offline v1 state verifier. No prompt generation, model access, or launch path."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

REVIEW = Path("Review")
BANK = REVIEW/"docs/prefill/project-cycle2/evidence"
PLAN = "70e1383f4452f03ea1b3035b4e8b2ffc180761d2f5a9436b0a9172f4a442e02b"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
STAGER = "2d4c433210d9f4b18475a68e53c9d25932dfb06e00cf7c0538e136ede4284e0d"
PITCH = {8192: 9728, 32704: 33792}
STRIDE = {"g64": (64, 4, 4, 64, 4, 4), "k32": (64, 8, 8, 64, 4, 4)}
ROLES = ("KC", "KS", "KB", "VC", "VS", "VB")
CONTROLS = (
    ("g64", 8192, 0, "7dd65f24b25ce5666fb22a5f3400d71215b19798c92d46a4175dcc364a4c0d2c",
     "8ca622c714ed9af2621da6cfc3cd93a61c2de6fa1476e918338307ab937486f4"),
    ("k32", 8192, 2, "074b8b378d4ac3f5643c956f8120aa199f05e4b313438c1be69a65fa6a7673e1",
     "669a04d6cf55d34485f3031171ea11034e804250e520375258733fd81860f839"),
    ("k32", 32704, 1, "87ff19acb5dde869d174922e913918fb1674bddf4a3c7303871a70471ee4c63d",
     "89fdb7b41a26808f94fb0be8597adc46aed62e117cbacb0f7c2c4cee1e38b221"),
)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, pin):
    need(path.resolve(strict=True) == path.absolute() and path.stat().st_size < 1 << 20, "path")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, "source or evidence drift")
    return raw


def edits():
    jobs = json.loads(read(BANK/"diag-k32-02/data/plan.json", PLAN))["jobs"]
    result = {}
    for i in range(8, 16):
        job = jobs[i]
        need(job["index"] == i and job["panel_index"] == i//2 and job["n"] == 32704
             and job["checkpoint"] == CHECKPOINT and job["group"] in STRIDE, "scope")
        result[i] = job["group"], job["prompt_file_sha256"]
    need(len(set(result.values())) == 8 and len({v[1] for v in result.values()}) == 4, "pairing")
    return result


def valid(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x) and x != "0"*64


def header(group, prompt, n, rows):
    need(group in STRIDE and valid(prompt) and n in PITCH and rows in (n, n+63), "domain")
    k = 64 if group == "g64" else 32
    return f"oscilla-kv-v1|{CHECKPOINT}|{prompt}|{n}|{rows}|40|8|4|{k}|64\n".encode()


def plane(group, prompt, n, rows, i, raw):
    """Hash the active slice of each head with the registered allocation pitch."""
    need(type(i) is int and 0 <= i < 240, "plane index")
    h = sha256(header(group, prompt, n, rows))
    size = STRIDE[group][i % 6]
    h.update(f"{i//6}|{ROLES[i%6]}|{size}\n".encode())
    data = memoryview(raw).cast("B")
    pitch = PITCH[n]*size
    need(len(data) == 8*pitch, "extent")
    for start in range(0, len(data), pitch):
        h.update(data[start:start + rows*size])
    return h.hexdigest()


def verify(group, prompt, n, record):
    seen = set()
    expected = dict(schema=1, profile=group, checkpoint=CHECKPOINT, prompt_sha256=prompt,
                    key=64 if group == "g64" else 32, value=64, pitch=PITCH[n])
    for kind, rows in (("prefill", n), ("final", n+63)):
        planes = record[kind]["planes"]
        need(type(planes) is list and len(planes) == 240 and all(map(valid, planes))
             and len(set(planes)) == 240 and seen.isdisjoint(planes), "planes")
        seen.update(planes)
        raw = header(group, prompt, n, rows) + ("root\n"+"\n".join(planes)+"\n").encode()
        expected[kind] = dict(active_tokens=rows, active_bytes=rows*40*8*sum(STRIDE[group]),
                              planes=planes, sha256=sha256(raw).hexdigest())
    expected["prefix_after_decode"] = expected["prefill"]["sha256"]
    need(json.dumps(record, sort_keys=True) == json.dumps(expected, sort_keys=True), "state drift")
    return expected


def compare(group, prompt, n, control, observed):
    for record in (control, observed):
        verify(group, prompt, n, record)
    need(control == observed, "pair drift")
    return {kind: control[kind]["sha256"] for kind in ("prefill", "final")}


def elm(index, control, observed):
    need(type(index) is int and 8 <= index <= 15, "document 1 only")
    return compare(*edits()[index], 32704, control, observed)


def controls():
    roots = {}
    for group, n, start, a, b in CONTROLS:
        pair = []
        for i, pin in enumerate((a, b), start):
            key = (f"control8k-01/data/{i:02}.trace.json" if n == 8192 else
                   f"audit-k32-01/data/{i:02}.result.json")
            row = json.loads(read(BANK/key, pin))
            pair.append(row.get("route", row)["active_kv"])
        roots[f"{group}-{n}"] = compare(group, pair[0]["prompt_sha256"], n, *pair)
    return roots


def hook(group):
    """Specialize the published audited exporter in memory. Keep its entry disabled."""
    need(group in STRIDE, "profile")
    path = REVIEW/"Research/ProjectControl8K/stage.py"
    read(path, STAGER)
    source = runpy.run_path(str(path))
    active, audit = (x.decode() for x in source["audits"](group))
    once = source["replace"]
    active = once(once(active, "n == 8192", "n == 32704"), "pitch == 9728", "pitch == 33792")
    audit = once(once(audit, "prompt.count == 8192", "prompt.count == 32704"),
                 "capacity == 9728", "capacity == 33792")
    # ProjectSelective/panel.py serializes compact JSON without a trailing LF.
    digests = sorted(prompt for g, prompt in edits().values() if g == group)
    old = source["segment"](audit, "        var input = ", "    }\n\n    // Check each entire")
    audit = once(audit, old, """        let input = try JSONEncoder().encode(prompt)
        let bare = ActiveKV.hex(SHA256.hash(data: input))
        guard %s.contains(bare) else { throw ActiveKV.Failure.history }
        return bare
""" % json.dumps(digests))
    audit = once(audit, "guard enabled else", "guard false, enabled else")
    audit = audit.replace("8K "+group, "32K "+group).replace("8,255 IDs", "32,767 IDs")
    return active.encode(), audit.encode()


if __name__ == "__main__":
    print(json.dumps(dict(controls=controls(), elm_state=None, launch_allowed=False,
                          helpers={g: [sha256(x).hexdigest() for x in hook(g)] for g in STRIDE}),
                     sort_keys=True, indent=2))

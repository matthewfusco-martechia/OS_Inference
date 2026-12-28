"""Prepare the four frozen synthetic requests for the ready-queue screen."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "manifest.json"
PINS = {
    "scripts/project/workload.py": "b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841",
    "scripts/project/support.py": "44577168cb5936ff7b20f0a2dfa3c9f86338138e5ee9a9b8814b8d4ceb89dc51",
    "docs/prefill/project-verification/manifest.json":
        "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7",
}
NAMES = ("baseline", "agent_b", "agent_a", "chat_short")
HANDOFF = ("This request is for the release handoff. Check each component against its active "
           "entry in the shared files. The build messages below describe earlier work and may "
           "refer to unrelated changes. Use the ticket in these private notes only for the "
           "last field, and keep the requested order when copying the numbers. "
           "Do not include any commentary.\n")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def library(repo):
    repo = Path(repo)
    for name, pin in PINS.items():
        check(digest((repo/name).read_bytes()) == pin, f"source drift in {name}")
    return runpy.run_path(str(repo/"scripts/project/workload.py"))


def addition(tok, name, original, case, cap):
    """Check both joins in prepared token space. Keep every original ID."""
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    ticket = case["fact_offsets"][-1]
    if name == "agent_b":
        before, extra, after = "agent_b private notes follow.\n", HANDOFF, "Build 1 checked"
        at = cap + len(encode(before))
        check(cap < at < ticket and len(encode(extra)) == 64, "private notes edit")
    else:
        check(name == "agent_a", "unexpected edit")
        before, extra, after = "\nReturn the ACTIVE release codes for router, catalog,", " and", " imports, then"
        at = ticket + 6 + len(encode(before))
        check(at > ticket + 6 and len(encode(extra)) == 1, "private request edit")
    left, inserted, right = map(encode, (before, extra, after))
    check(original[at-len(left):at+len(right)] == left + right == encode(before + after),
          "unexpected insertion context")
    check(left + inserted + right == encode(before + extra + after), "tokenization changed at join")
    return original[:at] + inserted + original[at:], [
        pos + (len(inserted) if pos >= at else 0) for pos in case["fact_offsets"]
    ]


def generate(repo, tok):
    """Return the original workload schema and the eight relative path -> bytes entries."""
    w = library(repo)
    source, old = w["generate"](tok)
    check(w["manifest_bytes"](source) == w["FROZEN"].read_bytes(), "source fixture mismatch")
    index = {(c["size"], c["name"]): c for c in source["cases"]}
    cases, files = [], {}
    for size, cap in ((8192, 6144), (32704, 30660)):
        seed = json.loads(old[index[size, "baseline"]["path"]])
        for name in NAMES:
            base = index[size, name]
            path = base["path"]
            row = json.loads(old[path])
            offsets = base["fact_offsets"]
            if name in ("agent_b", "agent_a"):
                row, offsets = addition(tok, name, row, base, cap)
            data = w["encoded"](row)
            length, width = len(row), w["balanced"](len(row))
            match = w["common"](row, seed)
            authorized = base["project_tokens"]
            reuse = min(authorized, length-1, match)//width*width if width == w["balanced"](size) else 0
            check(authorized == (0 if name == "chat_short" else cap), "permission cap")
            check(reuse == (cap if name in ("baseline", "agent_a") else 0), "reuse control")
            if name in ("agent_b", "agent_a"):
                check(match == cap and length == size + (64 if name == "agent_b" else 1),
                      "unexpected private overlap or length")
            else:
                check(data == old[path], "control changed")
            check(all(type(v) is int and 0 <= v < 151936 for v in row), "bad ID")
            check([tok.decode(row[pos:pos+6]) for pos in offsets] == base["expected"] ==
                  re.findall(r"\d{6,}", tok.decode(row)), "missing, extra or displaced facts")
            case = dict(base, length=length, sha256=digest(data), width=width,
                        common_tokens=match, expected_reuse=reuse, fact_offsets=offsets)
            if name in ("baseline", "chat_short"):
                check(case == base, "control metadata changed")
            files[path] = data
            cases.append(case)
    return dict(source, cases=cases), files


def materialize(repo, tokenizer, output=None):
    w = library(repo)
    manifest, files = generate(repo, w["tokenizer"](tokenizer))
    raw = w["manifest_bytes"](manifest)
    check(raw == FROZEN.read_bytes(), "ready fixture drift")
    if output is not None:
        output = Path(output)
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in {**files, "manifest.json": raw}.items():
            path = output/name
            path.parent.mkdir(mode=0o700, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
    return {"cases": len(files), "manifest_sha256": digest(raw)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--output", type=Path, help="New directory. Omit for in-memory verification.")
    a = p.parse_args()
    print(json.dumps(materialize(a.repo, a.tokenizer, a.output), sort_keys=True))

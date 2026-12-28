"""Prepare the isolated public-project boundary study without opening weights.

    python -I -B scripts/project/boundary.py --tokenizer PATH --output NEW_DIRECTORY

N counts completed prefill rows. The source consists solely of public synthetic
build logs and a shared question. Only the final newline IDs are outside the cap.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
work = runpy.run_path(str(HERE / "workload.py"))
tokenizer, manifest_bytes, check = (work[k] for k in ("tokenizer", "manifest_bytes", "check"))
FROZEN = HERE.parents[1] / "docs/prefill/project-boundary/manifest.json"
PIN = "e4cffbf499f9d1afcfa44a9a59169595fde89c63817c872de0203057c0312c8d"
SIZES = (8192, 16384, 32768)
CASES = ("baseline", "changed_last", "changed_width")
TAILS = ([271], [198], [198, 198])
CODES = {
    8192: ("264831", "581427", "739165"),
    16384: ("815236", "672319", "347582"),
    32768: ("453819", "962743", "128657"),
}


def generate(tok):
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    check(ids("\n") == [198] and ids("\n\n") == [271], "changed newline encoding")
    intro = ids("<|im_start|>user\nRead this public project log. Only the three ACTIVE entries "
                "contain current release codes. Ignore all test results.\n")
    question = ids("\nEnd of the public log. Return the ACTIVE release codes for router, catalog, "
                   "then imports. Reply with only the three six-digit numbers in that order, "
                   "separated by spaces." + work["END"].rstrip("\n"))
    check(question[-1] == 151668, "missing assistant boundary")
    events = ("completed", "reviewed", "checked", "tested", "compiled")
    modules = ("graph.py", "build.cpp", "public.swift", "example.js")
    filler = [ids(f"Build {i} {events[i % 5]} {modules[i % 4]} in test {i % 29}.\n")
              for i in range(1, 3001)]
    dash, = ids("-")
    rows, files = [], {}
    for n in SIZES:
        prefix = intro.copy()
        cursor = 0

        def place(offset, label):
            nonlocal cursor
            gap = offset - len(prefix) - len(label)
            while cursor < len(filler) and len(filler[cursor]) <= gap:
                prefix.extend(filler[cursor])
                gap -= len(filler[cursor])
                cursor += 1
            check(0 <= gap < 32, "invalid filler layout")
            prefix.extend([dash] * gap)
            prefix.extend(label)

        offsets = [n // 16, n // 2 - 3, n - 128]
        codes = list(CODES[n])
        for at, module, code in zip(offsets, ("router", "catalog", "imports"), codes):
            place(at, ids(f"\nACTIVE {module} release code = "))
            check(len(ids(code)) == 6, "expected one ID per digit")
            prefix.extend(ids(code + "\n"))
        place(n, question)
        text = tok.decode(prefix, skip_special_tokens=False)
        check(len(prefix) == n and re.findall(r"\d{6,}", text) == codes, "ambiguous release codes")
        check("private" not in text.lower() and "ticket" not in text.lower(), "nonpublic project")
        for start, code in zip(offsets, codes):
            check(tok.decode(prefix[start:start + 6]) == code, "wrong fact location")

        baseline = prefix + TAILS[0]
        for name, tail in zip(CASES, TAILS):
            prompt = prefix + tail
            length = len(prompt)
            width = work["balanced"](length)
            check((width == 2048) == (name != "changed_width"), "unexpected balanced width")
            check(all(0 <= x < 151936 for x in prompt), "invalid token ID")
            path = f"{n}/{name}.json"
            files[path] = work["encoded"](prompt)
            rows.append(dict(name=name, size=n, length=length, path=path,
                             sha256=sha256(files[path]).hexdigest(), width=width,
                             project=f"boundary-{n}", session="owner", project_tokens=n,
                             common_tokens=work["common"](prompt, baseline),
                             expected_reuse=n if width == 2048 else 0,
                             field_names=["early", "middle", "end"], fact_offsets=offsets,
                             expected=codes))
    manifest = dict(schema=1, profile_sha256=work["prior"]["PROFILE"], cache_bits=4,
                    row_bytes=46080, prefill_step=2048, generation_limit=64, cases=rows)
    return manifest, files


def registered(tok):
    manifest, files = generate(tok)
    raw = manifest_bytes(manifest)
    check(sha256(raw).hexdigest() == PIN and raw == FROZEN.read_bytes(), "boundary workload drift")
    return raw, files


def verify_inputs(tok, directory):
    raw, files = registered(tok)
    directory = Path(directory)
    check((directory / "manifest.json").read_bytes() == raw, "unregistered boundary manifest")
    for name, data in files.items():
        check((directory / name).read_bytes() == data, "changed boundary case " + name)
    return dict(cases=len(files), manifest_sha256=PIN)


def materialize(tok, directory):
    raw, files = registered(tok)
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in files.items():
        path = directory / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    with (directory / "manifest.json").open("xb") as f:
        f.write(raw)
    return dict(cases=len(files), manifest_sha256=PIN)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(materialize(tokenizer(args.tokenizer), args.output)))

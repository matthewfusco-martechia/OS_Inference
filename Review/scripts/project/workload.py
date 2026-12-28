"""Materialize the frozen, synthetic Qwen3 project workload without loading weights.

    python -I -B scripts/project/workload.py --tokenizer PATH --output NEW_DIRECTORY
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / "docs/prefill/project-verification/manifest.json"
prior = runpy.run_path(str(HERE / "support.py"))
check = prior["check"]
SIZES = (8192, 32704)
PUBLIC = {8192: 6144, 32704: 30660}
SECRETS = {"owner": "618452", "agent_a": "839527", "agent_b": "275943", "chat": "461857",
           "visitor": "734961"}
EDITS = {"edit_before": -1, "edit_at": 0, "edit_after": 1}
CASES = ("baseline", "agent_a", "agent_b", "chat", *EDITS, "changed_width", "unrelated", "foreign_scope",
         "chat_short")
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def tokenizer(path):
    raw = Path(path).read_bytes()
    check(sha256(raw).hexdigest() == prior["PROFILE"]["tokenizer.json"], "wrong Qwen3 tokenizer")
    return prior["replay_tokenizer"](raw)


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def balanced(length):
    count = length - 1                  # One final prompt ID remains for logits.
    chunks = max(1, (count+2047)//2048)
    return max(1, (count+chunks-1)//chunks)


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def generate(tok):
    """Join pretokenized ASCII spans. The benchmark interface takes token IDs."""
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    # All numeric identifiers in the filler have at most four digits.
    actions = ("cached", "checked", "replayed", "verified", "skipped", "rebuilt")
    files = ("router.py", "catalog.cpp", "project.toml", "fetch.swift", "imports.py")
    filler = ids("".join(f"Build {i} {actions[i%6]} {files[i%5]} in workspace {i%17}.\n"
                         for i in range(1, 3001)))

    def append_at(row, offset, header):
        label = ids(header)
        gap = offset - len(label) - len(row)
        check(0 <= gap <= len(filler), "unexpected token layout")
        row.extend(filler[:gap])
        row.extend(label)

    rows, files_by_path = [], {}
    for size in SIZES:
        width, cap = balanced(size), PUBLIC[size]
        boundary = width*(2 if size == 8192 else 8)
        check(cap == (size-1)//width*width, "invalid public cap")
        positions = [cap//10, boundary-1, cap*95//100]
        public = []
        for name in CASES:
            foreign = name in ("foreign_scope", "unrelated", "chat_short")
            project = "willow" if foreign else "orchard"
            owner = name if name in ("agent_a", "agent_b", "chat") else "owner"
            if name == "unrelated":
                owner = "visitor"
            if name == "chat_short":
                owner = "chat"
            length = size + (32 if name == "changed_width" else 0)
            if name == "chat_short":
                length = 128 if size == 8192 else 160
            facts = ["215783", "487216", "963572"] if size == 8192 else ["372841", "694512", "852376"]
            if name == "unrelated":
                facts = ["521379", "746815", "396218"]
            if name in EDITS:
                index = 1 + EDITS[name]
                changed = list(facts[1])
                changed[index] = "1" if changed[index] != "1" else "2"
                facts[1] = "".join(changed)
            row = ids("<|im_start|>user\n")
            if name == "chat_short":
                labels, fact_starts, facts = [], [], []
                row += ids("Quick support request. Ignore earlier build notes.\n")
            else:
                labels, fact_starts = ["early", "middle", "late"], positions.copy()
                row += ids("Read the " + ("Willow" if name == "unrelated" else "Orchard") +
                           " project. Only the three ACTIVE entries contain current release codes.\n")
                for at, label, value in zip(positions, ("router", "catalog", "imports"), facts):
                    append_at(row, at, f"\nACTIVE {label} release code = ")
                    check(len(ids(value)) == 6, "expected one ID per digit")
                    row += ids(value + "\n")
                append_at(row, cap, "\nEnd of shared project files.\n")
            # No agent-specific information occurs before the authorized cap.
            row += ids(owner + " private notes follow.\n")
            question = ("\nGive only the private ticket number." if name == "chat_short" else
                        "\nReturn the ACTIVE release codes for router, catalog, imports, then my private "
                        "ticket number. Reply with only these four six-digit numbers in order, separated by spaces.")
            ticket = SECRETS[owner]
            tail = ids(ticket + question + END)
            append_at(row, length-len(tail), "\nMy private ticket number = ")
            fact_starts.append(len(row))
            row += tail
            facts.append(ticket)
            labels.append("private")
            check(len(row) == length and all(0 <= v < 151936 for v in row), "invalid prompt IDs")
            for at, value in zip(fact_starts, facts):
                check(tok.decode(row[at:at+6]) == value, "wrong fact position")
            if name == "baseline":
                public = row
            if name in EDITS:
                check([i for i, (x, y) in enumerate(zip(public, row)) if x != y] == [boundary+EDITS[name]],
                      "edit must change exactly one specified ID")
            first = common(row, public)
            if name == "changed_width":
                check(first >= cap and balanced(length) != width, "width control must change the plan")
            if name in ("agent_a", "agent_b", "chat"):
                check(first == cap, "private suffix must diverge immediately")
            if name == "foreign_scope":
                check(public == row, "scope control must have identical IDs")
            authorized = 0 if foreign else cap
            reuse = min(first, authorized, length-1)//width*width if balanced(length) == width else 0
            path = f"{size}/{name}.json"
            files_by_path[path] = encoded(row)
            rows.append(dict(name=name, size=size, length=length, path=path,
                             sha256=sha256(files_by_path[path]).hexdigest(), width=balanced(length),
                             project=project, session=owner, project_tokens=authorized,
                             common_tokens=first, expected_reuse=reuse, field_names=labels,
                             fact_offsets=fact_starts, expected=facts))
    manifest = dict(schema=1, profile_sha256=prior["PROFILE"], cache_bits=4, row_bytes=46080,
                    prefill_step=2048, generation_limit=64, cases=rows)
    return manifest, files_by_path


def manifest_bytes(manifest):
    return (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()


def materialize(tok, directory):
    manifest, files = generate(tok)
    raw = manifest_bytes(manifest)
    check(raw == FROZEN.read_bytes(), "workload drifted from the frozen manifest")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = directory / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    (directory/"manifest.json").write_bytes(raw)
    return dict(cases=len(files), manifest_sha256=sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(materialize(tokenizer(args.tokenizer), args.output)))

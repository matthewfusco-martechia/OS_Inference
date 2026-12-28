"""Offline planning on registered synthetic lengths. No tokenizer or inference."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate, groupby
import json
from pathlib import Path
import sys


CORPUS = "763029da51d7971e701fbdffd7cd2b78a6c91be1ee2506832f394eeeea858019"
PILOT = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
NATIVE = "deeb1bd5bac538c0295048c145730f8611507c1fd47aa98b6eee8dc4120c7fdf"
PROFILES = ("balanced", "fixed", "balanced_private")
CAPS = {8192: 6144, 32704: 30660}
STEP, OUTPUTS = 2048, 64
ROW, PAGE, LIMIT = 46080, 512, 2560 << 20


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def ceildiv(n, unit):
    return (n + unit - 1) // unit


def width(count):
    """Upstream balanced width. count excludes the final logit position."""
    return ceildiv(count, ceildiv(count, STEP)) if count else 0


def chunks(count, size):
    if not count:
        return ()
    full, tail = divmod(count, size)
    return (size,) * full + ((tail,) if tail else ())


@dataclass(frozen=True)
class Plan:
    profile: str
    n: int
    cap: int
    pieces: tuple
    published: int


def plan(n, cap, profile="balanced"):
    require(type(n) is int and STEP < n <= 131072 - OUTPUTS, "unsupported length")
    require(type(cap) is int and 0 <= cap < n and profile in PROFILES, "bad cap or profile")
    positions = n - 1
    if profile == "balanced":
        w = width(positions)
        return Plan(profile, n, cap, chunks(positions, w), cap // w * w)
    # A committed project length is an execution parameter, never inferred
    # from prompt text. Only these exact, fully divisible caps are studied.
    require(cap in CAPS.values() and cap % width(cap) == 0, "unsupported project cap")
    w = width(cap)
    remaining = positions - cap
    # Retain the exact old private partition whenever it already uses
    # the project's public width, even in a distant matching interval.
    keep = profile == "fixed" or width(positions) == w
    private = chunks(remaining, w if keep else width(remaining))
    return Plan(profile, n, cap, chunks(cap, w) + private, cap)


def hit(a, b, common, grant, *, same_scope=True):
    """common is the verified initial matching ID count, not an arbitrary overlap."""
    require(type(common) is int and 0 <= common <= min(a.n, b.n), "bad common count")
    require(type(grant) is int and 0 <= grant <= min(a.n, b.n), "bad permission")
    if not same_scope or a.profile != b.profile or a.cap != b.cap:
        return 0
    stop = min(common, grant, a.published, b.published)
    end = 0
    for left, right in zip(a.pieces, b.pieces):
        if left != right or end + left > stop:
            break
        end += left
    return end


def pages(rows):
    return ceildiv(rows, PAGE) * PAGE


@dataclass(frozen=True)
class Pair:
    matched: int
    seed: int
    pair: int
    replace: int
    retained: int
    private: int
    public_again: int
    forwards: int

    def original_line(self):
        return f"{self.matched} {self.seed} {self.pair} {self.replace}\n".encode()


def cost(a, b):
    # LengthMix attested identical IDs up to the authorized boundary. Never
    # count a further coincidence between these independent private histories.
    require(a.cap == b.cap and a.profile == b.profile, "mixed registrations")
    matched = hit(a, b, a.cap, a.cap)
    prefix = pages(a.published)
    tail_a = pages(a.n + OUTPUTS - a.published)
    tail_b = pages(b.n + OUTPUTS - matched)
    chat, reserve = pages(41 + OUTPUTS), pages(STEP + 256)
    retained = prefix + tail_a + tail_b + chat
    seed = prefix + chat + max(STEP if prefix else 0, tail_a) + reserve
    # Include the final separate logits call in remaining B forwards.
    calls = 1 + sum(end > matched for end in accumulate(b.pieces))
    return Pair(matched, seed * ROW, (retained + reserve) * ROW,
                (retained + tail_b + reserve) * ROW, retained * ROW,
                b.n - b.cap, b.cap - matched, calls)


def changed_positions(old, new):
    # At an equal absolute token position, the current BF16 range begins
    # at the start of its chunk. This compares the ranges, not their values.
    require(old.n == new.n, "different prompts")
    def starts(p):
        return dict(zip(accumulate((0,) + p.pieces), p.pieces))
    a, b = starts(old), starts(new)
    same = sum(min(a[s], b[s]) for s in a.keys() & b.keys())
    return old.n - 1 - same


def interval(values):
    seq = list(values)
    return [min(seq), max(seq)]


def summary(pairs, original):
    require(all(p.seed <= LIMIT for p in pairs), "unfunded seed")
    both = [p for p, q in zip(pairs, original) if p.pair <= LIMIT and q.pair <= LIMIT]
    return dict(
        matches=sum(p.matched > 0 for p in pairs),
        full_matches=sum(p.public_again == 0 for p in pairs),
        admissions=sum(p.pair <= LIMIT for p in pairs),
        replacements=sum(p.replace <= LIMIT for p in pairs),
        seed_required_bytes=interval(p.seed for p in pairs),
        pair_required_bytes=interval(p.pair for p in pairs),
        replacement_required_bytes=interval(p.replace for p in pairs),
        through_replacement_bytes=interval(max(p.seed, p.pair, p.replace) for p in pairs),
        retained_bytes_if_admitted=interval(p.retained for p in pairs if p.pair <= LIMIT),
        common_admissions=len(both),
        common_b_private_ids=sum(p.private for p in both),
        common_b_public_ids_recomputed=sum(p.public_again for p in both),
        common_b_forwards=sum(p.forwards for p in both),
        requested_b_input_ids=sum(p.public_again + p.private for p in pairs),
    )


def describe(pieces):
    parts = []
    for k, group in groupby(pieces):
        count = len(list(group))
        parts.append(str(k) if count == 1 else f"{count}x{k}")
    return "+".join(parts)


def layout(data, native):
    base, cap = data["base_ids"], data["cap"]
    require(CAPS[base] == cap, "different cap")
    rows = data["lengths"]
    require(len(rows) == 2 and all(len(r) == 16 for r in rows), "different question list")
    result = dict(base=base, cap=cap, layout=data["private"], prepared=data["prepared_sha256"])
    policies = {}
    prompts = Counter(rows[0] + rows[1])
    schedules = {}
    for profile in PROFILES:
        s = {n: plan(n, cap, profile) for n in set(prompts) | {base}}
        require(s[base].pieces == plan(base, cap).pieces, "canonical chunks changed")
        require(s[base].published == cap, "canonical mapping changed")
        schedules[profile] = s
        fixed = [cost(s[base], s[n]) for n in rows[1]]
        pairs, diagonal = [], []
        if profile == "balanced":
            native.extend(fixed)
        for i, n in enumerate(rows[0]):
            for j, m in enumerate(rows[1]):
                pair = cost(s[n], s[m])
                (diagonal if i == j else pairs).append(pair)
                if profile == "balanced":
                    native.append(pair)
        if profile == "balanced":
            original = pairs
            require([[s[n].pieces[0] for n in arm] for arm in rows] == data["widths"], "width drift")
        stats = summary(pairs, original)
        stats["canonical_to_free_matches"] = sum(p.matched > 0 for p in fixed)
        stats["same_question_matches"] = sum(p.matched > 0 for p in diagonal)
        if profile == "balanced":
            for key, expected in [
                ("admissions", data["pair_admissions"]), ("replacements", data["replacements"]),
                ("pair_required_bytes", data["required_bytes"]),
                ("matches", data["ordered_distinct"]["eligible"]),
                ("full_matches", data["ordered_distinct"]["all_authorized"]),
                ("canonical_to_free_matches", data["fixed_to_free"]["eligible"]),
                ("same_question_matches", data["same_question"]["eligible"]),
            ]:
                require(stats[key] == expected, "stock comparison drift: " + key)
        old = schedules["balanced"]
        stats.update(
            changed_lists=sum(count for n, count in prompts.items() if s[n].pieces != old[n].pieces),
            changed_current_positions=sum(changed_positions(old[n], s[n]) * count for n, count in prompts.items()),
            last_chunk_rows=interval(s[n].pieces[-1] for n in prompts),
            below_32=sum(count for n, count in prompts.items() if s[n].pieces[-1] < 32),
            total_chunks=sum(len(s[n].pieces) * count for n, count in prompts.items()),
        )
        policies[profile] = stats
    result["policies"] = policies
    result["chunk_lists"] = {
        str(n): [describe(schedules[k][n].pieces) for k in PROFILES] for n in sorted(prompts)}
    return result


def compare(raw):
    require(sha256(raw).hexdigest() == CORPUS, "wrong length-mix.json")
    evidence = json.loads(raw)
    require(evidence["base"] == PILOT and evidence["expected_counts_sha256"] == NATIVE, "wrong pilot")
    native, results = [], []
    for base, cap in CAPS.items():
        old = plan(base, cap)
        native.append(cost(old, old))
        for data in evidence["layouts"]:
            if data["base_ids"] == base:
                results.append(layout(data, native))
    digest = sha256(b"".join(p.original_line() for p in native)).hexdigest()
    require(len(native) == evidence["comparisons"] == 1090 and digest == NATIVE, "native baseline drift")
    return dict(schema=1, pilot=PILOT, corpus=CORPUS, native_digest=digest, comparisons=len(native),
                profiles=PROFILES, row_bytes=ROW, ceiling_bytes=LIMIT, per_layout_pairs=240,
                per_layout_inputs=32, scope="Static KV and positions only. No numerical or timing result.",
                layouts=results)


def encode(result):
    return (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("--verify", type=Path)
    args = cli.parse_args()
    output = encode(compare(args.corpus.read_bytes()))
    if args.verify:
        require(output == args.verify.read_bytes(), "reference differs")
        print(sha256(output).hexdigest())
    else:
        sys.stdout.buffer.write(output)

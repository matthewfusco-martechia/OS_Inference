"""Offline geometry and numerical gate for a single synthetic short-attention attempt."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
STAGE = "275f3d37690021a8e83a577c3863a4d99f8a1887348337f42cdae044bc3e0618"
CASES = [(6144, 2047), (2048, 2048), (4096, 2048)]
BANDS = (3, 0, 1, 2)
METRICS = {"peak", "diff", "bad", "guard_diff", "resident_diff", "band_diff", "bad32",
           "nonfinite", "bad_route"}
REASONS = {"host", "geometry", "reference", "reference pitch", "converter", "dense pitch",
           "token pitch", "dense", "unsupported", "layout", "band", "arithmetic", "audit",
           "internal", "Missing affine biases", "Wrong comparison shape or dtype"}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def identity():
    stage = runpy.run_path(str(HERE/"stage.py"))
    raw = stage["render"]()["manifest.json"]
    require(sha256(raw).hexdigest() == STAGE, "stage drift")
    return json.loads(raw)["source"], runpy.run_path(str(stage["REVIEW"]/stage["SCHEDULE"]))


def coverage(schedule):
    """Independent integer map. Check every final-output owner and both masked K32 blocks."""
    fragment = []
    for lane in range(32):
        row = (lane >> 2) & 4 | (lane >> 1) & 3
        col = ((lane >> 2) & 2 | lane & 1) * 4
        fragment += [16*(row+dr)+col+i for dr in (0, 8) for i in range(4)]
    require(sorted(fragment) == list(range(256)), "K16 fragment coverage")
    groups = pairs = 0
    for past, m in CASES:
        c, end = past//2048, past+m
        require(schedule["shape"](8192, c) == (past, m), "chunk")
        slabs = schedule["panels"](8192, c)
        for band in BANDS:
            base = band*8
            jobs = [("attention", base+j%8, j//8) for j in range(320)]
            if base:
                actual = schedule["jobs"](8192, c, base-8, base, base+8)
                require([j for j in actual if j[0] == "attention"] == jobs, "band map")
            rows = min(512, m-base*64)
            owners = bytearray(rows*40)
            for _, tile, h in jobs:
                groups += 1
                for q in range(tile*64, min(m, (tile+1)*64)):
                    dest = (q-base*64)*40+h
                    require(0 <= dest < len(owners), "band store")
                    owners[dest] += 1
                # Matrix columns cover [0,128) via eight complete 16-wide fragments.
                # Verify both sides of the history/live seam and both matrix views.
                for key in (0, past-1, past, end-1):
                    old = (key*8+h//5)*128
                    new = (h//5*end+key)*128
                    require(divmod(old//128, 8) == divmod(new//128, end)[::-1]
                            and max(old,new)+127 < end*1024, "pitch")
            require(all(x == 1 for x in owners), "duplicate or missing output")
            # The same chronological mask applies to all query heads.
            for tile in range(base, base+8):
                plain = (past+tile*64)//32
                lim = min((end+31)//32, (past+64*(tile+1)+31)//32)
                require(lim == plain+2 == slabs[tile], "slab count")
                for q in range(tile*64, min(m, (tile+1)*64)):
                    diagonal = (end-m)+q
                    edge = [k for k in range(plain*32, lim*32) if k <= diagonal]
                    require(edge == list(range(plain*32, past+q+1))
                            and edge[-1] < end, "causal mask")
                    pairs += plain*32+len(edge)
    require(pairs == sum(p*m+m*(m+1)//2 for p,m in CASES), "omitted key")
    return dict(groups=groups, visible_pairs_per_head=pairs, fragment_elements=len(fragment))


def bf16(number):
    bits, = struct.unpack(">I",struct.pack(">f", number))
    return (bits+32767+((bits >> 16) & 1)) >> 16


def counterexamples():
    # One impulse at first invisible V, with Q=K=0. Every unmasked weight is one.
    good = 4096-2048+512
    moved = 4096-512
    wrong = bf16(1/(moved+1))
    require(good+1 <= moved and wrong != bf16(0), "shortened length did not move mask")
    # Exact powers of two. A premature BF16 store between K16 terms drops the carry.
    carry = 1+2**-9
    require(bf16(carry) == bf16(1) and bf16(carry-1) != bf16(0), "rounding witness")
    return dict(last_visible=good, shortened_last=moved, impulse_correct=0,
                impulse_shortened=wrong, ordered_carry=bf16(carry-1), early_rounding=0)


def expected(source):
    yield dict(event="begin", source=source, device="Apple M5 Pro", ram=48 << 30)
    for past,m in CASES:
        yield dict(event="shape", start=past, m=m)
        yield dict(event="dense", start=past, words=(past+m)*2048, guards=9, diff=0, peak=0)
        for b in BANDS:
            rows = min(512,m-512*b)
            yield dict(event="band", start=past, band=b, rows=rows, words=rows*5120,
                       diff=0, bad=0, guard_diff=0, peak=0)
            blocks = (past+512*b+rows+31)//32
            yield dict(event="trace", start=past, band=b, head=(0,4,5,39)[b], slabs=blocks,
                       visible=blocks-2, fp32_words=(360*blocks+66)*128, route_words=blocks*128,
                       tile_bf16=(rows-448)*128, resident_diff=0, band_diff=0, bad32=0,
                       nonfinite=0, bad_route=0, peak=0)
    yield dict(event="done")


def replay(raw, stage, evidence, child_code, outer_code):
    require(stage == STAGE and sha256(raw).hexdigest() == evidence, "unbound stage or bytes")
    require(type(child_code) is int and type(outer_code) is int, "missing supervisor status")
    source, schedule = identity()
    coverage(schedule)
    planned = list(expected(source))
    require(len(raw) <= 65536, "oversize")
    parts = raw.split(b"\n")
    failures = []
    if parts.pop():
        failures.append("partial line")
    if child_code:
        failures.append("child")
    if outer_code:
        failures.append("outer guard")
    peak = checked = bf16_words = fp32_words = 0
    for index,line in enumerate(parts):
        item = json.loads(line)
        require(type(item) is dict and json.dumps(item,sort_keys=True,separators=(",",":")).encode()
                == line, "noncanonical event")
        if item.get("event") == "stop":
            require(index == len(parts)-1 and index < len(planned)
                    and set(item) == {"event","reason"} and type(item["reason"]) is str
                    and item["reason"] in REASONS, "invalid stop")
            failures.append("stop "+item["reason"])
            break
        require(index < len(planned) and checked == index, "extra event after failure")
        target = planned[index]
        require(item.keys()==target.keys(), "wrong event keys")
        if target["event"] == "shape":
            peak = 0
        for key,val in target.items():
            x = item[key]
            require(type(x) is type(val), "event type")
            if key in METRICS:
                require(x >= 0, "negative count")
                if key == "peak":
                    if not (0 < x < (12 << 30) and peak <= x):
                        failures.append(f"{index}.allocator")
                    peak = x
                elif x:
                    failures.append(f"{index}.{key}={x}")
            else:
                require(x==val, "changed event or coverage")
        if not any(issue.startswith(str(index)+".") for issue in failures):
            checked += 1
            bf16_words += item.get("words",0) if item["event"]=="band" else 0
            fp32_words += item.get("fp32_words",0)
    if checked != len(planned):
        failures.append("incomplete")
    return dict(decision="stop" if failures else "synthetic_numerical_pass",
                failures=failures, checked_events=checked, expected_events=len(planned),
                output_bf16=bf16_words, fp32=fp32_words, stage=stage, sha256=evidence,
                child_code=child_code, outer_code=outer_code, timing=False, reader_allowed=False)


def dry():
    source,schedule = identity()
    plan = list(expected(source))
    return dict(stage=STAGE, source=source, events=len(plan), **coverage(schedule),
                output_bf16=sum(i["words"] for i in plan if i["event"]=="band"),
                dense_bf16=sum(i["words"] for i in plan if i["event"]=="dense"),
                canary_bf16=12*5120, fp32=sum(i.get("fp32_words",0) for i in plan),
                examples=counterexamples(), mode="CPU geometry only", reader_allowed=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--events",type=Path)
    p.add_argument("--stage")
    p.add_argument("--sha")
    p.add_argument("--child-code",type=int)
    p.add_argument("--outer-code",type=int)
    a = p.parse_args()
    supplied = (a.events,a.stage,a.sha,a.child_code,a.outer_code)
    if all(x is None for x in supplied):
        obj = dry()
    elif all(x is not None for x in supplied):
        require(a.events.is_file() and not a.events.is_symlink() and a.events.stat().st_size <= 65536,
                "events must be a small standalone file")
        obj = replay(a.events.read_bytes(),*supplied[1:])
    else:
        p.error("need events, both pins and both exit codes")
    print(json.dumps(obj,sort_keys=True))
    if obj.get("failures"):
        raise SystemExit(1)

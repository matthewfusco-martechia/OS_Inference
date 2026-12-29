"""Aggregate-only test of a same-request, same-tile reuse hypothesis. No dispatch."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

SOURCE = Path(__file__).resolve().parents[1] / "ProjectFreshStrategy/prefix.py"
PIN = "55b3e02bdc429e20fd8126e718e16a3758a4635bec0409ecc31ca104916094ad"
WIDTH = {8192: 2048, 32704: 2044}
TILE = 64
# Both the post-norm input and output before adding this row's residual.
SLOT = TILE * 5120 * 2 * 2
MIB = 1 << 20


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def archive():
    check(SOURCE.is_file() and not SOURCE.is_symlink() and
          sha256(SOURCE.read_bytes()).hexdigest() == PIN, "unverified census helper")
    parent = runpy.run_path(str(SOURCE))
    return parent["inputs"](), parent


def sample(row, k):
    """Same columns as count-01. Sparse toy rows have implicit positive zeros."""
    return tuple(row.get(1+j*(k//8), 0) for j in range(8))


def toy(i, swap=False):
    """Exact, sparse affine4 example. Each product has at most one nonzero term."""
    # 16 * 1 gate gives SiLU rounded to BF16 16. Up selects channels 2 and 1.
    a, b = 0x3f80, 0x3f81
    post = {0:a, 1:0x3800+i, 2:b if swap else a, 3:a if swap else b}
    # Multiply finite normal BF16 words by 16 exactly, then down[0] by 1/16.
    active = {0:post[2]+0x200, 1:post[1]+0x200}
    return (sample(post,5120), sample(active,17408)), post, active[0]-0x200


def witness():
    """Three second-chunk possibilities with the same per-site distinct counts."""
    a = [toy(i) for i in range(TILE)]
    rows = {}
    for label,b in (("equal",a), ("disjoint",[toy(i+TILE) for i in range(TILE)]),
                    ("collision",[toy(i,True) for i in range(TILE)])):
        check(all(len({r[0][site] for r in b}) == TILE for site in (0,1)), "nonunique tag")
        rows[label] = dict(both_tags_agree=sum(x[0]==y[0] for x,y in zip(a,b)),
                           full_inputs_agree=sum(x[1]==y[1] for x,y in zip(a,b)),
                           down_word_changes=sum(x[2]!=y[2] for x,y in zip(a,b)))
    return rows


def tag_upper(before, now):
    """Transient necessary test only. A row carries the two 8-word tags from sites 7 and 9."""
    count = len(before)
    check(count == len(now) and count > 0 and count % TILE == 0, "complete tiles only")
    for batch in (before, now):
        for row in batch:
            check(len(row) == 2 and all(len(tag) == 8 for tag in row)
                  and all(type(w) is int and 0 <= w < 65536 and w & 0x7f80 != 0x7f80
                          for tag in row for w in tag), "invalid BF16 tag")
    return sum(all(all(tuple(a)==tuple(b) for a,b in zip(before[j],now[j]))
                   for j in range(i, i + TILE))
               for i in range(0, count, TILE))


def costs(n, data, parent):
    """Units are 32nds of an instrumented nanosecond. No activation-only credit."""
    w = WIDTH[n]
    within, profile_ns, rows = parent["census"](n, data)
    # census() proves these command intervals do not overlap one another.
    charge = Counter()
    # Keep command starts/ends intact. Stage 7 at 32K already includes activation.
    for r in rows:
        if r[2] in (7,9) and r[0]>0 and r[3]==w:
            charge[r[0],r[1]] += r[8]-r[7]
    check(len(charge) == 39*(n//w-2) and min(charge.values()) > 0, "alignment")
    return within, profile_ns*32, charge


def count_screen(n, charge, total, counts):
    """Future rejection-only counts [chunk,layer,matching full tiles], no raw tags."""
    sites = [(c,l) for c in range(1,n//WIDTH[n]-1) for l in range(39)]
    check(type(counts) is list and len(counts)==len(sites) and set(charge)==set(sites),
          "missing site")
    units = 0
    for row, key in zip(counts,sites):
        check(type(row) is list and len(row)==3 and all(type(i) is int for i in row)
              and tuple(row[:2])==key and 0<=row[2]<=WIDTH[n]//TILE, "wrong count")
        units += row[2]*charge[key]
    return dict(upper_pct=round(100*units/total,5), below_three=100*units<3*total,
                eligible_for_reuse=False)


def minimum(values, target):
    """Optimistically give the most expensive saves first."""
    for i,v in enumerate(sorted(values,reverse=True),1):
        target -= v
        if target <= 0:
            return i
    return None


def analyze(n, data, parent):
    within, total, charge = costs(n,data,parent)
    ac = data[parent["AC"]]["lengths"][str(n)]
    current,original = (F(str(ac["mean_s"][x])) for x in ("current","original"))
    peak = math.ceil(ac["peak_gib"]["current"] * 1024*MIB)
    blocks = WIDTH[n]//TILE
    slots = [sum(v for (_,l),v in charge.items() if l==i)
             for i in range(39) for _ in range(blocks)]
    hits = [v for v in charge.values() for _ in range(blocks)]
    check(sum(slots)==sum(hits), "mismatched credit")
    # Static (layer,block) slots may persist across adjacent pairs within this request.
    def best(payload):
        limit = max(0,min(payload//SLOT,len(slots)))
        return round(100*sum(sorted(slots,reverse=True)[:limit])/total,5)
    def goal(fraction):
        need = total*fraction
        count = minimum(hits,need)
        return dict(current_pct=round(float(100*fraction),5), min_hit_tiles=count,
                    min_hits_pct=None if count is None else round(100*count/len(hits),5),
                    min_static_slots=minimum(slots,need))
    return dict(current_s=float(current),original_s=float(original),profile_ns=total//32,
                within_chunk_upper_pct=round(within,5), distinct_contextual_sites=(39*4-1)*(n//WIDTH[n]),
                cross_chunk_observed=None, sampled_peak_bytes=peak,
                matched_shape_pairs=n//WIDTH[n]-2, slots=len(slots), payload_bytes=len(slots)*SLOT,
                eligible_tiles=len(hits), all_hit_upper_pct=best(len(slots)*SLOT),
                upper_pct_with_64_MiB_payload=best(64*MIB),
                additive_peak_stress_upper_pct=best(12*1024*MIB-1-peak),
                # Read both full input tiles for every comparison. Excludes refresh and output.
                all_comparisons_input_bytes=len(hits)*SLOT,
                tag_payload_bytes=blocks*TILE*39*2*8*2,
                current3=goal(F(3,100)), current3_with_1pct_overhead=goal(F(4,100)),
                original30=goal(1-F(7,10)*original/current),
                original60=goal(1-F(4,10)*original/current))


def report():
    data,parent=archive()
    return dict(scope="same request adjacent full chunks, same lane, FFN before residual",
                device_trial=False, reuse_authorized=False, slot_bytes=SLOT, toy=witness(),
                lengths={str(n):analyze(n,data,parent) for n in WIDTH})


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))

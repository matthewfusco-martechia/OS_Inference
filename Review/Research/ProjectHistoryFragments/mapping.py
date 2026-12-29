"""Integer-only layout and dispatch proof plus a measured-time sensitivity, no SDK."""
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGET = "4fc8fa1ac651faafb2c5abbcde1ee3626e71e80530241186263f2a80a2401b27"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def cases():
    for n, width in ((8192, 2048), (32704, 2044)):
        for start in range(width, n - 1, width):
            yield n, start, min(width, n - 1 - start), ((n + 64 + 1024 + 511) // 512) * 512


def destination(value, r, h, c):
    """Producer. Output is a BF16 word index from the beginning of the plane."""
    s, sub = divmod(c, 16)
    u, z = divmod(sub, 4)
    y, j = r & 15, (r >> 4) & 1
    lane = ((y & 3) << 1) | ((y & 4) << 2) | (u & 1) | ((u & 2) << 2)
    frag = 4 * (s >> 1) + 2 * j + (s & 1) if value else 2 * s + j
    return (r // 32 * 8 + h) * 4096 + (32 * frag + lane) * 8 + (y >> 3) * 4 + z


def from_consumer(value, word):
    """Inverse via native get_coord and the order of the actual MMA calls."""
    slab_head, local = divmod(word, 4096)
    slab, h = divmod(slab_head, 8)
    f, n = divmod(local, 256)
    lane, e = divmod(n, 8)
    if value:
        pair, residue = divmod(f, 4)
        ik, side = divmod(residue, 2)
        row0, col0 = 16 * ik, 32 * pair + 16 * side
    else:
        idx, side = divmod(f, 2)
        row0, col0 = 16 * side, 16 * idx
    qid = lane >> 2
    fm = (qid & 4) | ((lane >> 1) & 3)
    fn = ((qid & 2) | (lane & 1)) * 4
    return slab * 32 + row0 + fm + (e // 4) * 8, h, col0 + fn + e % 4


def verify_slab(value, offset=destination):
    slots = bytearray(32768)
    for r in range(32):
        for h in range(8):
            for c in range(128):
                w = offset(value, r, h, c)
                require(0 <= w < len(slots) and not slots[w], "write alias or overflow")
                require(from_consumer(value, w) == (r,h,c), "fragment order")
                require(offset(value, r + 32, h, c) == w + len(slots), "slab pitch")
                if c % 4 == 0:
                    require(2*w % 8 == 0 and w+3 == offset(value,r,h,c+3), "misaligned half")
                slots[w] = 1
    require(all(slots), "hole")
    # A 16-byte-aligned base suffices for every fragment, in every slab.
    require(all((w*2) % 16 == 0 for w in range(0,len(slots),8)), "misaligned load")
    return sum(slots)


def footprint():
    totals = dict(long_visits=0, long_past_visits=0, words=0, packed_words=0, shapes=0)
    seams = set()
    for n, start, m, cap in cases():
        end = start+m
        slabs = start//32
        require(end <= cap <= 131072 and slabs*32 <= start < (slabs+1)*32, "capacity")
        # Last actual compressed word, coefficient and live word. Physical
        # capacity is independent of the logical seam and current length.
        src = ((7*cap+start-1)*8 + 7)*2 + 1
        require(src < cap*128 and (src >> 3) < cap*16, "cache pitch")
        require(slabs*32768 == (slabs*32)*1024 <= start*1024, "suffix overlap")
        require(end*1024 <= 2**31-1, "address width")
        totals["shapes"] += 1
        totals["words"] += end*2048
        totals["packed_words"] += slabs*65536
        seams.add(start%32)
        for q in range(0,m,64):
            limit = min((end+31)//32, (q+start+95)//32)
            visible = min(limit,(q+start)//32,end//32)
            require(limit == (start+min(q+64,m)+31)//32, "causal limit")
            require(0 < slabs <= visible <= limit and q+48 < m, "nonuniform body")
            require(visible*32 <= start+q and (limit-1)*32 < end, "masked edge")
            # Three contiguous half-open intervals [0,slabs), [slabs,visible)
            # and [visible,limit) partition the original traversal.
            if n == 32704:
                totals["long_visits"] += limit*39*40
                totals["long_past_visits"] += slabs*39*40
    require(seams == set(range(0,32,4)), "insufficient seam coverage")
    fragments = totals["long_past_visits"]*128*32
    return dict(totals, long_vec8=fragments, long_logical_vec4_before=2*fragments,
                long_logical_bytes_either=16*fragments, seam_residues=sorted(seams))


def sensitivity(saving=0.10):
    """Proxy only. Apply a fraction of the combined stage to the exclusive interval."""
    data = (HERE.parent/"ProjectAttentionBudget"/"report.json").read_bytes()
    require(sha256(data).hexdigest()==BUDGET,"attention budget changed")
    b = json.loads(data)
    current, old = b["ac_current_s"], b["ac_original_s"]
    transfer = current/b["dictionary_profile_s"]
    share = transfer*b["combined_with_converter_s"]["exclusive"]
    require(saving <= 1,"invalid fraction")
    return dict(assumed_fraction=saving, combined_exclusive_transfer_s=share,
                current_s=current, possible_change_s=saving*share, projected_s=current-saving*share,
                observed_new_prompt_saving_s=None,
                required_frac={str(p):(current-(1-p/100)*old)/share for p in (30,60)},
                scope="Proxy only. Assume proportional exclusive time, no extra overlap or new overhead.")


def prove():
    return dict(verified_words_per_slab={k:verify_slab(k=="V") for k in ("K","V")},
                **footprint(), at_ten_percent=sensitivity())


if __name__=="__main__":
    print(json.dumps(prove(),indent=2,sort_keys=True))

"""Offline scalar diagnostic. Read only pinned public code and a redacted aggregate."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
PINS = {
    "RelayRoles/fixture.hpp": "56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84",
    "RelayRoles/roles.mm": "7aaee5bad404b2f0e4ead149544fc5ed62405cd52063c5090afda7dc8f436211",
    "RelayRoles/control.py": "f440d174ec294b07b3dcd565e1a8f95402f68f628fe661575c6a9dab826e1d6c",
    "RelayWitness/source.py": "d0e8eaf8004ccc56c5ddf667cacf8c4470e436f538345501a682d5bc67e4c0cb",
    "RelayOrder/order.py": "bb24693dbdb0c567a17679e88f76d6c926ac44b311cb3f42b10f494c089b979b",
}
GENERATED = {
    "RelayRoles/control.py": ("source", "cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca"),
    "RelayWitness/source.py": ("source", "bd3423cebf1c3a45022fcdeceadb6bf263f59738d074ff46cc2a26882b3e9a24"),
    "RelayOrder/order.py": ("generate", "c808497644be333e661404afafd55db67ac1c9dc9cc837fc416dc2e7034be09c"),
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def provenance():
    for name, pin in PINS.items():
        path = HERE.parent/name
        need(sha256(path.read_bytes()).hexdigest() == pin, name)
        if name in GENERATED:
            func, expected = GENERATED[name]
            text = runpy.run_path(str(path))[func]()
            need(sha256(text.encode()).hexdigest() == expected, "generated " + name)


def mix(v):
    v = (v ^ (v >> 16)) * 0x7feb352d & 0xffffffff
    v = (v ^ (v >> 15)) * 0x846ca68b & 0xffffffff
    return v ^ (v >> 16)


def nearest_bf16(n):
    """All fixture weights here are signed integers in units of 2^-16."""
    step = 1 << max(0, abs(n).bit_length()-8)
    q, r = divmod(abs(n), step)
    up = 2*r > step or (2*r == step and q % 2 == 1)
    return (-1 if n < 0 else 1) * (q+int(up)) * step


def first_panel(m, n):
    # Query seed 1. Both operands start at the first element of the K axis.
    x = [mix(5120*m + k + 1234567) % 255 - 127 for k in range(16)]
    h = mix(80*n + 98627)
    s = 129 + (h & 63)
    b = -8 * (128 + ((h >> 6) & 63))
    words = [mix(640*n + j + 12711111) for j in (0, 1)]
    q = [(word >> shift) & 15 for word in words for shift in range(0, 32, 4)]
    w = [nearest_bf16(s*t + b) for t in q]
    products = [v*t for v,t in zip(x,w,strict=True)]
    bound = sum(map(abs,products))
    need(bound < 2**24, "FP32 exactness bound")
    value = sum(products)
    word = struct.unpack("<I",struct.pack("<f",value / 2**23))[0]
    return dict(x_2m7=x, codes=q, weight_2m16=w, sum_2m23=value,
                abs_sum_2m23=bound, scalar_fp32=f"{word:08x}")


def unique(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate key")
    return dict(pairs)


def record():
    return json.loads((HERE/"record.json").read_bytes(),object_pairs_hook=unique)


def validate(data):
    # Do not accept booleans as integer exits or turn absent observations into zeros.
    def equal(actual, expected):
        return json.dumps(actual,sort_keys=True,allow_nan=False) == json.dumps(expected,sort_keys=True,allow_nan=False)
    need(set(data)=={"order","roles","decision","service_run","timing_eligible"} and
         data["service_run"] is False and data["timing_eligible"] is False and
         data["decision"]=="retired", "decision")
    m,n,k = 128,64,128
    order = dict(attempt="06",shape_mnk=[m,n,k],passes=3,coefficients=n*k,
                 prefixes=m*n*(k//16),final_fp32=2*m*n,final_bf16=3*m*n,
                 samples=2,sampled_peak_bytes=71893592,contained=True,
                 exits=dict.fromkeys(("wrapper","supervisor","child","reap"),0),
                 original_verifier_run=False,independent_replay="passed")
    need(equal(data["order"],order),"order scope or verification")
    m,n,k = 2048,5120,5120
    failure = dict(role="query",shape_mnk=[m,n,k],first_column=0,stripe_width=32,
                   coefficients_checked=32*k,completed_roles=0,comparison="prefix",byte_index=0,
                   control_byte="80",relay_byte="a0",complete_fp32_words_retained=False,
                   startup_bytes=1966488,next_poll=dict(total_only=True,all_zero=True,mapped_file=False),
                   cleanup_probe="EPERM",supervisor_exit=1,child_exit=None,contained=None,
                   sampled_peak_bytes=None)
    need(equal(data["roles"],failure),"failure scope or evidence")
    result = first_panel(0,0)
    need(result["scalar_fp32"][-2:]==failure["relay_byte"]!=failure["control_byte"],"byte attribution")
    counts = Counter(first_panel(r,c)["scalar_fp32"][-2:] for r in range(16) for c in range(32))
    result["scalar_tile_low_bytes"] = dict(counts)
    return result


if __name__=="__main__":
    provenance()
    print(json.dumps(validate(record()),sort_keys=True))

"""Strict geometry replay for one already reviewed 32K edit. No launcher."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "Review/Research"
PINS = {
    "ProjectRestorePitch/pitch.py": "4834d16132006cf12fce82ffc090434d915283bef6e4ab0b08f61bd93371cad5",
    "ProjectRestoreChatPitch/ledger.py": "73a056feef2a0f90de02f31168de7dbeb05960ba3808a23b451436b3c8b0d735",
    "ProjectRestoreChatPitch/Owners.cpp.in": "704b1e4bc140bba69723a328242fb4592c6ee69ab6e2ce2748e5c84d2d10fd99",
    "ProjectSharedKeys/Append.swift.in": "18403151971e3752acdaf9e94b457409a865c66ce18c30a634a4f3f830ab30b3",
}
PAGE, CAP = 16_384, 2560 << 20
MATCH, N, REQUEST = 16_352, 32_704, 64
OLD, COMPACT = 16_896, 16_448
HEADS, LAYERS = 8, 40
WIDTHS = (64,8,8,64,4,4)
U64 = (1 << 64) - 1


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def uint(n):
    require(type(n) is int and 0 <= n <= U64, "integer range")
    return n


def source(root=ROOT):
    for key,h in PINS.items():
        path = root / key
        require(path.resolve(strict=True) == path and path.is_file() and
                sha256(path.read_bytes()).hexdigest() == h, "source drift")
    ledger = runpy.run_path(str(root / "ProjectRestoreChatPitch/ledger.py"))
    g = ledger["G"]
    witness = g["reference"]()
    require((g["N"],g["MATCH"],g["PUBLIC"],g["OUT"],g["AGENT"],g["OLD_PITCH"],
             g["PAGE"],g["LIMIT"],g["widths"]()) ==
            (N,MATCH,30660,REQUEST,N-MATCH+REQUEST,OLD,PAGE,CAP,WIDTHS),
            "wrong scope")
    require(witness["k32_restore_observed"] is False and witness["k32_row_bytes"] == 48640 and
            witness["g64_failed_controls"] == ["fresh-a","fresh-edited-a","fresh-edited-b"],
            "changed prior outcome")
    return ledger,witness


def shape(pitch):
    require(uint(pitch) in (16384,16416,16448,16512,16640,16896,2560), "shape")
    return [dict(row_bytes=w, head_bytes=pitch*w, logical_bytes=HEADS*pitch*w,
                 rounded_bytes=PAGE*((HEADS*pitch*w+PAGE-1)//PAGE)) for w in WIDTHS]


def bank(pitch, *, spare):
    require(type(spare) is bool and (pitch != 16384 or not spare), "mapping is fixed")
    return LAYERS*sum(r["rounded_bytes"] + PAGE*spare for r in shape(pitch))


def bounds(a, b, *, other=0, cap=CAP):
    """Worst bank sizes for this isolated calculation. Never grants admission."""
    require(uint(a) in (OLD,COMPACT) and uint(b) in (OLD,COMPACT), "unsupported agent")
    require(0 < uint(cap) <= CAP, "ceiling")
    components = dict(mapped=bank(16384,spare=False), a=bank(a,spare=True),
                      b=bank(b,spare=True), retained=bank(2560,spare=True),
                      reserve=bank(2560,spare=True), other=uint(other))
    total = uint(sum(components.values()))
    return dict(a_pitch=a,b_pitch=b,components=components,total=total,
                room=cap-total,within_kv_only=total<=cap)


def report():
    ledger,history = source()
    stock = ledger["report"]()["methods"]
    plans = [bounds(a,b) for a in (COMPACT,OLD) for b in (COMPACT,OLD)]
    require(plans[-1]["total"] == stock["stock"]["stock_max"]["unknown_all"],
            "registered stock mismatch")
    require(plans[0]["room"] > 0 and all(p["room"] < 0 for p in plans[1:]),"layout fence")
    require((N-1)//2044 == 15 and 8*2044 == MATCH and N-MATCH+REQUEST-1 == 16415,
            "wrong decode extent")
    # A private branch is immutable once committed. No speculative credit
    # for its release when another full-sized private branch replaces it.
    duplicate = bounds(COMPACT,COMPACT,other=bank(COMPACT,spare=True))
    shortest = N-MATCH+REQUEST
    require(shortest <= COMPACT < shortest+64 and COMPACT % 64 == 0,
            "not the smallest complete 64-row tile")
    meta = sum(r["rounded_bytes"]-r["logical_bytes"] for r in shape(COMPACT))*LAYERS
    return dict(schema=1,precision="affine4 K32/V64", previous=history,cap=CAP,
                private_prompt=N-MATCH,private_active=shortest-1,private_capacity=COMPACT,
                pages_per_bank=bank(COMPACT,spare=False)//PAGE,
                code_and_metadata=shape(COMPACT), end_padding_per_bank=meta,
                cases=plans,replacement_while_retained=duplicate,
                comparison_only={str(n):bank(n,spare=True)
                                 for n in (16416,16448,16512,16640,16896)},
                measured_device_peak=None,authorized=False,release_qualified=False)


if __name__ == "__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))

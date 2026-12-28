"""Can a cheap packed dot defer affine4 conversion? CPU arithmetic and frozen records only."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from math import gcd, isfinite
from pathlib import Path
from struct import pack, unpack

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "Research/ProjectAmdahl/report.json": "13aef60c51546760862a0799d37a122f3b35dd634a3c148f03ddef60d74c0216",
    "Research/ProjectBlockBudget/report.json": "9ceb6b9f157db1d019760cbd2321d499742683f890d350b6e9bbf4ad16404964",
    "scripts/first_read/m5_packed_source.py": "3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_unified_fusion_source.py": "113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
}
PRODUCERS = "856e5522613bb558ac2d687e4b0730686eee6f18c8722e26bc3f59564e279eea"
WIDTHS = "646fb88b58d3daa7fb2d06cfa463e4b47e5dabac3a4ae553dd3d6e41a96bb794"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, digest):
    check(path.is_file() and not path.is_symlink(), "Missing regular file")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "Changed source or evidence " + path.name)
    return raw


def f32(x):
    return unpack(">f", pack(">f", x))[0]


def bf(x):
    """Round binary32 to BF16, nearest even, for the finite test values here."""
    check(isfinite(x), "Nonfinite scalar")
    word = unpack(">I", pack(">f", x))[0]
    rounded = (word + 0x7fff + ((word >> 16) & 1)) >> 16
    return unpack(">f", pack(">I", rounded << 16))[0]


def levels(m, r):
    # A 64-element row can contain four copies of these 16 BF16 source
    # values. Reconstruct the positive-edge, unclamped branch of the
    # pinned MLX quantizer. Every source code is far from a half-tie.
    check(128 <= m <= 255 and 8 <= r <= 15, "Unsupported test extrema")
    b = m / 128
    x = [bf(b * (r-i) / r) for i in range(16)]
    step = f32(f32(max(x)-min(x))/15)
    check(max(x) == b and abs(min(x)) <= b and step > 0.01 and
          abs(f32(b/step) - r) < 0.1, "Unexpected edge or scale")
    raw = f32(-b/r)
    check(all(abs(f32(f32(w-b)/raw)-q) < 0.1 for q, w in enumerate(x)), "Unattainable code")
    s = bf(raw)
    # Both lower and upper nibbles use the same effective scale. Multiplying
    # by 1/16 and restoring the factor 16 is exact on this normal range.
    values = [bf(f32(f32(s*q)+b)) for q in range(16)]
    return s, b, values


def signature(x, q):
    check(len(q) == len(x) == 16, "K16 required")
    return [sum(x), sum(a*c for a, c in zip(x, q)),
            *(sum(a*((c >> i) & 1) for a, c in zip(x, q)) for i in range(4))]


def witness():
    s, b, values = levels(128, 15)
    q = [0, 1, 14, 15] + [0]*12
    a, z = [1, -1] + [0]*14, [0, 0, 1, -1] + [0]*12
    stats = signature(a, q)
    check(stats == signature(z, q), "Not a collision")
    # Two exactly representable products and one exact addition per row.
    y = [sum(v*values[i] for v, i in zip(x, q)) for x in (a, z)]
    check(y[0] != y[1] and y == list(map(bf, y)), "Expected distinct BF16 outputs")
    return dict(scale=s, bias=b, codes=q[:4], active_rows=[a[:4], z[:4]],
                shared_sum_dot_and_four_bits=stats, exact_outputs=y,
                after_dot=s*stats[1]+b*stats[0], minimum_remap_bits=grid_bits(values))


def grid_bits(values):
    # A single scalar affine grid spanning these values needs at least
    # range/gcd integer intervals. All entries here are exact multiples of 2^-11.
    integers = [int(v*2048) for v in values]
    check([n/2048 for n in integers] == values, "Unexpected denominator")
    step = gcd(*(v-integers[0] for v in integers))
    check(step > 0, "Constant group")
    return ((max(integers)-min(integers)) // step).bit_length()


def rank(table):
    pivots = {}
    for row in table:
        v = list(map(Fraction, row))
        for j in range(len(v)):
            if not v[j]:
                continue
            if j not in pivots:
                pivots[j] = [x/v[j] for x in v]
                break
            v = [x-v[j]*y for x, y in zip(v, pivots[j])]
    return len(pivots)


def stress():
    # Include 24 calibration examples in the rank proof. Larger sweep only
    # counts grid widths, with no assumption about weight distributions.
    basis, hist = [], {}
    for m in range(128, 256):
        for r in range(8, 16):
            table = levels(m, r)[2]
            if m <= 130:
                basis.append(table)
            bits = str(grid_bits(table))
            hist[bits] = hist.get(bits, 0) + 1
    return dict(matrix_rows=len(basis), matrix_columns=16, rational_rank=rank(basis),
                minimum_grid_bits_histogram=hist,
                resident_12bit_ffn_bytes=39*3*5120*17408*12//8)


def coverage(target, eligible_seconds, speed):
    check(target > 0 and eligible_seconds > 0 and speed > 1, "Invalid coverage model")
    fraction = target/(eligible_seconds*(1-1/speed))
    return dict(required_time_fraction=fraction, feasible_even_at_full_coverage=fraction <= 1,
                illustrative_independent_group_rate=fraction**(1/64) if fraction <= 1 else None,
                remaining_s_at_full_coverage=max(0, target-eligible_seconds*(1-1/speed)))


def budget(ac, block, n):
    # Use the paired AC residual controls. Transfer only the exclusive
    # shares of the separate AC dictionary trace. Never add nested shares.
    observed = ac["baselines"]["epilogue-" + n]
    current, original = observed["current_s"], observed["original_s"]
    profile_ns = round(ac["profile"]["ac_profile_s"]*1e9)
    ffn = current*block["measured_clocks"]["ffn"]["command_exclusive_ns"]/profile_ns
    projections = current*ac["profile"]["groups"]["projections"]["share"][1]
    check(0 < ffn < projections < current < original and
          ac["profile"]["ac_profile_s"] == block["profile_ttft_s"] and
          0 <= profile_ns - block["prompt_window_ns"] < 50000, "Control drift")
    targets = {}
    for reduction in (30, 60):
        needed = current - original*(1-reduction/100)
        targets[str(reduction)] = dict(required_s=needed, double_ffn=coverage(needed, ffn, 2),
                                       quadruple_projections=coverage(needed, projections, 4))
    return dict(ac_original_s=original, ac_current_s=current, modeled_ffn_s=ffn,
                modeled_projection_s=projections, profile_minus_window_ns=profile_ns-block["prompt_window_ns"],
                goals=targets)


def verify_optional(cycle, width):
    if cycle:
        path = cycle / "docs/prefill/project-cycle2/evidence/prod-01/verified.json"
        data = json.loads(read(path, PRODUCERS))
        check(data["all_exact"] and data["checked_warm_and_measured_outputs"] == 480
              and data["advance_lengths"] == [] and all(
                  item["stats"]["all"]["wins"] == 0 and item["stats"]["all"]["saved_pct"] < -10
                  for item in data["lengths"].values()), "Producer result")
    if width:
        text = read(width / "Research/ProjectNativeWidths/stage.py", WIDTHS)
        check(b"write(keys, 0, 32)" in text and b"write(keys, 0, 64)" in text and
              b'files[bridge] = attention(' in text, "Missing K width controls")


def report():
    a, b, packed, fused = [read(ROOT / name, pin) for name, pin in INPUTS.items()]
    check(b"vec<T,4>(s * float4(lo & mask) + b)" in packed and
          b"static_cast<bfloat16_t>(Dtile.frag_at" in fused, "Arithmetic anchors")
    ac, block = [json.loads(raw)["lengths"] for raw in (a, b)]
    return dict(witness=witness(), stress=stress(),
                ac_scenarios={n: budget(ac[n], block[n], n) for n in ("8192", "32704")},
                scope="Synthetic coefficients. G64 profile transfer only. No checkpoint distribution, "
                      "hardware limit, K32 measurement or promotion implied.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, help="Optionally verify the separate prod-01 evidence")
    parser.add_argument("--width", type=Path, help="Optionally verify the native-width generator")
    args = parser.parse_args()
    verify_optional(args.cycle, args.width)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))

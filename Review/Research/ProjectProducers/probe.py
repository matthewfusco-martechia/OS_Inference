"""One M5 experiment. Four SIMD groups consume BF16 tiles while two stage affine4."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PALETTE = HERE.parent / "ProjectPalette"
PROBE = "producersprobe"
PINS = {
    "probe.py": "8ebb83a5e3e328beffa9fa475c4cf86c0ce6a38087aa29e1e4668e411a70acc4",
    "Palette.swift": "f0f0cb7d81263a3dba49831876c0c0715919511ea2cf4dae6c8ee9b9a5688f64",
}
HEADER = "545590ab95ba2260debefdcaac680088ef194dd7aef914effa5a524b8f6aad11"
for name, pin in PINS.items():
    path = PALETTE / name
    if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Changed prior driver " + name)

palette = runpy.run_path(str(PALETTE / "probe.py"))
base = palette["base"]
check, read, digest, parse, encode, once, literal = [
    palette[k] for k in ("check", "read", "digest", "parse", "encode", "once", "literal")]
BUILD = base["BUILD"].replace(b"bin=devicematrix", b"bin=producersprobe")
check(BUILD.count(b"bin=producersprobe") == 1, "Study target")
BASIS_POINTS = {"8192": 449, "32704": 619}


def specialize(original, fused):
    """Modify only thread ownership and the order of the RHS work."""
    text = once(original, "(BM / SM) * SIMD_SIZE,", "2 * SIMD_SIZE,")
    if fused:
        # One 32-row panel from each matrix. Both start at loader row zero.
        text = once(text, "const bool upper = simd_gid >= 2u;",
                    "const bool upper = simd_gid == 5u;")
        text = once(text, "      simd_gid & 1u,\n      simd_lid);",
                    "      0u,\n      simd_lid);")
    else:
        # Two 32-row panels of one matrix. Form bounded pointers even on
        # non-loading lanes. The same applies to x pointers on loaders.
        text = once(text, "      simd_gid,\n      simd_lid);",
                    "      simd_gid & 1u,\n      simd_lid);")
    text = once(text, """  const int sm = SM * int(simd_gid);
  const int rows = min(SM, tile_rows - sm);""", """  static_assert(BM == 64 && SM == 16 && SIMD_SIZE == 32, "Four consumers");
  const bool is_loader_group = simd_gid >= 4u;
  const int sm = SM * int(simd_gid & 3u);
  const int rows = is_loader_group ? 0 : min(SM, tile_rows - sm);""")

    offset = " + panel_offset" if fused else ""
    init = "loader_w.store(Ws" + offset + ");"
    store = "loader_w.store(Ws + ((it + 1) & 1) * tile_size" + offset + ");"
    text = once(text, "  loader_w.fetch(0);\n  " + init,
                """  if (is_loader_group) {
    loader_w.fetch(0);
    """ + init + """
    if (BK < k_end) {
      loader_w.fetch(BK);
    }
  }""")
    text = once(text, "    if (more) {\n      " + store + "\n    }\n", "")
    text = once(text, """    if (more) {
      loader_w.fetch(k + BK);
    }""", """    if (is_loader_group && more) {
      """ + store + """
      if (k + 2 * BK < k_end) {
        loader_w.fetch(k + 2 * BK);
      }
    }""")
    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    check(text.count(barrier) == 2 and text.count("loader_w.store(") == 2
          and text.count("loader_w.fetch(") == 3
          and text.rindex(barrier) < text.index("if (rows <= 0)"), "Uniform barriers")
    return text


def make_header(packed, fusion):
    vector = literal(packed, "vector")
    name = "qmm_t_nax_staged_impl"
    i = vector.index("METAL_FUNC void " + name + "(")
    body = vector[vector.rindex("template <", 0, i):vector.index("\n}", i) + 2]
    single = "\n" + once(specialize(body, False), name, "oscilla_producer_single")
    fused = specialize(literal(fusion, "helper"), True)
    audit = once(fused, "    device U* y,",
                 "    device U* y,\n    device float* gateCheck, device float* upCheck,")
    active = "  NAXTile<bfloat16_t, 1, 2> active;"
    audit = once(audit, active, palette["AUDIT"] + active)
    result = "enum ProducerSource {\n"
    for key, text in (("single", single), ("fused", fused), ("audit", audit)):
        check('"""###' not in text and "\\###" not in text and "\0" not in text,
              "Unsafe Metal literal")
        result += '    static let ' + key + ' = ###"""\n' + text + '\n"""###\n'
    return (result + "}\n").encode()


def adapter():
    """Keep guards, locality order, shapes and dispatch of all controls."""
    swift = read(PALETTE / "Palette.swift", PINS["Palette.swift"]).decode()
    check(swift.count('"palette_') == 3, "Kernel names")
    swift = swift.replace('"palette_', '"producer_')
    for old, new in (
        ("width >= 128", "width >= 192"),
        ("64,64,72,128,64,4>", "64,64,72,64,64,4>"),
        ("int y = idx >> 1;", "int y = idx;"),
        ("int x = (idx & 1) * 32;", "int x = 0;"),
        ("i<32; i+=4", "i<64; i+=4"),
        ("header: PaletteSource.vector, ensureRowContiguous:",
         "header: M5PackedSource.vector, ensureRowContiguous:"),
        ("k/64*128,n/64,1), threadGroup: (128,", "k/64*64,n/64,1), threadGroup: (64,"),
        ('let result = audit ?', 'let routine = control ? "qmm_t_nax_staged_impl" : "oscilla_producer_single"\n'
                               '        let result = audit ?'),
        ("qmm_t_nax_staged_impl<", r"\(routine)<"),
        ("control ? M5PackedSource.vector : PaletteSource.vector",
         'M5PackedSource.vector + (control ? "" : ProducerSource.single)'),
        ("let op = control ?", "let threads = control ? 128 : 192\n        let op = control ?"),
        ("n/64*128,32,1), threadGroup: (128,", "n/64*threads,32,1), threadGroup: (threads,"),
        ("PaletteSource.vector + (audit ? PaletteSource.audit : M5UnifiedFusionSource.helper)",
         "M5PackedSource.vector + (audit ? ProducerSource.audit : ProducerSource.fused)"),
        ("n/32*128,32,1), threadGroup: (128,", "n/32*192,32,1), threadGroup: (192,"),
    ):
        swift = once(swift, old, new)
    check("Palette" not in swift, "Unexpected dependency")
    return swift.encode()


def manifest():
    original = base["manifest"]()
    files = dict(base["CONTROL"])
    files["Bench.swift"] = original["staged"]["Bench.swift"]
    files["Producers.swift"] = digest(adapter())
    files["ProducerSource.swift"] = HEADER
    files["build.sh"] = digest(BUILD)
    return dict(original, staged=files, frozen_driver=palette["PINS"], frozen_adapter=PINS,
                local={"probe.py": digest(read(HERE / "probe.py"))})


def generated(root):
    parent = base["generated"](root)
    files = {k: parent[k] for k in [*base["CONTROL"], "Bench.swift"]}
    files.update({"build.sh": BUILD, "Producers.swift": adapter(),
                  "ProducerSource.swift": make_header(files["M5PackedSource.swift"],
                                                     files["M5UnifiedFusionSource.swift"])})
    meta = manifest()
    check(meta["staged"] == {k: digest(v) for k, v in files.items()}, "Unexpected stage digest")
    files["manifest.json"] = encode(meta)
    return files


def layout(executable):
    return dict(base["layout"](executable), stage=manifest(), study="NAX 4 consumer + 2 producer",
                threads={"control": 128, "candidate": 192, "coefficient_audit": 64},
                primary="all", exploratory="block", minimum_saved_basis_points=BASIS_POINTS,
                clock="Host completion ns including packed loads, affine4, NAX, SwiGLU and sync",
                oracle="MLX BF16, packed FP32, fused accumulator audit and all mtx-02 MLX hashes",
                advance="480 exact results globally. Each length separately requires the all arm "
                        "threshold, >=3% exclusive proxy, >=4/6 wins incl >=2 full, both orders "
                        "faster and no primary MLX growth increase for any shape.")


def gate(result, rows, n, width, full, exact):
    """Twice each median is an integer sum of its two central observations."""
    key = str(n)
    length = result["lengths"][key]
    stats = length["stats"]["all"]
    length["passed"] = False
    if not stats["eligible"]:
        return
    total = [0, 0]
    by_first = [[0, 0], [0, 0]]
    growth_ok = True
    for row in rows:
        if row["m"] not in (width, width - 1):
            continue
        weight = full if row["m"] == width else 1
        series = row["times"]["all"]
        pairs = [series[i:i + 2] for i in range(2, 10, 2)]
        peak = [max(b for i, _, b in series if i == arm) for arm in (0, 1)]
        growth_ok &= peak[1] <= peak[0] and all(b > 0 for _, _, b in series)
        for arm in (0, 1):
            total[arm] += weight * sum(sorted(t for i, t, _ in series[2:] if i == arm)[1:3])
            for first in (0, 1):
                # Two pairs per order. Their sum is twice that order's median.
                by_first[first][arm] += weight * sum(t for pair in pairs if pair[0][0] == first
                                                      for i, t, _ in pair if i == arm)
    orders = {name: dict(weighted_control_ns=a/6, weighted_candidate_ns=b/6, saved_pct=100*(a-b)/a)
              for name, (a, b) in zip(("AB", "BA"), by_first)}
    order_ok = all(b < a for a, b in by_first)
    old, new = total
    check(old/6 == stats["weighted_control_ns"] and new/6 == stats["weighted_candidate_ns"],
          "Timing reconstruction")
    bound_ok = (old - new) * 10000 >= old * BASIS_POINTS[key]
    stats.update(by_order=orders, both_orders_faster=order_ok, no_extra_peak_mlx=growth_ok,
                 clears_block_minimum=bound_ok, minimum_saved_basis_points=BASIS_POINTS[key])
    length["passed"] = exact and stats["clears_threshold"] and order_ok and growth_ok and bound_ok


def summarize(raw, clock, pin):
    result = palette["summarize"](raw, clock, pin)
    rows = [parse(line) for line in raw.splitlines()]
    exact = result["all_exact"] and result["checked_warm_and_measured_outputs"] == 480
    for n, (width, full) in base["SPECS"].items():
        gate(result, rows, n, width, full, exact)
    passed = [int(k) for k, v in result["lengths"].items() if v["passed"]]
    return dict(result, advance_primary=bool(passed), advance_lengths=passed,
                scope="4 + 2 synchronized host ns. Real weights, synthetic activations. MLX growth "
                      "excludes process footprint. Exclusive AC wait extrapolation only. No release gate.")


def bind(name, **bindings):
    # Isolate new globals, keeping the original queue, SDK, clock, object
    # file, receipt and single-run protections byte-for-byte unchanged.
    f = base[name]
    return FunctionType(f.__code__, dict(f.__globals__, PROBE=PROBE, **bindings), f.__name__, f.__defaults__)


inputs = bind("inputs", generated=generated, layout=layout)
stage = bind("stage", generated=generated)
register = bind("register", inputs=inputs)
run = bind("run", inputs=inputs)
replay = bind("replay", layout=layout, summarize=summarize)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("stage", "register", "run", "replay"):
        sub = modes.add_parser(name)
        if name != "replay":
            sub.add_argument("root", type=Path)
        if name != "stage":
            sub.add_argument("out", type=Path)
        if name in ("run", "replay"):
            sub.add_argument("--pin", required=True)
        if name == "replay":
            sub.add_argument("--evidence")
    args = parser.parse_args()
    if args.mode == "stage":
        print(stage(args.root.resolve()))
    elif args.mode == "register":
        print(register(args.root.resolve(), args.out))
    else:
        if args.mode == "run":
            run(args.root.resolve(), args.out, args.pin)
        print(json.dumps(replay(args.out, args.pin, getattr(args, "evidence", None)),
                         indent=2, allow_nan=False))

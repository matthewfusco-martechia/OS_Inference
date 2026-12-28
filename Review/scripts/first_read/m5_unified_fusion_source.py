"""Extract the verified packedmore NAX product and specialize its two ends.

    python3 -I -B -S "$SRC/m5_unified_fusion_source.py" \
        packedmore/M5PackedSource.swift m5fusion/M5UnifiedFusionSource.swift

The scratch file contains only an additional helper. M5UnifiedFusion.swift
prepends the original vector header to it. Compile both with the same pinned
M5PackedSource.swift and M5UnifiedPair.swift.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


PIN = "af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b"


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected packedmore helper near " + old[:70])
    return text.replace(old, new)


# The verified loader maps two lanes to a row. Rebase the upper two
# SIMD groups to the up projection's row zero and move only their stores
# into rows 32..63 of each double-buffered panel. All SIMD groups still
# consume the full 64 rows for their two 16x32x16 matrix operations.
PANEL = r'''  static_assert(BM == 64 && SM == 16 && BK == 64 && BN == 64,
                "Expected four 16-row SIMD groups and 64-column panels");
  static_assert(bits == 4 && group_size == 64, "Expected affine4");
  const int y_col = tid.x * 32;
  const bool upper = simd_gid >= 2u;
  const int panel_offset = upper ? 32 * BK_padded : 0;
  const device uint32_t* w = upper ? up_codes : gate_codes;
  const device T* scales = upper ? up_scales : gate_scales;
  const device T* biases = upper ? up_biases : gate_biases;
'''


# Keep the intermediate casts from two separate BF16 projection outputs,
# then the exact activation boundaries from M5UnifiedFFN.swift. All 16
# elements per thread are paired in place, without a threadgroup exchange.
EPILOGUE = r'''  NAXTile<bfloat16_t, 1, 2> active;
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < 2; ++f) {
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < BaseNAXFrag::kElemsPerFrag; ++c) {
      const bfloat16_t g = static_cast<bfloat16_t>(Dtile.frag_at(0, f)[c]);
      const bfloat16_t u = static_cast<bfloat16_t>(Dtile.frag_at(0, f + 2)[c]);
      const auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
      const bfloat16_t s = (g < 0) ? e : 1 - e;
      const bfloat16_t activated = g * s;
      active.frag_at(0, f)[c] = activated * u;
    }
  }
  if (rows == SM) {
    active.store(y, N);
  } else {
    active.store_rows(y, N, short(rows));
  }
}
'''


def helper(source):
    vector = source.split('    static let vector = ###"""', 1)[1].split('"""###', 1)[0]
    entry = "METAL_FUNC void qmm_t_nax_staged_impl("
    if vector.count(entry) != 1:
        raise ValueError("Expected a single vector NAX implementation")
    start = vector.rindex("template <", 0, vector.index(entry))
    stop = vector.index("\n}\n", vector.index(entry)) + 3
    impl = vector[start:stop]
    impl = change(impl, entry, "METAL_FUNC void m5_gate_up_swiglu(")
    impl = change(impl, """    const device uint32_t* w,
    const device T* scales,
    const device T* biases,""", """    const device uint32_t* gate_codes,
    const device T* gate_scales,
    const device T* gate_biases,
    const device uint32_t* up_codes,
    const device T* up_scales,
    const device T* up_biases,""")
    impl = change(impl, "  const int y_col = tid.x * BN;\n", PANEL)
    impl = change(impl, "      simd_gid,\n      simd_lid);", "      simd_gid & 1u,\n      simd_lid);")
    impl = change(impl, "loader_w.store(Ws);", "loader_w.store(Ws + panel_offset);")
    impl = change(impl, "loader_w.store(Ws + ((it + 1) & 1) * tile_size);",
                  "loader_w.store(Ws + ((it + 1) & 1) * tile_size + panel_offset);")
    impl = change(impl, """  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
}
""", EPILOGUE)
    if (impl.count("BaseNAXFrag::mma(") != 1 or impl.count("loader_w.store(") != 2
            or impl.count("threadgroup_barrier(") != 2 or "Dtile.store" in impl
            or any(x in impl for x in ('"""###', "\\###", "\0"))):
        raise ValueError("Unexpected fusion source")
    return '\n#line 1 "M5UnifiedFusion.metal"\n' + impl


def stage(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Use the verified packedmore/M5PackedSource.swift")
    extra = helper(raw.decode())
    swift = (f"// Scratch only. Generated from packedmore {PIN}.\n"
             'enum M5UnifiedFusionSource {\n    static let helper = ###"""\n'
             + extra + '\n"""###\n}\n')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        f.write(swift)
    return {"packedmore_sha256": PIN, "helper_sha256": sha256(extra.encode()).hexdigest(),
            "output_sha256": sha256(swift.encode()).hexdigest(), "tile": [64, 32, 64],
            "threads": 128, "threadgroup_bytes": 2 * 64 * 72 * 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.source, args.output)))

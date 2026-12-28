"""Generate a local Swift header for M5Packed.swift from the pinned MLX checkout.

From pbench, with the generator under inputs/ and SRC pointing to the
research checkout's scripts/first_read directory, run

    python3 -I -B -S inputs/m5_packed_source.py inputs/M5PackedSource.swift --checkout "$SRC/../../.build/checkouts/mlx-swift"

Include inputs/M5PackedSource.swift and inputs/M5Packed.swift in the same
swiftc invocation as the probe. The generated file belongs in scratch only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


REVISION = "4838dd67987ffb10bfa75005cdf5f8766171d3e8"
MLX = "cfc675e9e59cb6ee29a647cf8fe87ef844eff879"
CHECKOUT = Path(__file__).resolve().parents[2]/".build/checkouts/mlx-swift"

# Specialize the staging step to affine4 groups of 64. The four lanes
# contain adjacent nibbles. Each word produces two contiguous BF16 vectors
# with no intermediate byte array. The next block stays in registers while
# the accelerator works on the current block. Preserve the original high
# nibble scale and Float arithmetic through the final rounding.
VECTOR_STORE = r"""
    static_assert(bits == 4 && group_size == 64 && BCOLS == 64, "affine4 only");
    threadgroup vec<T,4>* out4 =
        (threadgroup vec<T,4>*)(dst + bi * dst_ld + bj * pack_factor);
    const float sk = float(scale);
    const float4 s = float4(sk, sk * 0.0625f, sk, sk * 0.0625f);
    const float4 b = float4(float(bias));
    const uint4 mask = uint4(15, 240, 15, 240);
    const uint4 lane = uint4(0, 0, 8, 8);
    STEEL_PRAGMA_UNROLL
    for (short u = 0; u < n_words; ++u) {
        const uint4 lo = uint4(raw[u]) >> lane;
        out4[2*u] = vec<T,4>(s * float4(lo & mask) + b);
        out4[2*u+1] = vec<T,4>(s * float4((lo >> 16) & mask) + b);
    }"""


def read_git(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
    ).decode("utf-8")


def preamble(checkout, name):
    path = "Source/Cmlx/mlx-generated/" + name + ".cpp"
    source = read_git(checkout, "show", REVISION + ":" + path)
    start, end = 'return R"preamble(', ')preamble";'
    if source.count(start) != 1 or source.count(end) != 1 or f"const char* {name}()" not in source:
        raise ValueError("Unexpected generated source " + path)
    return source.split(start, 1)[1].split(end, 1)[0]


def make_header(checkout):
    tree = read_git(checkout, "ls-tree", REVISION, "Source/Cmlx/mlx").split()
    if tree != ["160000", "commit", MLX, "Source/Cmlx/mlx"]:
        raise ValueError("Unexpected MLX submodule revision")
    # Match get_qmm_nax_kernel in the pinned Metal backend. MLXFast adds the
    # utils() preamble automatically in CustomKernel::eval_gpu.
    header = "".join(preamble(checkout, name) for name in
                     ("gemm_nax", "quantized_utils", "quantized_nax"))
    for symbol in ("struct BaseNAXFrag {", "struct QuantizedBlockLoaderStaged {",
                   "METAL_FUNC void qmm_t_nax_staged_impl("):
        if header.count(symbol) != 1:
            raise ValueError("Missing or repeated MLX definition " + symbol)
    if '"""###' in header or "\\###" in header or "\0" in header:
        raise ValueError("Cannot embed Metal preamble in a Swift literal")
    return header + '\n#line 1 "M5Packed.metal"\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkout", type=Path, default=CHECKOUT)
    args = parser.parse_args()
    header = make_header(args.checkout)
    start = header.index("struct QuantizedBlockLoaderStaged {")
    marker = "void store(threadgroup T* dst) const thread {"
    a = header.index(marker, start) + len(marker)
    b = header.index("\n  }\n};", a)
    if "dequantize<T, pack_factor, bits>" not in header[a:b] or b-a > 1400:
        raise ValueError("Unexpected affine4 stage")
    vector = header[:a] + VECTOR_STORE + header[b:]
    swift = (f"// Scratch only. Generated from mlx-swift {REVISION}.\n"
             'enum M5PackedSource {\n    static let header = ###"""\n'
             + header + '\n"""###\n    static let vector = ###"""\n'
             + vector + '\n"""###\n}\n')
    with args.output.open("x", encoding="utf-8") as out:
        out.write(swift)
    print(json.dumps(dict(mlx_swift=REVISION, mlx=MLX,
                          vector_sha256=hashlib.sha256(vector.encode()).hexdigest(),
                          header_sha256=hashlib.sha256(header.encode()).hexdigest(),
                          swift_sha256=hashlib.sha256(swift.encode()).hexdigest())))


if __name__ == "__main__":
    main()

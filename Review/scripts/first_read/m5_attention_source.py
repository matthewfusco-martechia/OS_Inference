"""Stage Qwen3-14B packed-history prompt attention for the M5 Pro.

    python3 -I -B -S "$SRC/m5_attention_source.py" inputs/M5AttentionSource.swift

Compile the generated Swift file only in the disposable benchmark. The local
checkout under qwen-prefill/.build is used by default. An alternate checkout
of the same pin can be supplied with --checkout. Optionally use --metal FILE
to generate a direct Metal entry point with the same arithmetic.

Use MLXFast.metalKernel with M5AttentionSource.inputs, .outputs, .body and
.header, ensureRowContiguous false and no template arguments. Launch (32,4,1)
threads per group and ceil(m/64) by 40 groups. Inputs are [1,H,m,128] BF16
Q, K, V with final stride one, then six contiguous physical cache arrays in
QuantizedKVCache.innerState() order, then [Int32(past)] and [Float(scale)].
Output is contiguous [1,m,40,128] BF16 as in the native NAX fast path.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


REVISION = "4838dd67987ffb10bfa75005cdf5f8766171d3e8"
MLX = "cfc675e9e59cb6ee29a647cf8fe87ef844eff879"
CHECKOUT = Path(__file__).resolve().parents[2] / ".build/checkouts/mlx-swift"
INPUTS = ["q", "currentK", "currentV", "keyCodes", "keyScales", "keyBias",
          "valCodes", "valScales", "valBias", "pastRows", "scaleIn"]
OUTPUTS = ["resultRows"]


def git(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
    ).decode()


def preamble(checkout, name):
    path = "Source/Cmlx/mlx-generated/" + name + ".cpp"
    src = git(checkout, "show", REVISION + ":" + path)
    start, end = 'return R"preamble(', ')preamble";'
    if src.count(start) != 1 or src.count(end) != 1 or f"const char* {name}()" not in src:
        raise ValueError("Unexpected MLX preamble " + name)
    return src.split(start, 1)[1].split(end, 1)[0]


def splice(text, start, stop, replacement=""):
    a = text.index(start)
    b = text.index(stop, a + len(start))
    return text[:a] + replacement + text[b:]


# Each of the 128 threads owns 32 consecutive channels of a single KV row.
# The affine4 calculation mirrors affine_dequantize, including the operand
# types of scale * digit + bias. The BF16 store precedes both NAX products.
PROLOGUE = r'''
#line 1 "M5CompressedAttention.metal"
template <typename T>
METAL_FUNC void m5_expand_32(
    const device uint* codes, const T scale, const T bias,
    threadgroup T* target) {
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 4; ++i) {
    const uint word = codes[i];
    vec<T, 8> values;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 8; ++j) {
      const uint8_t digit = (word >> (4*j)) & 15;
      values[j] = scale * digit + bias;
    }
    *(threadgroup vec<T, 8>*)(target + 8*i) = values;
  }
}

template <typename T, int Pitch>
METAL_FUNC void m5_packed_attention(
    const device T* q, const device T* currentK, const device T* currentV,
    const device uint* keyCodes, const device T* keyScales, const device T* keyBias,
    const device uint* valCodes, const device T* valScales, const device T* valBias,
    device T* resultRows, threadgroup T* panels,
    const int qL, const int capacity, const int qL_off, const float scale,
    const constant int64_t* qStrides, const constant int64_t* kStrides,
    const constant int64_t* vStrides, uint3 tid, uint simd_group_id, uint simd_lane_id) {
  using AccumType = float;
  constexpr int BQ = 64, BK = 32, BD = 128, BV = 128, WM = 4, WN = 1;
  constexpr bool do_causal = true, has_window = false;
  constexpr int window_size = 0;
  static_assert(Pitch >= BD && Pitch % 8 == 0, "Expected aligned KV rows");
  const int kL = qL_off + qL;
  const int NQ_aligned = qL / BQ, NK_aligned = kL / BK;
  const int NK = (kL + BK - 1) / BK;
  const int qL_rem = qL % BQ, kL_rem = kL % BK;
  const bool align_Q = qL_rem == 0, align_K = kL_rem == 0;
  const int head = int(tid.y) / 5;
  const device T* Q = q + tid.y * qStrides[1] + tid.x * BQ * qStrides[2];
  const device T* liveK = currentK + head * kStrides[1];
  const device T* liveV = currentV + head * vStrides[1];
  device T* O = resultRows + (tid.x * BQ * 40 + tid.y) * BV;
  threadgroup T* sharedK = panels;
  threadgroup T* sharedV = panels + BK * Pitch;
  const int lane = int(simd_group_id * 32 + simd_lane_id);
  const int tileRow = lane / 4, channel = (lane % 4) * 32;
  const int target = tileRow * Pitch + channel;
'''


PACKED_LOOP = r'''
  // Keep the 32-key reduction grid anchored to the start of the document.
  // A 2044-token chunk can start inside a tile. All four SIMD groups see
  // the same rounded prefix and full-precision suffix for that boundary.
  const int liveBlock = min(kb_lim, (qL_off + BK - 1) / BK);
  for (int kb = kb_start; kb < liveBlock; ++kb) {
    const int row = kb * BK + tileRow;
    if (row < qL_off) {
      const int physical = head * capacity + row;
      const int word = physical * 16 + channel / 8;
      const int group = physical * 2 + channel / 64;
      m5_expand_32(keyCodes + word, keyScales[group], keyBias[group], sharedK + target);
      m5_expand_32(valCodes + word, valScales[group], valBias[group], sharedV + target);
    } else {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 32; ++j) {
        sharedK[target+j] = row < kL ? liveK[(row-qL_off) * kStrides[2] + channel+j] : T(0);
        sharedV[target+j] = row < kL ? liveV[(row-qL_off) * vStrides[2] + channel+j] : T(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
'''


LIVE_LOOP = r'''
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // For wholly live blocks, use the native strided loads and tail handling.
  for (int kb = liveBlock; kb < kb_lim; ++kb) {
    const device T* K = liveK + (kb * BK - qL_off) * kStrides[2];
    const device T* V = liveV + (kb * BK - qL_off) * vStrides[2];
'''


def make_header(checkout):
    """Keep the pinned unsplit D=128 NAX score, softmax and value reductions."""
    tree = git(checkout, "ls-tree", REVISION, "Source/Cmlx/mlx").split()
    if tree != ["160000", "commit", MLX, "Source/Cmlx/mlx"]:
        raise ValueError("Unexpected pinned MLX submodule")
    src = preamble(checkout, "steel_attention_nax")
    # The MLXFast runtime supplies metal::utils(). Specialize function
    # constants for causal self-attention without a window, sinks or LSE.
    head = src[:src.index("constant bool align_Q [[function_constant")]
    ops = src.index("template <typename T>\nstruct TransformScale")
    head += src[ops:src.index("// clang-format off", ops)]
    start = src.index("  const metal::uniform<float> scale2 =", src.index(" void attention_nax("))
    stop = src.index("// Head-dim split attention kernel", start)
    fn = src[start:src.rindex("\n}", start, stop)]
    fn = splice(fn, "  if (has_sinks) {", "  int kb_lim =")
    fn = splice(fn, "  if (has_window) {\n    // The smallest k", "  const bool is_last_bq")
    fn = splice(fn, "    // Other masking as needed", "    // Do softmax")
    fn = splice(fn, "  if (save_lse && sn == 0)", "  // Store results")
    for field in ("scale", "NK", "NQ_aligned", "NK_aligned", "qL_off", "qL_rem", "kL_rem"):
        fn = fn.replace("params->" + field, field)
    fn = fn.replace("params->Q_strides[2]", "qStrides[2]")
    fn = fn.replace("params->O_strides[2]", "5120")
    before, rest = fn.split("  for (int kb = kb_start; kb < kb_lim; kb++) {")
    native, rest = rest.split("    // Prepare for next iteration")
    epilogue = rest[rest.index("  // Normalize output"):]

    # Replace only the K and V fragment loads in the history loop. Row
    # positions and masks still refer to the original unsplit key sequence.
    shared = splice(native, "          if (!align_K && is_last_k) {\n            Ktile.load_rows(",
                    "          stile_t::NAXFrag_t::mma(",
                    "          Ktile.template load<T, Pitch, 1>(sharedK + K_load_off);\n\n")
    shared = splice(shared, "          if (!align_K && is_last_k) {\n            Vtile.load_rows(",
                    "          otile_t::NAXFrag_t::mma(",
                    "          Vtile.template load<T, Pitch, 1>(sharedV + V_load_off);\n\n")
    for role in ("K", "V"):
        stride = f"params->{role}_strides[2]"
        shared = shared.replace(stride, "Pitch")
        native = native.replace(stride, role.lower() + "Strides[2]")
    result = (head + PROLOGUE + before + PACKED_LOOP + shared + LIVE_LOOP + native
              + "  }\n" + epilogue + "\n}\n")
    for unexpected in ("params->", "function_constant(", "has_sinks", "save_lse", "has_mask"):
        if unexpected in result:
            raise ValueError("Unresolved native attention parameter " + unexpected)
    for operation in ("stile_t::NAXFrag_t::mma(", "otile_t::NAXFrag_t::mma(",
                      "Stile.template row_reduce<SumOp>", "Stile.template row_bin_op<ExpSubOp>"):
        if result.count(operation) != 2:
            raise ValueError("Unexpected NAX reduction " + operation)
    return result


def make_body(pitch=136):
    return r'''
    threadgroup bfloat16_t panels[2 * 32 * PITCH];
    m5_packed_attention<bfloat16_t, PITCH>(
        q, currentK, currentV, keyCodes, keyScales, keyBias, valCodes, valScales, valBias,
        resultRows, panels, q_shape[2], keyCodes_shape[2], pastRows[0], scaleIn[0],
        q_strides, currentK_strides, currentV_strides, threadgroup_position_in_grid,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
'''.replace("PITCH", str(pitch))


def swift(header, body):
    if any(s in header + body for s in ('"""###', "\\###", "\0")):
        raise ValueError("Unsafe Swift literal")
    return (f"// Scratch only. Generated from mlx-swift {REVISION}.\n"
            "enum M5AttentionSource {\n"
            f"    static let inputs = {json.dumps(INPUTS)}\n"
            f"    static let outputs = {json.dumps(OUTPUTS)}\n"
            '    static let header = ###"""\n' + header + '\n"""###\n'
            '    static let body = ###"""\n' + body + '\n"""###\n}\n')


# Optional direct Metal entry point. The first 11 inputs and the single
# output use the same order as MLXFast. Buffers 12 and 13 carry the two
# shapes (int4 each), and buffers 14 through 16 the Q/K/V strides (long4
# each, in elements). Encode only after the producer has finished writing.
DIRECT = r'''
[[kernel, max_total_threads_per_threadgroup(128)]] void oscilla_attention_nax64(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* currentK [[buffer(1)]],
    const device bfloat16_t* currentV [[buffer(2)]],
    const device uint* keyCodes [[buffer(3)]],
    const device bfloat16_t* keyScales [[buffer(4)]],
    const device bfloat16_t* keyBias [[buffer(5)]],
    const device uint* valCodes [[buffer(6)]],
    const device bfloat16_t* valScales [[buffer(7)]],
    const device bfloat16_t* valBias [[buffer(8)]],
    const constant int* pastRows [[buffer(9)]],
    const constant float* scaleIn [[buffer(10)]],
    device bfloat16_t* resultRows [[buffer(11)]],
    const constant int* q_shape [[buffer(12)]],
    const constant int* keyCodes_shape [[buffer(13)]],
    const constant int64_t* q_strides [[buffer(14)]],
    const constant int64_t* currentK_strides [[buffer(15)]],
    const constant int64_t* currentV_strides [[buffer(16)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkout", type=Path, default=CHECKOUT)
    parser.add_argument("--pitch", choices=(128, 136, 144), type=int, default=136)
    parser.add_argument("--metal", type=Path)
    args = parser.parse_args()
    header, body = make_header(args.checkout), make_body(args.pitch)
    files = {args.output: swift(header, body)}
    if args.metal:
        if args.metal.resolve() == args.output.resolve():
            parser.error("Use separate Swift and Metal paths")
        files[args.metal] = preamble(args.checkout, "utils") + header + DIRECT + body + "}\n"
    if any(path.exists() for path in files):
        parser.error("Use fresh scratch output paths")
    for path, data in files.items():
        with path.open("x", encoding="utf-8") as out:
            out.write(data)
    print(json.dumps(dict(mlx_swift=REVISION, mlx=MLX, pitch=args.pitch,
                          files={p.name: hashlib.sha256(s.encode()).hexdigest()
                                 for p, s in files.items()})))


if __name__ == "__main__":
    main()

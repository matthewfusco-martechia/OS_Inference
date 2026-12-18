// EXP-0031: Metal device, command queue, runtime-compiled kernel library and pipeline cache (DESIGN.md s6).
// No MLX: everything here goes through Metal directly.
import Foundation
import Metal

/// Namespace for the kernel source strings (one family per file under Metal/).
public enum KernelSource {
    /// The full library source: prelude plus every kernel family.
    public static var all: String {
        [prelude, qmv, qmm, qmmRows, rmsNorm, rope, attention, attentionRows, elementwise, embedding, argmax, handoffCopy].joined(separator: "\n")
    }
}

public enum OscillaKernelsError: Error, CustomStringConvertible {
    case noDevice
    case missingFunction(String)
    case shape(String)
    public var description: String {
        switch self {
        case .noDevice: "no Metal device"
        case .missingFunction(let n): "kernel function not found: \(n)"
        case .shape(let s): "shape check failed: \(s)"
        }
    }
}

/// Device, queue and compiled pipelines. Created once; immutable afterwards (pipelines are compiled eagerly).
public final class MetalContext: @unchecked Sendable {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let library: MTLLibrary
    private let pipelines: [String: MTLComputePipelineState]

    public static let kernelNames = [
        "qmv_q4_g64_sg2_r4_bf16", "rms_norm_n4_bf16", "rope_bf16", "sdpa_one_query_d128_bn32_bf16",
        "sdpa_two_pass_1_d128_bf16", "sdpa_two_pass_2_d128_bf16",
        "add_bf16", "swiglu_bf16", "embed_q4_g64_bf16", "argmax_tg1024_bf16",
        // static-plan (S3) variants
        "qmv_q4_multi_g64_sg2_r4_bf16", "add_rms_norm_n4_bf16", "rms_norm_qk_n4_bf16", "embed_rms_norm_g64_n4_bf16",
        "rope_qk_bf16", "argmax_step_tg1024_bf16",
        // S5 multi-row verify
        "qmm_q4_mrow_g64_sg2_r4_m16_bf16", "rope_qk_mrow_bf16", "argmax_rows_tg1024_bf16", "verify_accept",
        // EXP-0037: M-row RoPE with a K-cache head stride (head-major in-place cache)
        "rope_qk_mrow_hs_bf16",
        // EXP-0037 K2: verify attention, one K / V load per simdgroup for both query heads of a GQA group
        "sdpa_rows_one_pass_d128_bn32_g2_mt1_bf16", "sdpa_rows_two_pass_1_d128_g2_mt1_bf16",
        // EXP-0033 prefill handoff (data movement only)
        "kv_handoff_copy_u4",
        // EXP-0041: verify matvecs with weights loaded and decoded once per tile of MT input rows (QMMRows.metal.swift)
        "qmm_q4_rows_g64_sg2_r4_mt2_bf16", "qmm_q4_rows_g64_sg2_r4_mt4_bf16", "qmm_q4_rows_g64_sg2_r4_mt8_bf16",
    ]
    /// Kernels compiled relaxed in mode "mixed": RoPE and attention families.
    public static func relaxedInMixed(_ name: String) -> Bool {
        // OSCILLA_MIXED_RELAXED: comma-separated name prefixes (diagnostics only; default below)
        let pre = ProcessInfo.processInfo.environment["OSCILLA_MIXED_RELAXED"].map { $0.split(separator: ",").map(String.init) }
            ?? ["rope", "sdpa"]
        return pre.contains { name.hasPrefix($0) }
    }
    /// EXP-0054: kernels compiled in mode "mixed" with mlx-swift metallib options (math mode fast, fp32 functions
    /// fast): the RMSNorm family (rms_norm, rms_norm_qk, add_rms_norm, embed_rms_norm). mlx-swift builds
    /// rms_norm.metal into its metallib with -fmetal-math-mode=fast; in an IEEE build `acc / axis_size` differs from
    /// it by one fp32 ulp of the mean for some rows whenever the hidden size is not a power of two (Qwen3-4B, D = 2560:
    /// EXP-0053). The embedding dequantisation fused into embed_rms_norm is unchanged by this build (EXP-0054 scan).
    /// Checked after relaxedInMixed. Only names compiled from `fastMixedSource` can be routed here.
    public static func fastInMixed(_ name: String) -> Bool {
        // OSCILLA_MIXED_FAST: comma-separated name prefixes, or "none" (diagnostics only; default below)
        let pre = ProcessInfo.processInfo.environment["OSCILLA_MIXED_FAST"].map {
            $0 == "none" ? [] : $0.split(separator: ",").map(String.init)
        } ?? ["rms_norm", "add_rms_norm", "embed_rms_norm"]
        return pre.contains { name.hasPrefix($0) }
    }
    /// Source of mode "mixed" fast library: the norm and embedding families (embed_rms_norm uses the norm tail).
    static var fastMixedSource: String {
        [KernelSource.prelude, KernelSource.rmsNorm, KernelSource.embedding].joined(separator: "\n")
    }
    /// Wall time of the runtime library compile + pipeline creation in init (reported separately: it is part of
    /// time to first token on a cold start).
    public private(set) var compileSeconds: Double = 0
    /// EXP-0033: per-stage init timing (library compiles, pipelines) plus the stages of engines / plans built on this
    /// context (NativeQwen3, DecodePlan, VerifyRunner record into it). Diagnostics; no behaviour depends on it.
    public let stages = StageTimes()

    /// Metal math mode the library was compiled with: "safe" (default; reproduces pip mlx 0.32.5, the golden
    /// references' oracle, which builds with -fno-fast-math) or "relaxed" / "fast" (reproduces mlx-swift 0.33.0 at
    /// 7ede4fd as built by SwiftPM/Xcode, whose one-pass attention rounds as a relaxed build does: round 3 step 1).
    public let mathMode: String

    public init(device: MTLDevice? = nil, mathMode requested: String? = nil) throws {
        let iDev = stages.begin("metal_device")
        // EXP-0033: select the device as MLX does (mlx backend/metal/device.cpp load_device; mlx-swift GPU+Metal.swift):
        // on macOS the first of MTLCopyAllDevices(), else the system default. In a command-line process
        // MTLCreateSystemDefaultDevice() opens a window-server session (measured here: about 30 ms of engine creation,
        // EXP-0033 NOTES); this also makes the native device the very device MLX's buffers belong to.
        #if os(macOS)
        let picked = device ?? MTLCopyAllDevices().first ?? MTLCreateSystemDefaultDevice()
        #else
        let picked = device ?? MTLCreateSystemDefaultDevice()
        #endif
        guard let dev = picked else { throw OscillaKernelsError.noDevice }
        self.device = dev
        stages.end(iDev)
        let iQueue = stages.begin("metal_queue")
        guard let q = dev.makeCommandQueue() else { throw OscillaKernelsError.noDevice }
        self.queue = q
        stages.end(iQueue)
        let mm = requested ?? ProcessInfo.processInfo.environment["OSCILLA_METAL_MATH"] ?? "safe"
        mathMode = ["relaxed", "fast", "mixed"].contains(mm) ? mm : "safe"
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_1  // bfloat
        // MLX builds its kernels with -fno-fast-math (kernels/CMakeLists.txt); match it.
        // mathMode argument, else OSCILLA_METAL_MATH; default safe (what the golden-reference parity is judged on).
        if #available(macOS 15.0, iOS 18.0, *) {
            switch mathMode {
            case "relaxed": opts.mathMode = .relaxed
            case "fast": opts.mathMode = .fast
            default: opts.mathMode = .safe
            }
        } else {
            opts.fastMathEnabled = false
        }
        // EXP-0031 round 3 step 3: qmm_q4_mrow pins the per-group accumulation to the form the relaxed compiler gives
        // qmv_q4 (found by bisection, VerifyRelaxedBisectTests), so verify rows stay bit-identical to decode rows.
        if mathMode == "relaxed" { opts.preprocessorMacros = ["OSCILLA_MATH_RELAXED": NSNumber(value: 1)] }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let st = stages
        library = try st.measure("metal_compile_main") { try dev.makeLibrary(source: KernelSource.all, options: opts) }
        // EXP-0031 round 4, mode "mixed" (reproduces stock mlx-swift-lm at f7184693 / mlx-swift 7ede4fd on the Mac):
        // every kernel safe, except RoPE and attention, which take their pipelines from a relaxed build, and (EXP-0054)
        // the RMSNorm family, which takes them from a fast build (below). Why: mlx-swift compiles only its .metal files
        // (rms_norm, rope, sdpa, ...) into its fast-math metallib; quantized matmul, dequantize, binary / unary ops and
        // compiled graphs (SwiGLU) are JIT-built at run time with MLX default MathMode::Safe
        // (backend/common/custom_kernel.h, backend/metal/device.cpp). Op trace
        // (native-parity --op-trace): mlx-swift's qmv / norms / SwiGLU round as a safe build, its RoPE and SDPA as a
        // relaxed one; a whole-library relaxed build changes SwiGLU (1/3 of elements) and qmv (rare 1-ulp).
        var relaxedLib: MTLLibrary? = nil
        if mathMode == "mixed", #available(macOS 15.0, iOS 18.0, *) {
            let ro = MTLCompileOptions()
            ro.languageVersion = .version3_1
            ro.mathMode = .relaxed
            ro.preprocessorMacros = ["OSCILLA_SDPA_TK4": NSNumber(value: 1)]
            relaxedLib = try st.measure("metal_compile_relaxed_mixed") {
                try dev.makeLibrary(source: KernelSource.all, options: ro)
            }
        }
        // EXP-0054, mode "mixed": the RMSNorm family from a third build with the mlx-swift metallib flags
        // (-fmetal-math-mode=fast -fmetal-math-fp32-functions=fast), so it rounds as stock rms_single_row does at every
        // hidden size. Only the norm and embedding source is compiled (small; part of cold-start compile time).
        var fastLib: MTLLibrary? = nil
        if mathMode == "mixed" && Self.kernelNames.contains(where: { !Self.relaxedInMixed($0) && Self.fastInMixed($0) }) {
            let fo = MTLCompileOptions()
            fo.languageVersion = .version3_1
            if #available(macOS 15.0, iOS 18.0, *) {
                fo.mathMode = .fast
                fo.mathFloatingPointFunctions = .fast
            } else {
                fo.fastMathEnabled = true
            }
            fastLib = try st.measure("metal_compile_fast_mixed") {
                try dev.makeLibrary(source: Self.fastMixedSource, options: fo)
            }
        }
        var p: [String: MTLComputePipelineState] = [:]
        let mainLib: MTLLibrary = library
        try st.measure("metal_pipelines") {
            for name in Self.kernelNames {
                let lib = (relaxedLib != nil && Self.relaxedInMixed(name)) ? relaxedLib!
                    : (fastLib != nil && Self.fastInMixed(name)) ? fastLib! : mainLib
                guard let f = lib.makeFunction(name: name) else { throw OscillaKernelsError.missingFunction(name) }
                p[name] = try dev.makeComputePipelineState(function: f)
            }
        }
        pipelines = p
        compileSeconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
    }

    public func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let p = pipelines[name] else { fatalError("unknown pipeline \(name)") }
        return p
    }
}

/// Which attention kernel MLX would run for one decode query, mirrored so the summation partition matches MLX on the
/// same GPU class (mlx/backend/metal/scaled_dot_product_attention.cpp: the 2-pass routing in
/// ScaledDotProductAttention::eval_gpu and the `blocks` choice in sdpa_vector_2pass, mlx-swift 0.33 checkout).
/// gpuClass is the last character of MTLDevice.architecture.name ("applegpu_g17s" -> "s").
public enum AttentionPolicy: Equatable, Sendable {
    case onePass
    case twoPass(blocks: Int)

    public static func choose(gpuClass: Character, keys n: Int, qHeads: Int, kvHeads: Int) -> AttentionPolicy {
        let gqa = qHeads / kvHeads
        let twoPass = ((gpuClass == "d" || gpuClass == "s") && n >= 1024) || (kvHeads < qHeads && n >= 4096)
        guard twoPass else { return .onePass }
        let nSimds = gqa  // gqa_factor * query length (1)
        var blocks: Int
        switch gpuClass {
        case "s":
            blocks = 64
            if n > 1024 && nSimds > 4 {
                blocks = n <= 8192 ? 128 : n <= 32768 ? 256 : n <= 65536 ? 512 : 1024
            }
        case "d":
            blocks = 128
            if nSimds <= 2 && n > 8192 {
                blocks = 256
            } else if nSimds >= 6 {
                if n >= 16384 && n < 65536 { blocks = 512 } else if n >= 65536 { blocks = 1024 }
            }
        default:
            blocks = nSimds >= 4 ? 64 : 32
        }
        return .twoPass(blocks: blocks)
    }
}

/// A buffer plus byte offset: how weights (slices of one mmapped file) and cache slots are bound.
public struct BufferRef: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let offset: Int
    public init(_ buffer: MTLBuffer, offset: Int = 0) {
        self.buffer = buffer
        self.offset = offset
    }
    public func advanced(by bytes: Int) -> BufferRef { BufferRef(buffer, offset: offset + bytes) }
}

/// A 4-bit group-64 quantized matrix [N, K]: packed u32 [N, K/8], scales and biases bf16 [N, K/64].
public struct QuantizedMatrix: @unchecked Sendable {
    public let weight: BufferRef
    public let scales: BufferRef
    public let biases: BufferRef
    public let n: Int
    public let k: Int
    public init(weight: BufferRef, scales: BufferRef, biases: BufferRef, n: Int, k: Int) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.n = n
        self.k = k
    }
}

extension MTLComputeCommandEncoder {
    func bind(_ r: BufferRef, _ index: Int) { setBuffer(r.buffer, offset: r.offset, index: index) }
    func bytes<V>(_ v: V, _ index: Int) {
        var v = v
        setBytes(&v, length: MemoryLayout<V>.size, index: index)
    }
}

/// Typed encode helpers: one per kernel. Each checks its shape preconditions and encodes one dispatch.
public struct Kernels: @unchecked Sendable {
    public let ctx: MetalContext
    public init(_ ctx: MetalContext) { self.ctx = ctx }

    /// y[N] = W[N, K] x[K] (bf16), 4-bit group 64. EXP-0037: `rows` input rows x[rows][K] -> y[rows][N] in one
    /// dispatch (grid x = row); each row bit-identical to a one-row call on that row.
    public func qmv(_ enc: MTLComputeCommandEncoder, _ m: QuantizedMatrix, x: BufferRef, y: BufferRef, rows: Int = 1) {
        precondition(m.k % 512 == 0 && m.n % 8 == 0, "qmv needs K % 512 == 0 and N % 8 == 0")
        precondition(rows >= 1, "qmv needs rows >= 1")
        enc.setComputePipelineState(ctx.pipeline("qmv_q4_g64_sg2_r4_bf16"))
        enc.bind(m.weight, 0)
        enc.bind(m.scales, 1)
        enc.bind(m.biases, 2)
        enc.bind(x, 3)
        enc.bind(y, 4)
        enc.bytes(Int32(m.k), 5)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: m.n / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    /// RMSNorm of `rows` contiguous rows of length `d` with weight w[d].
    public func rmsNorm(
        _ enc: MTLComputeCommandEncoder, x: BufferRef, w: BufferRef, out: BufferRef, rows: Int, d: Int, eps: Float
    ) {
        precondition(d % 4 == 0 && d <= 4096, "rms_norm needs D % 4 == 0 and D <= 4096")
        enc.setComputePipelineState(ctx.pipeline("rms_norm_n4_bf16"))
        enc.bind(x, 0)
        enc.bind(w, 1)
        enc.bind(out, 2)
        enc.bytes(eps, 3)
        enc.bytes(UInt32(d), 4)
        let tg = ((d / 4 + 31) / 32) * 32
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    /// RoPE (non-traditional) for `heads` heads of dim `d` at position `offset`. `baseLog2` = log2(theta) in Float.
    public func rope(
        _ enc: MTLComputeCommandEncoder, x: BufferRef, out: BufferRef, heads: Int, d: Int, offset: Int,
        baseLog2: Float, outHeadStride: Int
    ) {
        enc.setComputePipelineState(ctx.pipeline("rope_bf16"))
        enc.bind(x, 0)
        enc.bind(out, 1)
        enc.bytes(Int32(offset), 2)
        enc.bytes(baseLog2, 3)
        enc.bytes(UInt32(outHeadStride), 4)
        enc.dispatchThreads(
            MTLSize(width: d / 2, height: heads, depth: 1),
            threadsPerThreadgroup: MTLSize(width: d / 2, height: 1, depth: 1))
    }

    /// One-query attention over `n` cached positions; element (pos, kvHead, j) at pos*seqStride + kvHead*kvHeadStride + j.
    public func attention(
        _ enc: MTLComputeCommandEncoder, q: BufferRef, kCache: BufferRef, vCache: BufferRef, out: BufferRef,
        qHeads: Int, kvHeads: Int, n: Int, kvHeadStride: Int, seqStride: Int, scale: Float
    ) {
        enc.setComputePipelineState(ctx.pipeline("sdpa_one_query_d128_bn32_bf16"))
        enc.bind(q, 0)
        enc.bind(kCache, 1)
        enc.bind(vCache, 2)
        enc.bind(out, 3)
        enc.bytes(Int32(qHeads / kvHeads), 4)
        enc.bytes(Int32(n), 5)
        enc.bytes(UInt32(kvHeadStride), 6)
        enc.bytes(UInt32(seqStride), 7)
        enc.bytes(scale, 8)
        enc.bytes(Int32(0), 9)  // row_base
        enc.dispatchThreadgroups(
            MTLSize(width: qHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    }

    /// Two-pass one-query attention (MLX sdpa_vector_2pass). Scratch: partials bf16 [qHeads][blocks][128],
    /// sums / maxs f32 [qHeads][blocks]. blocks must be a multiple of 32.
    public func attentionTwoPass(
        _ enc: MTLComputeCommandEncoder, q: BufferRef, kCache: BufferRef, vCache: BufferRef, out: BufferRef,
        partials: BufferRef, sums: BufferRef, maxs: BufferRef, qHeads: Int, kvHeads: Int, n: Int, blocks: Int,
        kvHeadStride: Int, seqStride: Int, scale: Float
    ) {
        precondition(blocks % 32 == 0, "blocks must be a multiple of 32")
        enc.setComputePipelineState(ctx.pipeline("sdpa_two_pass_1_d128_bf16"))
        enc.bind(q, 0)
        enc.bind(kCache, 1)
        enc.bind(vCache, 2)
        enc.bind(partials, 3)
        enc.bind(sums, 4)
        enc.bind(maxs, 5)
        enc.bytes(Int32(n), 6)
        enc.bytes(UInt32(kvHeadStride), 7)
        enc.bytes(UInt32(seqStride), 8)
        enc.bytes(scale, 9)
        enc.bytes(Int32(0), 10)  // row_base
        enc.dispatchThreadgroups(
            MTLSize(width: kvHeads, height: 1, depth: blocks),
            threadsPerThreadgroup: MTLSize(width: 32, height: qHeads / kvHeads, depth: 1))
        enc.setComputePipelineState(ctx.pipeline("sdpa_two_pass_2_d128_bf16"))
        enc.bind(partials, 0)
        enc.bind(sums, 1)
        enc.bind(maxs, 2)
        enc.bind(out, 3)
        enc.bytes(Int32(blocks), 4)
        enc.bytes(Int32(0), 5)  // row_base
        enc.dispatchThreadgroups(
            MTLSize(width: qHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    }

    public func add(_ enc: MTLComputeCommandEncoder, a: BufferRef, b: BufferRef, out: BufferRef, n: Int) {
        enc.setComputePipelineState(ctx.pipeline("add_bf16"))
        enc.bind(a, 0)
        enc.bind(b, 1)
        enc.bind(out, 2)
        enc.dispatchThreads(
            MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func swiglu(_ enc: MTLComputeCommandEncoder, gate: BufferRef, up: BufferRef, out: BufferRef, n: Int) {
        enc.setComputePipelineState(ctx.pipeline("swiglu_bf16"))
        enc.bind(gate, 0)
        enc.bind(up, 1)
        enc.bind(out, 2)
        enc.dispatchThreads(
            MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Dequantized embedding row of the token id stored in `token` (u32 on the GPU).
    public func embed(_ enc: MTLComputeCommandEncoder, table: QuantizedMatrix, token: BufferRef, out: BufferRef) {
        enc.setComputePipelineState(ctx.pipeline("embed_q4_g64_bf16"))
        enc.bind(table.weight, 0)
        enc.bind(table.scales, 1)
        enc.bind(table.biases, 2)
        enc.bind(token, 3)
        enc.bind(out, 4)
        enc.bytes(Int32(table.k), 5)
        enc.dispatchThreads(
            MTLSize(width: table.k / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(table.k / 8, 256), height: 1, depth: 1))
    }

    /// EXP-0033: copies positions 0 ..< n of one layer's K or V from a strided source (element (h, p, j) at
    /// h * srcHeadStride + p * srcPosStride + j, strides in elements, multiples of 8) to the position-major destination
    /// [pos][heads][headDim]. Bit-exact copy (HandoffCopy.metal.swift).
    public func handoffCopy(
        _ enc: MTLComputeCommandEncoder, src: BufferRef, dst: BufferRef, n: Int, srcHeadStride: Int, srcPosStride: Int,
        heads: Int, headDim: Int
    ) {
        precondition(headDim % 8 == 0 && srcHeadStride % 8 == 0 && srcPosStride % 8 == 0 && src.offset % 16 == 0
            && dst.offset % 16 == 0, "handoff copy needs headDim and strides % 8 == 0 and 16-byte aligned offsets")
        let vpr = headDim / 8
        enc.setComputePipelineState(ctx.pipeline("kv_handoff_copy_u4"))
        enc.bind(src, 0)
        enc.bind(dst, 1)
        enc.bytes(UInt32(n), 2)
        enc.bytes(UInt32(srcHeadStride / 8), 3)
        enc.bytes(UInt32(srcPosStride / 8), 4)
        enc.bytes(UInt32(heads), 5)
        enc.bytes(UInt32(vpr), 6)
        enc.dispatchThreads(
            MTLSize(width: vpr, height: n, depth: heads),
            threadsPerThreadgroup: MTLSize(width: vpr, height: max(1, 256 / vpr), depth: 1))
    }

    public func argmax(_ enc: MTLComputeCommandEncoder, x: BufferRef, n: Int, result: BufferRef) {
        enc.setComputePipelineState(ctx.pipeline("argmax_tg1024_bf16"))
        enc.bind(x, 0)
        enc.bind(result, 1)
        enc.bytes(UInt32(n), 2)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    }
}

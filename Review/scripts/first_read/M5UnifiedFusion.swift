// Isolated affine4 gate/up and BF16 SwiGLU experiment. The generated
// helper reuses the packedmore vector loader and FP32 NAX reduction.
import Metal
import MLX

enum M5UnifiedFusion {
    private static let supported: Bool = {
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return device.name == "Apple M5 Pro" && device.maxThreadsPerThreadgroup.width >= 128
            && device.maxThreadgroupMemoryLength >= 2 * 64 * 72 * 2
    }()

    // Each 64-column panel contains 32 gate channels and the same 32 up
    // channels. The two independent NAX fragments per product are paired
    // after the K loop. Only the final 32 activated channels are stored.
    private static let kernel = MLXFast.metalKernel(
        name: "oscilla_m5_fused_gate_up_swiglu_64x32",
        inputNames: ["gateCodes", "gateScales", "gateBias", "upCodes", "upScales", "upBias", "activations"],
        outputNames: ["activeRows"],
        source: """
            const uint ix = threadgroup_position_in_grid.x
                + (uint(gateCodes_shape[0]) / 32u) * (threadgroup_position_in_grid.y & 3u);
            const uint3 block = uint3(ix / 4u,
                (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
            threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
            m5_gate_up_swiglu<bfloat16_t, 64, 4, bfloat16_t, 64, 64, 64, 16>(
                gateCodes, gateScales, gateBias, upCodes, upScales, upBias,
                activations, activeRows, rhsTiles,
                activations_shape[2], gateCodes_shape[0], activations_shape[1],
                activations_shape[2], block,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: M5PackedSource.vector + M5UnifiedFusionSource.helper,
        ensureRowContiguous: true)

    // Input is the full aligned post-attention RMSNorm output and two
    // mapped affine4, group-64 checkpoint projections in gate/up order.
    static func run(_ x: MLXArray, _ gate: M5UnifiedPair.Product,
                    _ up: M5UnifiedPair.Product) -> MLXArray? {
        let n = 17408
        guard supported, MLX.Device.defaultDevice().deviceType == .gpu,
              x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1, x.dim(2) == 5120,
              [2048, 2047, 2044, 2043].contains(x.dim(1)),
              gate.accepts(n), up.accepts(n) else { return nil }
        let m = x.dim(1)
        return kernel([gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases, x],
                      grid: (n / 32 * 128, (m + 63) / 64, 1), threadGroup: (128, 1, 1),
                      outputShapes: [[1, m, n]], outputDTypes: [.bfloat16])[0]
    }
}

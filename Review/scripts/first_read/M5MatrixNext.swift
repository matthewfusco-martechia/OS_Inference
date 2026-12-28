// Compact double-buffered gate/up tiles. Use with the generated
// M5MatrixNextSource, packedmore M5PackedSource and M5UnifiedPair.Product.
import Metal
import MLX

enum M5MatrixNext {
    private static let supported: Bool = {
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return device.name == "Apple M5 Pro" && device.maxThreadsPerThreadgroup.width >= 128
            && device.maxThreadgroupMemoryLength >= 16 * 1024
    }()

    private static func make(_ span: Int) -> MLXFast.MLXFastKernel {
        // For each 32-channel output block, schedule span neighboring
        // 64-row tiles consecutively. The same packed RHS is read by all
        // tiles in that run. Both spans divide the 32 physical M tiles.
        MLXFast.metalKernel(
            name: "oscilla_m5_fusion_xor_reuse\(span)",
            inputNames: ["gateCodes", "gateScales", "gateBias", "upCodes", "upScales", "upBias", "activations"],
            outputNames: ["activeRows"],
            source: """
                constexpr uint span = \(span)u;
                const uint y = threadgroup_position_in_grid.y;
                const uint ix = threadgroup_position_in_grid.x
                    + (uint(gateCodes_shape[0]) / 32u) * (y % span);
                const uint3 block = uint3(ix / span, (y / span) * span + ix % span, 0);
                threadgroup bfloat16_t panels[2 * 64 * 64];
                m5_compact_fusion<bfloat16_t, 64, 4, bfloat16_t, 64, 64, 64, 16>(
                    gateCodes, gateScales, gateBias, upCodes, upScales, upBias,
                    activations, activeRows, panels,
                    activations_shape[2], gateCodes_shape[0], activations_shape[1],
                    activations_shape[2], block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                """,
            header: M5PackedSource.vector + M5MatrixNextSource.helper,
            ensureRowContiguous: true)
    }

    private static let short = make(2)
    private static let long = make(8)

    static func run(_ mode: String, _ x: MLXArray, _ gate: M5UnifiedPair.Product,
                    _ up: M5UnifiedPair.Product) -> MLXArray? {
        let n = 17408
        guard supported, MLX.Device.defaultDevice().deviceType == .gpu,
              x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1, x.dim(2) == 5120,
              [2048, 2047, 2044, 2043].contains(x.dim(1)),
              gate.accepts(n), up.accepts(n) else { return nil }
        let kernel: MLXFast.MLXFastKernel
        switch mode {
        case "reuse2": kernel = short
        case "reuse8": kernel = long
        default: return nil
        }
        let m = x.dim(1)
        return kernel([gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases, x],
                      grid: (n / 32 * 128, (m + 63) / 64, 1), threadGroup: (128, 1, 1),
                      outputShapes: [[1, m, n]], outputDTypes: [.bfloat16])[0]
    }
}

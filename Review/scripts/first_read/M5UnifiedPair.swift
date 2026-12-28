// Isolated two-output experiment. Requires the general N/64 packedmore
// M5PackedSource.swift. Neither the weights nor the outputs are concatenated.
import MLX
import Metal

enum M5UnifiedPair {
    struct Product {
        let weight, scales, biases: MLXArray

        func accepts(_ n: Int) -> Bool {
            weight.dtype == .uint32 && weight.shape == [n, 640]
                && scales.dtype == .bfloat16 && scales.shape == [n, 80]
                && biases.dtype == .bfloat16 && biases.shape == scales.shape
        }
    }

    private static let host = MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro"

    private static func make(interleaved: Bool) -> MLXFast.MLXFastKernel {
        // Each threadgroup owns one complete 64x64 output tile. Keep the
        // original four-row swizzle within each output. Consecutive groups
        // in X either alternate products or stay within the same Z slice.
        let index = interleaved ? """
            const uint column = threadgroup_position_in_grid.x >> 1;
            const bool second = (threadgroup_position_in_grid.x & 1u) != 0;
            """ : """
            const uint column = threadgroup_position_in_grid.x;
            const bool second = threadgroup_position_in_grid.z != 0;
            """
        return MLXFast.metalKernel(
            name: interleaved ? "oscilla_m5_pair_x" : "oscilla_m5_pair_z",
            inputNames: ["codesA", "scaleA", "biasA", "codesB", "scaleB", "biasB", "activations"],
            outputNames: ["rowsA", "rowsB"],
            source: """
                \(index)
                const uint ix = column
                    + (uint(codesA_shape[0]) / 64u) * (threadgroup_position_in_grid.y & 3u);
                const uint3 block = uint3(ix / 4u,
                    (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
                threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
                qmm_t_nax_staged_impl<bfloat16_t, 64, 4, bfloat16_t, 64, 64, 64, 16>(
                    second ? codesB : codesA, second ? scaleB : scaleA, second ? biasB : biasA,
                    activations, second ? rowsB : rowsA, rhsTiles,
                    activations_shape[2], codesA_shape[0], activations_shape[1],
                    activations_shape[2], block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                """,
            header: M5PackedSource.vector, ensureRowContiguous: true)
    }

    private static let pairX = make(interleaved: true)
    private static let pairZ = make(interleaved: false)

    static func run(_ mode: String, _ x: MLXArray, _ a: Product, _ b: Product) -> [MLXArray]? {
        guard host, MLX.Device.defaultDevice().deviceType == .gpu,
              mode == "pairX" || mode == "pairZ", x.dtype == .bfloat16, x.ndim == 3,
              x.dim(0) == 1, x.dim(2) == 5120, [2048, 2047, 2044, 2043].contains(x.dim(1)),
              a.weight.ndim == 2 else { return nil }
        let m = x.dim(1), n = a.weight.dim(0)
        guard n == 17408 || n == 1024, a.accepts(n), b.accepts(n) else { return nil }
        let interleaved = mode == "pairX"
        let kernel = interleaved ? pairX : pairZ
        let shape = [1, m, n]
        return kernel([a.weight, a.scales, a.biases, b.weight, b.scales, b.biases, x],
                      grid: ((n / 64) * 128 * (interleaved ? 2 : 1), (m + 63) / 64, interleaved ? 1 : 2),
                      threadGroup: (128, 1, 1), outputShapes: [shape, shape],
                      outputDTypes: [.bfloat16, .bfloat16])
    }
}

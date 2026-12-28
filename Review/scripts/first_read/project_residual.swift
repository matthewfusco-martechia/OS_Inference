// Thin dispatch adapter. The scratch helper extends the exact private
// M5PackedSource prefix, replacing only the last NAX fragment store.
import MLX

enum ProjectResidual {
    private static func kernel(_ local: Bool) -> MLXFast.MLXFastKernel {
        let order = local ? """
            const uint ix = threadgroup_position_in_grid.x
                + (uint(codes_shape[0]) / 64u) * (threadgroup_position_in_grid.y & 3u);
            const uint3 block = uint3(ix / 4u,
                (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
            """ : "const uint3 block = threadgroup_position_in_grid;"
        return MLXFast.metalKernel(
            name: local ? "oscilla_m5_residual_local" : "oscilla_m5_residual",
            inputNames: ["codes", "groupScales", "groupBiases", "activations", "residualRows"],
            outputNames: ["resultRows"],
            source: """
                \(order)
                threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
                oscilla_nax_residual<bfloat16_t, 64, 4, bfloat16_t, 64, 64, 64, 16>(
                    codes, groupScales, groupBiases, activations, residualRows, resultRows, rhsTiles,
                    activations_shape[2], codes_shape[0], activations_shape[1],
                    activations_shape[2], block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                """,
            header: (local ? M5PackedSource.vector : M5PackedSource.header) + ProjectResidualSource.helper,
            ensureRowContiguous: true)
    }

    private static let normal = kernel(false)
    private static let local = kernel(true)

    // The M5Unified profile already guards device, weights and activations.
    // These two residual sources are whole embedding or layer outputs.
    static func run(_ mode: String, _ x: MLXArray, _ weight: MLXArray, _ scales: MLXArray,
                    _ biases: MLXArray, _ residual: MLXArray) -> MLXArray? {
        guard mode == "nax64" || mode == "naxlocal64",
              x.ndim == 3, x.dim(0) == 1, x.dtype == .bfloat16,
              [2048, 2047, 2044, 2043].contains(x.dim(1)),
              x.dim(2) == 17408 || x.dim(2) == 5120,
              residual.shape == [1, x.dim(1), 5120], residual.dtype == .bfloat16,
              weight.shape == [5120, x.dim(2) / 8], weight.dtype == .uint32,
              scales.shape == [5120, x.dim(2) / 64], biases.shape == scales.shape,
              biases.dtype == .bfloat16, scales.dtype == .bfloat16 else { return nil }
        let op = mode == "naxlocal64" ? local : normal
        return op([weight, scales, biases, x, residual],
                  grid: (80 * 128, (x.dim(1) + 63) / 64, 1), threadGroup: (128, 1, 1),
                  outputShapes: [residual.shape], outputDTypes: [.bfloat16])[0]
    }
}

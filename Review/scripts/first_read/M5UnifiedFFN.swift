// Single-dispatch BF16 SwiGLU for the four Qwen3-14B prompt chunk shapes.
// The session owns the opt-in, profile and prompt checks. A nil return lets
// the caller use the original MLX activation on the same two projections.
import Metal
import MLX

enum M5UnifiedFFN {
    // Both devices can run the standalone comparison. A session can impose
    // a narrower hardware allowlist before calling this function.
    static let deviceName = MTLCreateSystemDefaultDevice()?.name

    // The pinned MLX Sigmoid functor uses precise exp on a BF16 argument
    // and branches on its sign. Keep its operand types, then round at both
    // the sigmoid and SiLU boundaries before the final BF16 multiply.
    // Scalar input indexing also works on views with a BF16 offset. Only
    // the fresh, aligned MLX output is addressed as a 16-byte vector.
    private static let kernel = MLXFast.metalKernel(
        name: "oscilla_unified_bf16_swiglu8",
        inputNames: ["gateInput", "upInput"], outputNames: ["activation"],
        source: """
            const uint index = thread_position_in_grid.x;
            vec<bfloat16_t, 8> result;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                const uint i = index * 8 + j;
                const bfloat16_t x = gateInput[i], u = upInput[i];
                const auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                const bfloat16_t s = (x < 0) ? y : 1 - y;
                const bfloat16_t activated = x * s;
                result[j] = activated * u;
            }
            ((device vec<bfloat16_t, 8>*)activation)[index] = result;
            """,
        ensureRowContiguous: true)

    static func run(_ gate: MLXArray, _ up: MLXArray) -> MLXArray? {
        guard gate.dtype == .bfloat16, up.dtype == .bfloat16, gate.ndim == 3,
              gate.dim(0) == 1, gate.dim(2) == 17408,
              [2048, 2047, 2044, 2043].contains(gate.dim(1)), gate.shape == up.shape,
              deviceName == "Apple M5 Pro" || deviceName == "Apple M4",
              MLX.Device.defaultDevice().deviceType == .gpu else { return nil }
        // 17 complete threadgroups per row, even on the last prompt chunk.
        return kernel([gate, up], grid: (gate.size / 8, 1, 1), threadGroup: (128, 1, 1),
                      outputShapes: [gate.shape], outputDTypes: [.bfloat16])[0]
    }
}

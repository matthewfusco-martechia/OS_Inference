// Opaque activation handoff for exactly the supported Qwen3-14B FFN.
// The packed image never escapes the paired producer/consumer in a session.
import MLX
import Metal

enum ProjectFragments {
    typealias Product = M5UnifiedPair.Product
    private static let supported: Bool = {
        guard let d = MTLCreateSystemDefaultDevice() else { return false }
        return d.name == "Apple M5 Pro" && d.maxThreadsPerThreadgroup.width >= 128
            && d.maxThreadgroupMemoryLength >= 2 * 64 * 72 * 2
    }()

    private static let producer = MLXFast.metalKernel(
        name: "oscilla_frag2_gate_up_64x32",
        inputNames: ["gateCodes","gateScales","gateBias","upCodes","upScales","upBias","activations"],
        outputNames: ["packedRows"],
        source: """
            const uint ix = threadgroup_position_in_grid.x
                + (uint(gateCodes_shape[0]) / 32u) * (threadgroup_position_in_grid.y & 3u);
            const uint3 block = uint3(ix / 4u,
                (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
            threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
            osc_frag2_activation<bfloat16_t,64,4,bfloat16_t,64,64,64,16>(
                gateCodes, gateScales, gateBias, upCodes, upScales, upBias,
                activations, packedRows, rhsTiles,
                activations_shape[2], gateCodes_shape[0], activations_shape[1],
                activations_shape[2], block,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: M5PackedSource.vector + ProjectFragmentSource.producer,
        ensureRowContiguous: true)

    private static let consumer = MLXFast.metalKernel(
        name: "oscilla_frag2_down_64x64",
        inputNames: ["codes","groupScales","groupBiases","packedRows"],
        outputNames: ["downRows"],
        source: """
            const uint ix = threadgroup_position_in_grid.x
                + (uint(codes_shape[0]) / 64u) * (threadgroup_position_in_grid.y & 3u);
            const uint3 block = uint3(ix / 4u,
                (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
            threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
            osc_frag2_down<bfloat16_t,64,4,bfloat16_t,64,64,64,16>(
                codes, groupScales, groupBiases, packedRows, downRows, rhsTiles,
                packedRows_shape[2], codes_shape[0], packedRows_shape[1],
                packedRows_shape[2], block,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: M5PackedSource.vector + ProjectFragmentSource.consumer,
        ensureRowContiguous: true)

    static func run(_ x: MLXArray, _ gate: Product, _ up: Product,
                    _ down: Product) -> (image: MLXArray, output: MLXArray)? {
        guard supported, MLX.Device.defaultDevice().deviceType == .gpu,
              x.dtype == .bfloat16, x.ndim == 3, x.dim(0) == 1, x.dim(2) == 5120,
              [2048,2047,2044,2043].contains(x.dim(1)),
              gate.accepts(17408), up.accepts(17408),
              down.weight.dtype == .uint32, down.weight.shape == [5120,2176],
              down.scales.dtype == .bfloat16, down.scales.shape == [5120,272],
              down.biases.dtype == .bfloat16, down.biases.shape == [5120,272] else { return nil }
        // The original producer clamps the final incomplete 16-row fragment
        // to the last input row. Retain those duplicate rows in private scratch
        // and trim them before the residual addition. No new threadgroups.
        let m = x.dim(1)
        let a = producer([gate.weight,gate.scales,gate.biases,up.weight,up.scales,up.biases,x],
                         grid: (17408 / 32 * 128,32,1), threadGroup: (128,1,1),
                         outputShapes: [[1,2048,17408]], outputDTypes: [.bfloat16])[0]
        let y = consumer([down.weight,down.scales,down.biases,a],
                         grid: (5120 / 64 * 128,32,1), threadGroup: (128,1,1),
                         outputShapes: [[1,2048,5120]], outputDTypes: [.bfloat16])[0]
        return (a, m == 2048 ? y : y[0..., ..<m, 0...])
    }
}

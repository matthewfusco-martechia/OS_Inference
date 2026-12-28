// MLX adapter for the isolated Metal test. All operands are transient.
import MLX
import Metal

enum DeviceMatrix {
    typealias Product = M5UnifiedPair.Product
    static let rows = [2048, 2047, 2044, 2043]
    private static let host: Bool = {
        guard let gpu = MTLCreateSystemDefaultDevice() else { return false }
        return gpu.name == "Apple M5 Pro" && gpu.maxThreadsPerThreadgroup.width >= 128
    }()
    private static let expansion = MLXFast.metalKernel(
        name: "dm_expand_affine32",
        inputNames: ["codes", "scalesIn", "biasIn"], outputNames: ["expanded"],
        source: "expand32(codes, scalesIn, biasIn, expanded, thread_position_in_grid.x);",
        header: DeviceSource.metal, ensureRowContiguous: true)

    private static func make(pair: Bool, audit: Bool) -> MLXFast.MLXFastKernel {
        let inputs = ["xRows", "wRows"] + (pair ? ["uRows"] : [])
        let outputs = ["outRows"] + (audit ? (pair ? ["checkW", "checkU"] : ["checkW"]) : [])
        let upper = pair ? "uRows" : "nullptr"
        let first = audit ? "checkW" : "nullptr"
        let second = audit && pair ? "checkU" : "nullptr"
        return MLXFast.metalKernel(
            name: "dm_full_" + (pair ? "gate_up" : "down") + (audit ? "_audit" : "_timed"),
            inputNames: inputs, outputNames: outputs,
            source: """
                device_product<\(pair), \(audit)>(
                    xRows, wRows, \(upper), outRows, \(first), \(second),
                    xRows_shape[1], threadgroup_position_in_grid);
                """,
            header: DeviceSource.metal, ensureRowContiguous: true)
    }

    private static let pair = make(pair: true, audit: false)
    private static let pairAudit = make(pair: true, audit: true)
    private static let down = make(pair: false, audit: false)
    private static let downAudit = make(pair: false, audit: true)

    // The packed control already templates its store type. For audit only,
    // retain FP32, including on tail stores, without touching its arithmetic.
    private static let ordered = MLXFast.metalKernel(
        name: "dm_packed_float_control",
        inputNames: ["codes", "groupScales", "groupBiases", "activations"],
        outputNames: ["resultRows"],
        source: """
            const uint ix = threadgroup_position_in_grid.x
                + (uint(codes_shape[0]) / 64u) * (threadgroup_position_in_grid.y & 3u);
            const uint3 block = uint3(ix / 4u,
                (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
            threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
            qmm_t_nax_staged_impl<bfloat16_t, 64, 4, float, 64, 64, 64, 16>(
                codes, groupScales, groupBiases, activations, resultRows, rhsTiles,
                activations_shape[2], codes_shape[0], activations_shape[1],
                activations_shape[2], block, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            """, header: M5PackedSource.vector, ensureRowContiguous: true)

    static func control32(_ x: MLXArray, _ p: Product) -> MLXArray {
        let n = p.weight.dim(0)
        return ordered([p.weight, p.scales, p.biases, x],
                       grid: (n / 64 * 128, 32, 1), threadGroup: (128, 1, 1),
                       outputShapes: [[1, x.dim(1), n]], outputDTypes: [.float32])[0]
    }

    static func expanded(_ p: Product) -> MLXArray {
        let n = p.weight.dim(0), k = p.weight.dim(1) * 8
        return expansion([p.weight, p.scales, p.biases],
                         grid: (n*k/32, 1, 1), threadGroup: (128, 1, 1),
                         outputShapes: [[n, k]], outputDTypes: [.bfloat16])[0]
    }

    // Unsupported inputs decline before constructing any graph.
    static func run(_ x: MLXArray, _ weights: [Product], audit: Bool = false) -> [MLXArray]? {
        guard host, MLX.Device.defaultDevice().deviceType == .gpu,
              x.ndim == 3, x.dim(0) == 1, rows.contains(x.dim(1)), x.dtype == .bfloat16,
              weights.count == 1 || weights.count == 2 else { return nil }
        let both = weights.count == 2
        let k = both ? 5120 : 17408, n = both ? 17408 : 5120
        guard x.dim(2) == k, weights.allSatisfy({
            $0.weight.shape == [n,k/8] && $0.weight.dtype == .uint32
                && $0.scales.shape == [n,k/64] && $0.scales.dtype == .bfloat16
                && $0.biases.shape == [n,k/64] && $0.biases.dtype == .bfloat16
        }) else { return nil }
        let kernel = both ? (audit ? pairAudit : pair) : (audit ? downAudit : down)
        let cols = both ? 32 : 64
        let dims = [1, x.dim(1), n]
        let checks = audit ? weights.count : 0
        return kernel([x] + weights.map { expanded($0) },
                      grid: (n / cols * 128, 32, 1), threadGroup: (128, 1, 1),
                      outputShapes: Array(repeating: dims, count: checks+1),
                      outputDTypes: [.bfloat16] + Array(repeating: .float32, count: checks))
    }
}

// Probe adapter only. Keep the control's NAX geometry, locality order and
// SwiGLU boundaries. The expansion kernel is solely for coefficient audit.
import MLX
import MLXLMCommon
import Metal

enum DeviceMatrix {
    typealias Product = M5UnifiedPair.Product
    static let rows = [2048,2047,2044,2043]
    private static let supported: Bool = {
        guard let gpu = MTLCreateSystemDefaultDevice() else { return false }
        return gpu.name == "Apple M5 Pro" && gpu.maxThreadsPerThreadgroup.width >= 128
            && gpu.maxThreadgroupMemoryLength >= 2*64*72*2
    }()

    private static let expansion = MLXFast.metalKernel(
        name: "palette_decode_audit",
        inputNames: ["codes","scalesIn","biasIn"], outputNames: ["expanded"],
        source: """
            const int k = codes_shape[1] * 8;
            const int row0 = threadgroup_position_in_grid.y * 64;
            const int col0 = threadgroup_position_in_grid.x * 64;
            threadgroup bfloat16_t tile[64*72];
            QuantizedBlockLoaderStaged<bfloat16_t,64,64,72,128,64,4> loader(
                (const device uint8_t*)codes + row0 * (k/2),
                scalesIn + row0 * (k/64), biasIn + row0 * (k/64), k,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            loader.fetch(col0);
            loader.store(tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int idx = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup;
            const int y = idx >> 1;
            const int x = (idx & 1) * 32;
            STEEL_PRAGMA_UNROLL
            for (short i=0; i<32; i+=4) {
                *(device vec<bfloat16_t,4>*)(expanded + (row0+y)*k + col0+x+i) =
                    *(const threadgroup vec<bfloat16_t,4>*)(tile + y*72 + x+i);
            }
            """, header: PaletteSource.vector, ensureRowContiguous: true)

    static func expanded(_ p: Product) -> MLXArray {
        let n = p.weight.dim(0), k = p.weight.dim(1) * 8
        return expansion([p.weight,p.scales,p.biases],
                         grid: (k/64*128,n/64,1), threadGroup: (128,1,1),
                         outputShapes: [[n,k]], outputDTypes: [.bfloat16])[0]
    }

    private static func makeProduct(control: Bool, audit: Bool) -> MLXFast.MLXFastKernel {
        let result = audit ? "float" : "bfloat16_t"
        return MLXFast.metalKernel(
            name: "palette_" + (control ? "ordered" : "test") + "_" + result,
            inputNames: ["codes","scalesIn","biasIn","activations"], outputNames: ["resultRows"],
            source: """
                const uint ix = threadgroup_position_in_grid.x
                    + (uint(codes_shape[0]) / 64u) * (threadgroup_position_in_grid.y & 3u);
                const uint3 block = uint3(ix / 4u,
                    (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
                threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
                qmm_t_nax_staged_impl<bfloat16_t,64,4,\(result),64,64,64,16>(
                    codes, scalesIn, biasIn, activations, resultRows, rhsTiles,
                    activations_shape[2], codes_shape[0], activations_shape[1],
                    activations_shape[2], block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                """, header: control ? M5PackedSource.vector : PaletteSource.vector,
            ensureRowContiguous: true)
    }
    private static let ordered = makeProduct(control: true,audit: true)
    private static let single = makeProduct(control: false,audit: false)
    private static let singleAudit = makeProduct(control: false,audit: true)

    private static func product(_ x: MLXArray, _ p: Product, control: Bool, audit: Bool) -> MLXArray {
        let n = p.weight.dim(0)
        let op = control ? ordered : (audit ? singleAudit : single)
        return op([p.weight,p.scales,p.biases,x], grid: (n/64*128,32,1), threadGroup: (128,1,1),
                  outputShapes: [[1,x.dim(1),n]], outputDTypes: [audit ? .float32 : .bfloat16])[0]
    }

    static func control32(_ x: MLXArray, _ p: Product) -> MLXArray {
        product(x,p,control: true,audit: true)
    }

    private static func makeFused(audit: Bool) -> MLXFast.MLXFastKernel {
        let checks = audit ? "gateCheck, upCheck, " : ""
        return MLXFast.metalKernel(
            name: "palette_fusion_" + (audit ? "audit" : "timed"),
            inputNames: ["gateCodes", "gateScales", "gateBias", "upCodes", "upScales", "upBias", "activations"],
            outputNames: audit ? ["activeRows","gateCheck","upCheck"] : ["activeRows"],
            source: """
                const uint ix = threadgroup_position_in_grid.x
                    + (uint(gateCodes_shape[0]) / 32u) * (threadgroup_position_in_grid.y & 3u);
                const uint3 block = uint3(ix / 4u,
                    (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
                threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
                m5_gate_up_swiglu<bfloat16_t,64,4,bfloat16_t,64,64,64,16>(
                    gateCodes, gateScales, gateBias, upCodes, upScales, upBias,
                    activations, activeRows, \(checks)rhsTiles,
                    activations_shape[2], gateCodes_shape[0], activations_shape[1],
                    activations_shape[2], block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                """,
            header: PaletteSource.vector + (audit ? PaletteSource.audit : M5UnifiedFusionSource.helper),
            ensureRowContiguous: true)
    }
    private static let fused = makeFused(audit: false)
    private static let fusedAudit = makeFused(audit: true)

    static func run(_ x: MLXArray, _ weights: [Product], audit: Bool = false) -> [MLXArray]? {
        guard supported, MLX.Device.defaultDevice().deviceType == .gpu,
              x.ndim == 3, x.dim(0) == 1, rows.contains(x.dim(1)), x.dtype == .bfloat16,
              weights.count == 1 || weights.count == 2 else { return nil }
        let both = weights.count == 2
        let k = both ? 5120 : 17408, n = both ? 17408 : 5120
        guard x.dim(2) == k, weights.allSatisfy({
            $0.weight.shape == [n,k/8] && $0.weight.dtype == .uint32
                && $0.scales.shape == [n,k/64] && $0.scales.dtype == .bfloat16
                && $0.biases.shape == [n,k/64] && $0.biases.dtype == .bfloat16
        }) else { return nil }
        if both && x.dim(1) <= 2044 {
            let g = weights[0], u = weights[1]
            let op = audit ? fusedAudit : fused
            return op([g.weight,g.scales,g.biases,u.weight,u.scales,u.biases,x],
                      grid: (n/32*128,32,1), threadGroup: (128,1,1),
                      outputShapes: Array(repeating:[1,x.dim(1),n], count:audit ? 3 : 1),
                      outputDTypes: audit ? [.bfloat16,.float32,.float32] : [.bfloat16])
        }
        let results = weights.map { product(x,$0,control: false,audit: audit) }
        let y = audit ? results.map { $0.asType(.bfloat16) } : results
        let out = both ? compiledSiluProduct(y[0],y[1]) : y[0]
        return audit ? [out] + results : [out]
    }
}

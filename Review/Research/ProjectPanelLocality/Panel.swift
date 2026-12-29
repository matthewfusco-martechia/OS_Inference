// Research only. The rearrangement is a flat permutation of uint32 words.
// Scales and biases are reinterpreted as two unsigned 16-bit halves.
import MLX

enum Panel {
    typealias W = M5UnifiedPair.Product
    static let roles = ["gate","up","down","q","o","k","v"]
    static let ns = [17408,17408,5120,5120,5120,1024,1024]
    static let ks = [5120,5120,17408,5120,5120,5120,5120]
    static let widths = [2048,2047,2044,2043]

    private static func writer(_ joined: Bool) -> MLXFast.MLXFastKernel {
        let rows = joined ? 32 : 64
        return MLXFast.metalKernel(
            name: "panel_encode_\(rows)",
            inputNames: ["codesA","scaleA","biasA","codesB","scaleB","biasB"],
            outputNames: ["packedRows"],
            source: """
                const uint t = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
                const uint groups = uint(codesA_shape[1]) / 8u;
                const uint panel = threadgroup_position_in_grid.y;
                const uint g = threadgroup_position_in_grid.x;
                const uint row = panel * \(rows)u + (t % \(rows)u);
                const uint src = row * groups + g;
                const uint dst = (panel * groups + g) * 576u;
                const bool upper = t >= \(rows)u;
                for (uint i = 0; i < 8; ++i) {
                    packedRows[dst + 8*t + i] = upper ? codesB[8*src+i] : codesA[8*src+i];
                }
                const uint s = uint(upper ? scaleB[src] : scaleA[src]);
                const uint b = uint(upper ? biasB[src] : biasA[src]);
                packedRows[dst + 512u + t] = s | (b << 16u);
                """, ensureRowContiguous: true)
    }
    private static let plainWriter = writer(false), pairWriter = writer(true)

    static func valid(_ w: [W]) -> Bool {
        guard w.count == 7 else { return false }
        return w.indices.allSatisfy { i in
            let p = w[i], n = ns[i], k = ks[i]
            return p.weight.shape == [n,k/8] && p.weight.dtype == .uint32
                && p.scales.shape == [n,k/64] && p.scales.dtype == .bfloat16
                && p.biases.shape == [n,k/64] && p.biases.dtype == .bfloat16
        }
    }

    static func encode(_ w: [W], _ fused: Bool) -> [MLXArray] {
        precondition(valid(w))
        return w.indices.compactMap { i -> MLXArray? in
            if fused && i == 1 { return nil }
            let joined = fused && i == 0
            let a = w[i], b = joined ? w[1] : a
            let groups = ks[i]/64, rows = joined ? 32 : 64, n = ns[i]
            let fn = joined ? pairWriter : plainWriter
            return fn([a.weight,a.scales.view(dtype: .uint16),a.biases.view(dtype: .uint16),
                       b.weight,b.scales.view(dtype: .uint16),b.biases.view(dtype: .uint16)],
                      grid: (groups*64,n/rows,1), threadGroup: (64,1,1),
                      outputShapes: [[n,groups*(joined ? 18 : 9)]],outputDTypes: [.uint32])[0]
        }
    }

    static func index(_ role: Int, _ fused: Bool) -> Int {
        fused && role != 0 ? role - 1 : role
    }

    static func accepts(_ x: MLXArray, _ packed: MLXArray, _ role: Int, _ fused: Bool) -> Bool {
        guard ns.indices.contains(role), x.ndim == 3, x.dtype == .bfloat16,
              x.dim(0) == 1, widths.contains(x.dim(1)), x.dim(2) == ks[role],
              (x.dim(1) < 2047) == fused, !fused || role != 1 else { return false }
        let factor = fused && role == 0 ? 18 : 9
        return packed.dtype == .uint32 && packed.shape == [ns[role],ks[role]/64*factor]
    }

    static func local(_ role: Int, _ fused: Bool) -> Bool { role != (fused ? 4 : 3) }

    // Build and cache variants once. The timed A arm calls the original
    // M5Packed or M5UnifiedFusion function, never a regenerated approximation.
    private static func kernel(_ local: Bool, _ audit: Bool, _ pair: Bool = false,
                               _ original: Bool = false) -> MLXFast.MLXFastKernel {
        let output = pair || !audit ? "bfloat16_t" : "float"
        let method = original ? "qmm_t_nax_staged_impl" : (pair ? "panel_fused" : "panel_single")
        let extra = pair && audit ? "gateCheck, upCheck, " : ""
        let weights = original ? "srcRows, scalesIn, biasIn" : "srcRows"
        let suffix = pair ? (audit ? PanelSource.audit : PanelSource.fused) : PanelSource.single
        let preamble = local ? M5PackedSource.vector : M5PackedSource.header
        let loader = local ? PanelSource.vector : PanelSource.plain
        let order = local ? """
            const uint ix = threadgroup_position_in_grid.x
                + (uint(srcRows_shape[0]) / \(pair ? 32 : 64)u) * (threadgroup_position_in_grid.y & 3u);
            const uint3 block = uint3(ix / 4u,
                (threadgroup_position_in_grid.y & ~3u) + (ix & 3u), 0);
            """ : "const uint3 block = threadgroup_position_in_grid;"
        let names = original ? ["srcRows","scalesIn","biasIn","activations"] : ["srcRows","activations"]
        return MLXFast.metalKernel(
            name: "panel_\(method)_\(local ? 1 : 0)_\(audit ? 1 : 0)",
            inputNames: names,
            outputNames: pair && audit ? ["resultRows","gateCheck","upCheck"] : ["resultRows"],
            source: """
                \(order)
                threadgroup bfloat16_t rhsTiles[2 * 64 * 72];
                \(method)<bfloat16_t,64,4,\(output),64,64,64,16>(
                    \(weights), activations, resultRows, \(extra)rhsTiles,
                    activations_shape[2], srcRows_shape[0], activations_shape[1],
                    activations_shape[2], block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
                """, header: original ? preamble : preamble+loader+suffix,ensureRowContiguous: true)
    }
    private static let singles = [kernel(false,false),kernel(true,false)]
    private static let audits = [kernel(false,true),kernel(true,true)]
    private static let controls = [kernel(false,true,false,true),kernel(true,true,false,true)]
    private static let combined = kernel(true,false,true)
    private static let combinedAudit = kernel(true,true,true)

    static func control32(_ x: MLXArray, _ p: W, _ i: Int, _ fused: Bool) -> MLXArray {
        let n = ns[i]
        return controls[local(i,fused) ? 1 : 0]([p.weight,p.scales,p.biases,x],
            grid: (n/64*128,32,1),threadGroup: (128,1,1),
            outputShapes: [[1,x.dim(1),n]],outputDTypes: [.float32])[0]
    }

    static func run(_ x: MLXArray, _ p: [MLXArray], _ i: Int, _ fused: Bool,
                    audit: Bool = false) -> [MLXArray] {
        precondition(ns.indices.contains(i) && p.count == (fused ? 6 : 7))
        let weight = p[index(i,fused)]
        precondition(accepts(x,weight,i,fused))
        let pair = fused && i == 0, mode = local(i,fused) ? 1 : 0
        let fn = pair ? (audit ? combinedAudit : combined) : (audit ? audits : singles)[mode]
        let dtypes: [DType] = pair && audit ? [.bfloat16,.float32,.float32]
                                           : [audit ? .float32 : .bfloat16]
        let n = ns[i]
        return fn([weight,x],grid: (n/(pair ? 32 : 64)*128,32,1),threadGroup: (128,1,1),
                  outputShapes: Array(repeating:[1,x.dim(1),n], count:dtypes.count),outputDTypes:dtypes)
    }
}

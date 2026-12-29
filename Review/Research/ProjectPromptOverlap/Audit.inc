    static func accepts(_ x: MLXArray, _ w: [W], _ i: Int, _ fused: Bool) -> Bool {
        guard valid(w), ns.indices.contains(i), x.ndim == 3, x.dtype == .bfloat16,
              x.dim(0) == 1, widths.contains(x.dim(1)), x.dim(2) == ks[i],
              (x.dim(1) < 2047) == fused, !fused || i != 1 else { return false }
        return true
    }

    static func control32(_ x: MLXArray, _ p: W, _ i: Int, _ fused: Bool) -> MLXArray {
        let mode = local(i,fused) ? "naxlocal64" : "nax64"
        return Original32Packed.run(mode,x,p.weight,p.scales,p.biases)
    }

    static func audit(_ x: MLXArray, _ w: [W], _ i: Int, _ fused: Bool) -> [MLXArray]? {
        guard accepts(x,w,i,fused) else { return nil }
        if fused && i == 0 { return Overlap32Fusion.run(x,w[0],w[1]) }
        let p = w[i], mode = local(i,fused) ? "naxlocal64" : "nax64"
        return [Overlap32Packed.run(mode,x,p.weight,p.scales,p.biases)]
    }

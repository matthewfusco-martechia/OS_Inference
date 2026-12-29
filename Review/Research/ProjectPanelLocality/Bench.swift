    // The pinned checkpoint reader, raw-bit comparator and MLX oracle precede this body.
    static let layerBytes = 185794560

    static func emit(_ record: [String:Any]) throws {
        var line = try JSONSerialization.data(withJSONObject:record,options:[.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    // Walk every original source row in its own order, checking the inverse
    // against all 32 code bytes and both coefficient words, including signs.
    static func inverse(_ w: [Product], _ p: [MLXArray], _ fused: Bool) throws {
        defer { withExtendedLifetime((w,p)) {} }
        guard p.count == (fused ? 6 : 7), p.reduce(0, { $0 + $1.size*4 }) == layerBytes
        else { throw Failure("Packed extent") }
        for i in w.indices {
            try autoreleasepool {
                let joined = fused && i < 2, half = joined && i == 1 ? 32 : 0
                let width = joined ? 32 : 64, n = Panel.ns[i], groups = Panel.ks[i]/64
                let packed = p[Panel.index(i,fused)]
                guard packed.dtype == .uint32, packed.shape == [n,groups*(joined ? 18 : 9)]
                else { throw Failure("Packed geometry") }
                let codes = w[i].weight.asData(access:.noCopyIfContiguous).data
                let scales = w[i].scales.asData(access:.noCopyIfContiguous).data
                let biases = w[i].biases.asData(access:.noCopyIfContiguous).data
                let raw = packed.asData(access:.noCopyIfContiguous).data
                guard raw.count == packed.size*4, codes.count == n*groups*32,
                      scales.count == n*groups*2, biases.count == scales.count
                else { throw Failure("Width guard") }
                try codes.withUnsafeBytes { (c: UnsafeRawBufferPointer) in
                    try scales.withUnsafeBytes { (s: UnsafeRawBufferPointer) in
                        try biases.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                            try raw.withUnsafeBytes { (r: UnsafeRawBufferPointer) in
                                for row in 0..<n {
                                    let lane = row % width + half
                                    for g in 0..<groups {
                                        let id = row*groups + g
                                        let base = ((row/width)*groups + g)*2304
                                        let a = r.baseAddress!.advanced(by:base+32*lane)
                                        let q = c.baseAddress!.advanced(by:32*id)
                                        let coeff = base + 2048 + 4*lane
                                        guard memcmp(a,q,32) == 0,
                                              r[coeff] == s[2*id], r[coeff+1] == s[2*id+1],
                                              r[coeff+2] == b[2*id], r[coeff+3] == b[2*id+1]
                                        else { throw Failure("Rearrangement was not lossless") }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    static func encode(_ w: [Product], _ fused: Bool) throws -> ([MLXArray],[Int]) {
        MLX.Stream.gpu.synchronize()
        let before = Memory.activeMemory
        Memory.peakMemory = 0
        let start = DispatchTime.now().uptimeNanoseconds
        let p = Panel.encode(w,fused)
        eval(p)
        MLX.Stream.gpu.synchronize()
        let elapsed = DispatchTime.now().uptimeNanoseconds - start
        let stats = [Int(elapsed),Memory.peakMemory-before,Memory.activeMemory-before]
        let auditStart = DispatchTime.now().uptimeNanoseconds
        try inverse(w,p,fused)
        return (p,stats + [Int(DispatchTime.now().uptimeNanoseconds - auditStart)])
    }

    static func measure(_ w: [Product], _ p: [MLXArray], _ hashes: [String],
                        _ layer: Int, _ m: Int) throws {
        let fused = m < 2047, seed = 17 + 5120 + m
        let x = MLXRandom.normal([1,m,5120],key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        eval(x)
        guard !Panel.valid(Array(w.dropLast())), !Panel.valid(Array(w.reversed())),
              !Panel.accepts(x,p[0],0,!fused), !Panel.accepts(x,p[0],7,fused),
              !Panel.accepts(x.asType(.float32),p[0],0,fused),
              !Panel.accepts(x,p[0].view(dtype:.float32),0,fused),
              !Panel.accepts(x[0..., ..<1, 0...],p[0],0,fused),
              !Panel.accepts(x,p.last!,0,fused)
        else { throw Failure("Invalid guard accepted") }

        let g = mlx(x,w[0]), u = mlx(x,w[1]), h = compiledSiluProduct(g,u)
        let refs = [g,u,h,mlx(h,w[2])] + w[3...].map { mlx(x,$0) }
        eval(refs)
        for (j,y) in refs.enumerated() {
            guard y.shape == [1,m,Panel.ns[j<2 ? j : j-1]], y.dtype == .bfloat16,
                  isFinite(y).all().item(Bool.self)
            else { throw Failure("Invalid BF16 oracle") }
        }
        // Inspect every FP32 accumulator in a distinct diagnostic launch.
        // Long gate/up also store both accumulators before the original SwiGLU.
        for i in w.indices where !fused || i != 1 {
            try autoreleasepool {
                let a = i == 2 ? h : x
                let y = Panel.run(a,p,i,fused,audit:true)
                eval(y)
                let joined = fused && i == 0
                if joined {
                    guard try diff(y[0],h) == 0 else { throw Failure("Fused activation") }
                }
                for j in (joined ? [0,1] : [i]) {
                    let ordered = Panel.control32(a,w[j],j,fused)
                    guard isFinite(ordered).all().item(Bool.self),
                          try diff(ordered,y[joined ? j+1 : 0]) == 0,
                          try diff(ordered.asType(.bfloat16),refs[j<2 ? j : j+1]) == 0
                    else { throw Failure("Product or cast mismatch") }
                }
            }
        }

        func outputs(_ all: Bool, _ tile: Bool) throws -> [MLXArray] {
            func product(_ i: Int, _ a: MLXArray) -> MLXArray {
                if tile { return Panel.run(a,p,i,fused)[0] }
                let mode = Panel.local(i,fused) ? "naxlocal64" : "nax64"
                let e = w[i]
                return M5Packed.run(mode,a,e.weight,e.scales,e.biases)
            }
            var y = [MLXArray]()
            let active: MLXArray
            if fused {
                if tile {
                    active = product(0,x)
                } else {
                    guard let val = M5UnifiedFusion.run(x,w[0],w[1])
                    else { throw Failure("Missing fused control") }
                    active = val
                }
            } else {
                let gate = product(0,x), up = product(1,x)
                y += [gate,up]
                active = compiledSiluProduct(gate,up)
            }
            y += [active,product(2,active)]
            if all {
                for i in 3..<7 { y.append(product(i,x)) }
            }
            return y
        }
        func timed(_ all: Bool, _ tile: Bool) throws -> ([MLXArray],[Int]) {
            MLX.Stream.gpu.synchronize()
            let before = Memory.activeMemory
            Memory.peakMemory = 0
            let start = DispatchTime.now().uptimeNanoseconds
            let out = try outputs(all,tile)
            eval(out)
            MLX.Stream.gpu.synchronize()
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            return (out,[tile ? 1 : 0,Int(elapsed),Memory.peakMemory-before])
        }
        var counts = 0, samples = [String:[[Int]]]()
        for all in [true,false] {
            var times = [[Int]]()
            let expected = Array(refs[(fused ? 2 : 0)..<(all ? 8 : 4)])
            for first in [false,false,true,true,false] {
                try autoreleasepool {
                    let left = try timed(all,first), right = try timed(all,!first)
                    for (out,cost) in [left,right] {
                        guard out.count == expected.count else { throw Failure("Missing output") }
                        for j in out.indices {
                            guard try diff(out[j],expected[j]) == 0 else { throw Failure("Timed output") }
                            counts += 1
                        }
                        times.append(cost)
                    }
                }
            }
            samples[all ? "all" : "ffn"] = times
        }
        try emit(["layer":layer,"m":m,"seed":seed,"input":hash(x),"weights":hashes,
                  "refs":refs.map { hash($0) },"guards":8,"fp32_products":7,
                  "checked_bf16":counts,"errors":0,"times":samples])
    }

    static func main() throws {
        guard CommandLine.arguments.count == 1,
              let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"],
              path == "../qwen/profile", let gpu = MTLCreateSystemDefaultDevice(),
              gpu.name == "Apple M5 Pro", gpu.maxThreadsPerThreadgroup.width >= 128,
              gpu.maxThreadgroupMemoryLength >= 2*64*72*2,
              ProcessInfo.processInfo.physicalMemory == 51539607552,
              MLX.Device.defaultDevice().deviceType == .gpu
        else { throw Failure("Unexpected device or checkpoint") }
        let checkpoint = try Checkpoint(path)
        let files = try checkpoint.views()
        func load(_ layer: Int) throws -> ([Product],[String]) {
            let entries = try Panel.roles.indices.map { i in
                let parent = i < 3 ? "mlp" : "self_attn"
                return try checkpoint.load("model.layers.\(layer).\(parent).\(Panel.roles[i])_proj",
                                           files:files,n:Panel.ns[i],k:Panel.ks[i])
            }
            return (entries.map { $0.0 },entries.map { $0.1 })
        }
        try emit(["device":gpu.name,"ram_bytes":ProcessInfo.processInfo.physicalMemory])
        for layer in 0..<39 {
            try autoreleasepool {
                let (w,hashes) = try load(layer)
                let first = layer % 2 == 1
                var samples = [[Int]](), warm = [[Int]]()
                for fused in [first,!first] {
                    let length = fused ? 32704 : 8192
                    if layer == 0 {
                        let initCost = try autoreleasepool { try encode(w,fused).1 }
                        warm.append([length] + initCost)
                    }
                    let stats = try autoreleasepool { try encode(w,fused).1 }
                    samples.append([length] + stats)
                }
                try emit(["layer":layer,"weights":hashes,"bytes":layerBytes,
                          "warm":warm,"reorders":samples,"inverse_errors":0])
            }
            Memory.clearCache()
        }
        for layer in [0,19,38] {
            let (w,hashes) = try load(layer)
            for fused in [false,true] {
                try autoreleasepool {
                    let (p,_) = try encode(w,fused)
                    for m in Panel.widths where (m < 2047) == fused {
                        try autoreleasepool { try measure(w,p,hashes,layer,m) }
                        Memory.clearCache()
                    }
                }
            }
        }
    }
}

// The generator prepends the previously verified checkpoint loader.
import MLXLMCommon

@main private enum PairProbe {
    static func hash(_ x: MLXArray) -> String {
        defer { withExtendedLifetime(x) {} }
        return SHA256.hash(data: x.asData(access: .noCopyIfContiguous).data)
            .map { String(format: "%02x", $0) }.joined()
    }
    static func exact(_ y: MLXArray, _ truth: MLXArray) throws {
        guard y.shape == truth.shape, y.dtype == .bfloat16, truth.dtype == .bfloat16,
              (y.view(dtype: .uint16) .!= truth.view(dtype: .uint16)).asType(.int32)
                .sum().item(Int.self) == 0 else { throw Failure("Changed BF16 words") }
    }

    static func probe(_ w: [Product], _ digests: [String], _ layer: Int,
                      _ n: Int, _ later: Int) throws {
        let width = n == 8192 ? 2048 : 2044
        let start = width * later
        let m = min(width,n - 1 - start), end = start + m
        let scale = pow(Float(128), -0.5)
        guard later % 2 == 1, start >= width, end <= n-1, m >= width-1,
              w.count == 3, w[0].accepts(17408), w[1].accepts(17408),
              w[2].weight.shape == [5120,2176], w[2].scales.shape == [5120,272],
              w[2].biases.shape == [5120,272] else { throw Failure("Unexpected pair") }
        let x = MLXRandom.normal([1,width,5120],
                                  key: MLXRandom.key(UInt64(17+5120+width))).asType(.bfloat16)
        // begin history fixture
        let capacity = ((n + 64 + 1024 + 511) / 512) * 512
        // @HISTORY_INPUT
        // end history fixture
        let g = w[0], u = w[1], d = w[2]
        func mlx(_ input: MLXArray, _ p: Product) -> MLXArray {
            quantizedMM(input, p.weight, scales: p.scales, biases: p.biases,
                        transpose: true, groupSize: 64, bits: 4)
        }
        func packedProduct(_ input: MLXArray, _ p: Product) -> MLXArray {
            M5Packed.run("naxlocal64", input, p.weight, p.scales, p.biases)
        }
        func ffn() throws -> MLXArray {
            if n == 8192 {
                let h = compiledSiluProduct(packedProduct(x,g),packedProduct(x,u))
                return packedProduct(h,d)
            }
            guard let h = M5UnifiedFusion.run(x,g,u) else { throw Failure("Missing fused control") }
            return packedProduct(h,d)
        }
        func mlxAttention() -> MLXArray {
            MLXFast.scaledDotProductAttention(queries: q, keys: dense(0,k), values: dense(3,v),
                                             scale: scale, mask: .causal)
        }
        func attention() throws -> MLXArray {
            if n == 8192 { return mlxAttention() }
            guard let y = M5AttentionNext.run("resident",q,state,k,v,start,scale)
            else { throw Failure("Missing resident control") }
            return y
        }

        let home = MLX.Stream.gpu
        guard MLX.Stream.defaultStream == home,
              M5AttentionNext.run("resident",q,state,k,v,0,scale) == nil,
              M5AttentionNext.run("resident",q,state,k,v,capacity,scale) == nil,
              M5AttentionNext.run("resident",q,Array(state.dropLast()),k,v,start,scale) == nil
        else { throw Failure("Guard failure") }
        // The cache has already been appended at this dependency cut.
        // Conversion and the live BF16 override are repeated in both arms.
        let refF = mlx(compiledSiluProduct(mlx(x,g),mlx(x,u)),d)
        let refA = mlxAttention()
        eval(x,refF,refA)
        guard refF.shape == [1,width,5120], refA.shape == [1,40,m,128],
              isFinite(refF).all().item(Bool.self), isFinite(refA).all().item(Bool.self)
        else { throw Failure("Invalid reference") }
        try MLX.Stream.withNewDefaultStream {
            guard MLX.Stream.gpu != home else { throw Failure("Expected another GPU stream") }
            let candidate: [MLXArray]
            if n == 32704 {
                guard let y = M5AttentionNext.convert("resident",state,k,v,start)
                else { throw Failure("Conversion guard") }
                candidate = y.map { $0.transposed(0,2,1,3) }
            } else {
                candidate = [dense(0,k),dense(3,v)]
            }
            eval(candidate)
            MLX.Stream.gpu.synchronize()
            try exact(candidate[0],dense(0,k))
            try exact(candidate[1],dense(3,v))
        }
        guard MLX.Stream.gpu == home else { throw Failure("Default stream changed") }

        func timed(_ dual: Bool) throws -> (MLXArray,MLXArray,[Int]) {
            home.synchronize()
            let before = Memory.activeMemory
            Memory.peakMemory = 0
            let begin = DispatchTime.now().uptimeNanoseconds
            let earlier = try ffn()
            asyncEval(earlier)
            func laterOperation() throws -> (MLXArray,Int) {
                let current = MLX.Stream.gpu
                let changed = current != home
                guard changed == dual, MLX.Stream.defaultStream == current else {
                    throw Failure("Incorrect stream placement")
                }
                let y = try attention()
                eval(y)
                current.synchronize()
                return (y,changed ? 2 : 1)
            }
            let next: (MLXArray,Int)
            if dual {
                next = try MLX.Stream.withNewDefaultStream { try laterOperation() }
            } else {
                next = try laterOperation()
            }
            home.synchronize()
            let ns = DispatchTime.now().uptimeNanoseconds - begin
            let peak = max(0,Memory.peakMemory - before)
            guard home == MLX.Stream.gpu else { throw Failure("Stream leak") }
            return (earlier,next.0,[next.1,Int(ns),peak])
        }
        var samples = [[Int]]()
        for first in [false,false,true,true,false,true,false,false,true] {
            try autoreleasepool {
                let a = try timed(first)
                let b = try timed(!first)
                // Retain all four outputs through the pair. Compare every
                // word, including signs of zeros, after both intervals.
                try exact(a.0,refF)
                try exact(a.1,refA)
                try exact(b.0,refF)
                try exact(b.1,refA)
                samples.append(a.2)
                samples.append(b.2)
            }
        }
        let row: [String:Any] = [
            "model":"Qwen3-14B", "device":"Apple M5 Pro", "ram_bytes":ProcessInfo.processInfo.physicalMemory,
            "n":n, "layer":layer, "start":start, "m":m, "width":width, "capacity":capacity,
            "route":n == 8192 ? "m5extended" : "m5attnl",
            "seed":seed, "weights":digests, "input":hash(x), "ffn":hash(refF),
            "attention":hash(refA), "kv_words":2*end*8*128, "output_words":(width+m)*5120,
            "word_errors":0, "guards":3, "samples":samples,
        ]
        var line = try JSONSerialization.data(withJSONObject:row,options:[.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func main() throws {
        guard CommandLine.arguments.count == 1,
              let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty,
              MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro",
              ProcessInfo.processInfo.physicalMemory == 51539607552,
              MLX.Device.defaultDevice().deviceType == .gpu
        else { throw Failure("Expected the M5 Pro checkpoint") }
        let checkpoint = try Checkpoint(path)
        let files = try checkpoint.views()
        for layer in [0,19,38] {
            let loaded = try ["gate_proj","up_proj","down_proj"].map { name in
                try checkpoint.load("model.layers.\(layer).mlp." + name, files: files,
                                    n: name == "down_proj" ? 5120 : 17408,
                                    k: name == "down_proj" ? 17408 : 5120)
            }
            for n in [8192,32704] {
                let chunks = n == 8192 ? 4 : 16
                for index in stride(from:1,to:chunks,by:2) {
                    try autoreleasepool {
                        try probe(loaded.map { $0.0 },loaded.map { $0.1 },layer,n,index)
                    }
                    Memory.clearCache()
                }
            }
        }
    }
}

// The stager prepends the existing M5 checkpoint reader.
import MLXLMCommon

@main private enum DeviceProbe {
    static func hash(_ x: MLXArray) -> String {
        defer { withExtendedLifetime(x) {} }
        return SHA256.hash(data: x.asData(access: .noCopyIfContiguous).data)
            .map { String(format: "%02x", $0) }.joined()
    }

    // Include signed zeros. Only launch a count kernel after a CPU byte mismatch.
    static func diff(_ a: MLXArray, _ b: MLXArray) throws -> Int {
        eval(a, b)
        guard a.dtype == b.dtype, a.shape == b.shape, a.dtype == .bfloat16 || a.dtype == .float32
        else { throw Failure("Unexpected type or extent") }
        defer { withExtendedLifetime((a,b)) {} }
        let l = a.asData(access: .noCopyIfContiguous).data
        let r = b.asData(access: .noCopyIfContiguous).data
        guard l.count == r.count, l.count == a.size * (a.dtype == .bfloat16 ? 2 : 4)
        else { throw Failure("Unexpected byte extent") }
        let exact = l.withUnsafeBytes { (p: UnsafeRawBufferPointer) in
            r.withUnsafeBytes { (q: UnsafeRawBufferPointer) in
                memcmp(p.baseAddress!, q.baseAddress!, p.count) == 0
            }
        }
        if exact { return 0 }
        let d: DType = a.dtype == .bfloat16 ? .uint16 : .uint32
        let count = (a.view(dtype: d) .!= b.view(dtype: d)).asType(.int32).sum().item(Int.self)
        guard count > 0 else { throw Failure("Word and byte checks disagree") }
        return count
    }

    static func mlx(_ x: MLXArray, _ p: Product) -> MLXArray {
        quantizedMM(x, p.weight, scales: p.scales, biases: p.biases,
                    transpose: true, groupSize: 64, bits: 4)
    }

    static func packed(_ x: MLXArray, _ p: Product) -> MLXArray {
        M5Packed.run("naxlocal64", x, p.weight, p.scales, p.biases)
    }

    static func candidate(_ x: MLXArray, _ weights: [Product], audit: Bool = false) throws -> [MLXArray] {
        guard let y = DeviceMatrix.run(x, weights, audit: audit),
              y.count == (audit ? weights.count + 1 : 1)
        else { throw Failure("Unsupported candidate") }
        return y
    }

    static func inspect(_ x: MLXArray, _ weights: [Product],
                        _ refs: [MLXArray], _ expected: MLXArray) throws -> [Int] {
        let probe = try candidate(x, weights, audit: true)
        eval(probe)
        var errors = [Int]()
        for i in weights.indices {
            try autoreleasepool {
                let ordered = DeviceMatrix.control32(x, weights[i])
                guard ordered.dtype == .float32, isFinite(ordered).all().item(Bool.self),
                      try diff(ordered.asType(.bfloat16), refs[i]) == 0
                else { throw Failure("Ordered packed reference did not reproduce MLX") }
                errors.append(try diff(ordered, probe[i+1]))
            }
        }
        errors.append(try diff(expected, probe[0]))
        errors.append(try diff(expected, candidate(x, weights)[0]))
        return errors
    }

    static func measure(_ w: [Product], _ hashes: [String], _ expansion: [Int],
                        _ layer: Int, _ m: Int) throws {
        let g = w[0], u = w[1], d = w[2]
        let seed = 17 + 5120 + m
        let x = MLXRandom.normal([1,m,5120], key: MLXRandom.key(UInt64(seed))).asType(.bfloat16)
        eval(x)
        let invalid = Product(weight: g.weight, scales: g.scales, biases: d.biases)
        guard DeviceMatrix.run(x, []) == nil, DeviceMatrix.run(x, w) == nil,
              DeviceMatrix.run(x, [g]) == nil, DeviceMatrix.run(x, [invalid,u]) == nil,
              DeviceMatrix.run(x.asType(.float32), [g,u]) == nil,
              DeviceMatrix.run(x.reshaped(m,5120), [g,u]) == nil,
              DeviceMatrix.run(x[0..., ..<1, 0...], [g,u]) == nil,
              DeviceMatrix.run(x, [u,d]) == nil
        else { throw Failure("Invalid candidate guard") }

        let gate = mlx(x,g), up = mlx(x,u)
        let active = compiledSiluProduct(gate, up)
        let down = mlx(active,d)
        let refs = [gate, up, active, down]
        eval(refs)
        for (i,y) in refs.enumerated() {
            guard y.shape == [1,m,i == 3 ? 5120 : 17408], y.dtype == .bfloat16,
                  isFinite(y).all().item(Bool.self)
            else { throw Failure("Invalid MLX reference") }
        }
        let a = try autoreleasepool { try inspect(x,[g,u],[gate,up],active) }
        let b = try autoreleasepool { try inspect(active,[d],[down],down) }
        let producer = a.allSatisfy { $0 == 0 } && expansion.prefix(2).allSatisfy { $0 == 0 }
        let consumer = b.allSatisfy { $0 == 0 } && expansion[2] == 0

        func output(_ role: String, _ test: Bool) throws -> MLXArray {
            if role == "down" { return test ? try candidate(active,[d])[0] : packed(active,d) }
            let h: MLXArray
            if test {
                h = try candidate(x,[g,u])[0]
            } else if m > 2044 {
                h = compiledSiluProduct(packed(x,g), packed(x,u))
            } else {
                guard let y = M5UnifiedFusion.run(x,g,u) else { throw Failure("Missing fused control") }
                h = y
            }
            if role == "producer" { return h }
            return test && role == "all" ? try candidate(h,[d])[0] : packed(h,d)
        }

        func timed(_ role: String, _ test: Bool) throws -> (MLXArray, [Int]) {
            MLX.Stream.gpu.synchronize()
            let before = Memory.activeMemory
            Memory.peakMemory = 0
            let start = DispatchTime.now().uptimeNanoseconds
            let y = try output(role,test)
            eval(y)
            MLX.Stream.gpu.synchronize()
            let duration = DispatchTime.now().uptimeNanoseconds - start
            return (y, [test ? 1 : 0, Int(duration), max(0, Memory.peakMemory - before)])
        }

        var samples = [String:[[Int]]]()
        // A failed branch has no timings. Check both native controls even
        // then, so a stopped branch is still tied to the inputs it replaced.
        for (role, allowed) in [("producer",producer), ("down",consumer),
                                ("block",producer), ("all",producer && consumer)] {
            let expected = role == "producer" ? active : down
            if !allowed {
                guard try diff(expected,output(role,false)) == 0 else { throw Failure("Control mismatch") }
                continue
            }
            var times = [[Int]]()
            // First pair warms both graphs. AB BA BA AB are the measured pairs.
            for first in [false,false,true,true,false] {
                try autoreleasepool {
                    let l = try timed(role,first)
                    let r = try timed(role,!first)
                    guard try diff(expected,l.0) == 0, try diff(expected,r.0) == 0
                    else { throw Failure("Measured result mismatch") }
                    times.append(l.1)
                    times.append(r.1)
                }
            }
            samples[role] = times
        }
        let row: [String:Any] = [
            "device":"Apple M5 Pro", "ram_bytes":ProcessInfo.processInfo.physicalMemory,
            "seed":seed, "m":m, "layer":layer, "guards":8, "weights":hashes,
            "input":hash(x), "refs":refs.map { hash($0) }, "expansion_errors":expansion,
            "producer_errors":a, "down_errors":b, "times":samples, "timed_errors":0,
        ]
        var line = try JSONSerialization.data(withJSONObject:row, options:[.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func main() throws {
        guard CommandLine.arguments.count == 1,
              let path = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"], !path.isEmpty,
              MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro",
              ProcessInfo.processInfo.physicalMemory == 51539607552,
              MLX.Device.defaultDevice().deviceType == .gpu
        else { throw Failure("Expected checkpoint on Apple M5 Pro 48 GiB") }
        let checkpoint = try Checkpoint(path)
        let files = try checkpoint.views()
        for layer in [0,19,38] {
            let loaded = try ["gate_proj","up_proj","down_proj"].map { name in
                try checkpoint.load("model.layers.\(layer).mlp." + name, files: files,
                                    n: name == "down_proj" ? 5120 : 17408,
                                    k: name == "down_proj" ? 17408 : 5120)
            }
            let products = loaded.map { $0.0 }
            let errors = try products.map { p in
                try autoreleasepool {
                    let dense = dequantized(p.weight, scales: p.scales, biases: p.biases,
                                            groupSize: 64, bits: 4, dtype: .bfloat16)
                    return try diff(dense, DeviceMatrix.expanded(p))
                }
            }
            for m in DeviceMatrix.rows {
                try autoreleasepool {
                    try measure(products, loaded.map { $0.1 }, errors, layer, m)
                }
                Memory.clearCache()
            }
        }
    }
}

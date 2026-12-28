// One synthetic post-normalization matrix and three seeded affine4 weights
// per case. Only the FFN graph and its completion are inside each timing.
import CryptoKit
import Darwin
import Foundation
import Metal
import MLX
import MLXLMCommon

private struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

@main private enum FragmentBench {
    typealias Product = M5UnifiedPair.Product
    static let rows = [2048,2047,2044,2043]
    static let order = [[0,1,2],[2,1,0],[1,2,0],[0,2,1],[2,0,1],[1,0,2]]
    static let k = 5120, f = 17408
    static let seeds = [7091,7193,7211]

    static func hash(_ x: MLXArray) -> String {
        let data = x.asData(access: .noCopyIfContiguous).data
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func packed(_ outputs: Int, _ inputs: Int, _ seed: Int) throws -> Product {
        let w = MLXRandom.normal([outputs, inputs],key: MLXRandom.key(UInt64(seed)))
        let (codes,scales,bias) = quantized((w * Float(0.0078125)).asType(.bfloat16),
                                            groupSize: 64,bits: 4)
        guard let bias else { throw Failure("Missing affine bias") }
        eval(codes,scales,bias)
        return Product(weight: codes,scales: scales,biases: bias)
    }

    static func exact(_ value: MLXArray, _ expected: MLXArray, _ label: String) throws {
        guard value.shape == expected.shape, value.dtype == .bfloat16,
              expected.dtype == .bfloat16 else { throw Failure("Wrong extent for \(label)") }
        let a = value.asData(access: .noCopyIfContiguous).data
        let b = expected.asData(access: .noCopyIfContiguous).data
        defer { withExtendedLifetime((value,expected)) {} }
        guard a.count == expected.size * 2, b.count == a.count else { throw Failure("Wrong bytes") }
        let match = a.withUnsafeBytes { (x: UnsafeRawBufferPointer) in
            b.withUnsafeBytes { (y: UnsafeRawBufferPointer) in
                memcmp(x.baseAddress!,y.baseAddress!,x.count) == 0
            }
        }
        if !match { throw Failure("BF16 mismatch in \(label)") }
    }

    static func one(_ m: Int, _ seed: Int, _ gain: Float, _ gate: Product,
                    _ up: Product, _ down: Product, _ hashes: [String]) throws {
        let x = (MLXRandom.normal([1,m,k],key: MLXRandom.key(UInt64(seed+m))) * gain).asType(.bfloat16)
        eval(x)
        let wrong = Product(weight: down.weight,scales: down.scales,biases: gate.biases)
        guard ProjectFragments.run(x.asType(.float32),gate,up,down) == nil,
              ProjectFragments.run(x[0..., ..<1, 0...],gate,up,down) == nil,
              ProjectFragments.run(x,down,up,down) == nil,
              ProjectFragments.run(x,gate,down,down) == nil,
              ProjectFragments.run(x,gate,up,gate) == nil,
              ProjectFragments.run(x,gate,up,wrong) == nil
        else { throw Failure("Missing guard") }

        func original(_ input: MLXArray, _ p: Product) -> MLXArray {
            quantizedMM(input,p.weight,scales: p.scales,biases: p.biases,
                        transpose: true,groupSize: 64,bits: 4)
        }
        func staged(_ input: MLXArray, _ p: Product) -> MLXArray {
            M5Packed.run("naxlocal64",input,p.weight,p.scales,p.biases)
        }
        func separate() -> MLXArray {
            compiledSiluProduct(staged(x,gate),staged(x,up))
        }
        func fused() throws -> MLXArray {
            guard let a = M5UnifiedFusion.run(x,gate,up) else { throw Failure("Missing fused parent") }
            return a
        }
        func candidate() throws -> (image: MLXArray, output: MLXArray) {
            guard let result = ProjectFragments.run(x,gate,up,down) else { throw Failure("Unexpected fallback") }
            return result
        }
        func output(_ method: Int) throws -> MLXArray {
            switch method {
            case 0: return staged(separate(),down)
            case 1: return staged(try fused(),down)
            case 2: return try candidate().output
            default: throw Failure("Unknown method")
            }
        }

        let active = compiledSiluProduct(original(x,gate),original(x,up))
        let ref = original(active,down)
        eval(active,ref)
        guard active.shape == [1,m,f], ref.shape == [1,m,k],
              isFinite(active).all().item(Bool.self), isFinite(ref).all().item(Bool.self)
        else { throw Failure("Invalid MLX reference") }
        try autoreleasepool {
            let old = separate(), parent = try fused(), a = try candidate()
            // Physical axes are tile row, tile column, row bit 2, column
            // bit 3, low row bits, column bit 2, row bit 3, low column bits.
            let restored = a.image.reshaped(128,1088,2,2,4,2,2,4)
                .transposed(0,6,2,4,1,3,5,7).reshaped(1,2048,f)
            let last = active[0..., (m-1)..<m, 0...]
            let padded = m == 2048 ? active :
                concatenated([active]+Array(repeating: last,count: 2048-m),axis: 1)
            eval([old,parent,restored,padded,a.output])
            try exact(old,active,"separate activation")
            try exact(parent,active,"parent activation")
            try exact(restored,padded,"inverse with clamped tail")
            try exact(a.output,ref,"initial candidate output")
        }
        var times = [[Int]]()
        func round(_ methods: [Int], timed: Bool) throws {
            try autoreleasepool {
                var results = [MLXArray]()
                for method in methods {
                    MLX.Stream.gpu.synchronize()
                    let before = Memory.activeMemory
                    Memory.peakMemory = 0
                    let start = DispatchTime.now().uptimeNanoseconds
                    let y = try output(method)
                    eval(y)
                    MLX.Stream.gpu.synchronize()
                    let elapsed = Int(DispatchTime.now().uptimeNanoseconds - start)
                    let growth = max(0,Memory.peakMemory-before)
                    results.append(y)
                    if timed { times.append([method,elapsed,growth]) }
                }
                for y in results { try exact(y,ref,"full FFN") }
            }
        }
        try round([0,1,2],timed:false)
        for methods in order { try round(methods,timed:true) }
        let report: [String:Any] = [
            "device":"Apple M5 Pro","ram":ProcessInfo.processInfo.physicalMemory,
            "source":"@IDENTITY","weights":hashes,"input":hash(x),"activation":hash(active),"output":hash(ref),
            "seed":seed,"gain":gain,"m":m,"guards":6,"inverse_words":2048*f,
            "checked_activation_words":2*m*f+2048*f,"checked_output_words":(times.count+4)*m*k,
            "times":times
        ]
        var line = try JSONSerialization.data(withJSONObject:report,options:[.sortedKeys])
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func measure(_ seed: Int, _ gain: Float) throws {
        let gate = try packed(f,k,seed)
        let up = try packed(f,k,seed+1)
        let down = try packed(k,f,seed+2)
        let hashes = [gate,up,down].flatMap { [hash($0.weight),hash($0.scales),hash($0.biases)] }
        for m in rows {
            try autoreleasepool { try one(m,seed,gain,gate,up,down,hashes) }
            Memory.clearCache()
        }
    }

    static func main() {
        do {
            let env = ProcessInfo.processInfo.environment
            guard MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro",
                  ProcessInfo.processInfo.physicalMemory == 48 * 1024 * 1024 * 1024,
                  MLX.Device.defaultDevice().deviceType == .gpu,
                  env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1"
            else { throw Failure("Expected the exclusive 48 GiB M5 Pro queue") }
            for (seed,gain) in zip(seeds,[Float(1),Float(0.125),Float(8)]) {
                try autoreleasepool { try measure(seed,gain) }
            }
            MLX.Stream.gpu.synchronize()
        } catch {
            FileHandle.standardError.write(Data("Fragment experiment failed \(error)\n".utf8))
            exit(1)
        }
    }
}

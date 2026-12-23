// Research-only grouped Qwen3-14B adapter. Compiled into the isolated M4 build.
import Accelerate
import Foundation
import MLX
import MLXNN

enum DayPlan {
    static let name = ProcessInfo.processInfo.environment["OS_DAY_PLAN"] ?? "control"
    static let limit = Int(ProcessInfo.processInfo.environment["OS_DAY_CACHE"] ?? "0") ?? 0
    static let pipeline = ["flow","flowb","flowc","flowd"].contains(name)
    static let reuse = name != "control" && name != "cap"
    static let joint = ["pair","flowb","flowc"].contains(name)
    static let trace = ProcessInfo.processInfo.environment["OS_DAY_TRACE"] == "1"
    static func leading(_ block: Int) -> (Int,Int)? {
        guard pipeline, (1...3).contains(block) else { return nil }
        // The CPU projects completed rows while the GPU processes the longer causal suffix.
        let e = [0, 2048, 2688, 3200][block] + (name == "flowc" ? 256 : name == "flowd" ? -256 : 0)
        return (e, e + [0, 768, 640, 512][block])
    }
    static func schedule(m: Int, n: Int, k: Int, suggested: Int) -> Int {
        guard reuse, m > 4096 else { return suggested }
        if n == 17408 { return name == "wide" ? 5888 : m >= 7500 ? 5632 : 5504 }
        if k == 17408 { return name == "wide" ? 1664 : 1536 }
        return name == "wide" ? 2432 : 2304
    }
}

// The MLX finalizer returns storage only once every GPU consumer has released
// its array. One output per exact byte count, with a hard cap across all sizes.
final class DayScratch: @unchecked Sendable {
    private let lock = NSLock()
    private var slots: [Int:UnsafeMutableRawPointer] = [:]
    private var held = 0
    func take(_ bytes: Int) -> UnsafeMutableRawPointer {
        if DayPlan.reuse {
            lock.lock()
            let p = slots.removeValue(forKey: bytes)
            if p != nil { held -= bytes }
            lock.unlock()
            if let p { return p }
        }
        var p: UnsafeMutableRawPointer?
        precondition(posix_memalign(&p, Int(getpagesize()), bytes) == 0)
        return p!
    }
    func put(_ ptr: UnsafeMutableRawPointer, _ bytes: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard DayPlan.reuse && slots[bytes] == nil && held + bytes <= 400 * 1024 * 1024 else {
            free(ptr)
            return
        }
        slots[bytes] = ptr
        held += bytes
    }
    func empty() {
        lock.lock()
        for ptr in slots.values { free(ptr) }
        slots.removeAll()
        held = 0
        lock.unlock()
    }
    deinit { empty() }

    // Always compute entire dot products. No split over the reduction dimension.
    func product(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let m = a.dim(1), n = b.dim(0), k = a.dim(2)
        precondition(a.shape == [1,m,k] && b.shape == [n,k] && a.dtype == .float32 && b.dtype == .float32)
        precondition(m > 0 && m <= 8192 && n > 0 && n <= 17408 && (k == 5120 || k == 17408))
        let bytes = m * n * MemoryLayout<Float>.stride
        let base = take(bytes)
        withExtendedLifetime((a,b)) {
            a.asData(access: .noCopyIfContiguous).data.withUnsafeBytes { x in
                b.asData(access: .noCopyIfContiguous).data.withUnsafeBytes { w in
                    precondition(x.count == m*k*4 && w.count == n*k*4)
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,Int32(m),Int32(n),Int32(k),
                        1,x.baseAddress!.assumingMemoryBound(to:Float.self),Int32(k),
                        w.baseAddress!.assumingMemoryBound(to:Float.self),Int32(k),
                        0,base.assumingMemoryBound(to:Float.self),Int32(n))
                }
            }
        }
        return MLXArray(rawPointer:base,[1,m,n],dtype:.float32) { [self] in put(base,bytes) }
    }
}

// Capture the input to the residual addition only for grouped calls. Reuse
// the original RMSNorm arithmetic and weight. Clear the view after every layer.
final class DayTap: RMSNorm {
    let work: AttentionWork
    init(_ original: RMSNorm, _ work: AttentionWork) throws {
        self.work = work
        super.init(dimensions: 5120, eps: original.eps)
        try update(parameters: ModuleParameters.unflattened([("weight", original.weight)]), verify:[.all])
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        if x.ndim == 3 && x.dim(1) >= 6144 { work.residual = x }
        return super.callAsFunction(x)
    }
}

extension AttentionWork {
    static func dense(_ layer: QuantizedLinear) -> MLXArray {
        dequantized(layer.weight, scales:layer.scales, biases:layer.biases,
                    groupSize:64, bits:4, dtype:.bfloat16)
    }
    func earlyProjection(_ dense: MLXArray, pool: DayScratch) -> MLXArray? {
        guard let p = segments, let x = residual, let post, let gate, let up else { return nil }
        segments = nil
        residual = nil
        let m = p.first.dim(1)
        let lhs = p.first.asType(.float32)
        let rhs = dense.asType(.float32)
        let gateWeight = Self.dense(gate).asType(.float32)
        let upWeight = Self.dense(up).asType(.float32)
        eval(lhs, rhs)
        asyncEval([p.middle, gateWeight, upWeight])
        let projected = pool.product(lhs,rhs).asType(.bfloat16)
        let normalized = post(x[0...,..<m,0...] + projected).asType(.float32)
        let rest = matmul(concatenated([p.middle,p.last],axis:1),dense.T)
        eval([normalized,gateWeight,upWeight])
        asyncEval(rest)
        firstGate = pool.product(normalized,gateWeight).asType(.bfloat16)
        firstUp = pool.product(normalized,upWeight).asType(.bfloat16)
        return concatenated([projected,rest],axis:1)
    }

    // Schedule the two parallel linears in one submission. Only the input
    // widening is shared. The original fused SwiGLU still runs in the model.
    func paired(_ x: MLXArray, _ g: MLXArray, pool: DayScratch) -> MLXArray? {
        guard let up else { return nil }
        let u = Self.dense(up)
        let columns = DayPlan.schedule(m:x.dim(1),n:17408,k:5120,suggested:5376)
        let a = x.asType(.float32)
        let b = g[..<columns].asType(.float32)
        let c = u[..<columns].asType(.float32)
        let gr = matmul(x, g[columns...].T)
        let ur = matmul(x, u[columns...].T)
        eval([a,b,c])
        asyncEval([gr,ur])
        let gl = pool.product(a,b).asType(.bfloat16)
        let ul = pool.product(a,c).asType(.bfloat16)
        let gv = concatenated([gl,gr],axis:2)
        let uv = concatenated([ul,ur],axis:2)
        pairedUp = firstUp.map { concatenated([$0,uv],axis:1) } ?? uv
        firstUp = nil
        return gv
    }
}

// Research-only grouped Qwen3-14B adapter. Compiled into the isolated M4 build.
import Accelerate
import Foundation
import MLX
import MLXNN
import MLXLMCommon

enum DayPlan {
    static let name = ProcessInfo.processInfo.environment["OS_DAY_PLAN"] ?? "control"
    static let limit = Int(ProcessInfo.processInfo.environment["OS_DAY_CACHE"] ?? "0") ?? 0
    // A full-width CPU stripe only needs a GPU buffer for the suffix.
    // In the rectangular case the GPU also projects the upper right panel.
    static let region: (rows:Int,columns:Int)? = {
        switch name {
        case "attnrect": return (4096,2880)
        case "attnrectb": return (4096,2944)
        case "attnrectc","attnmerge","attnstripe","attnready","attnstitch","attnstitchb": return (4608,2560)
        case "attnrectd": return (5120,2304)
        case "attnbar": return (2304,5120)
        case "attnbarb": return (2368,5120)
        case "attnbarc": return (2432,5120)
        case "attnbarlow": return (2240,5120)
        default: return nil
        }
    }()
    static let merged = ["attnmerge","attnwoven"].contains(name)
    static let narrowLayer = ["attnslim","attnslimb"].contains(name)
    static let stitch = ["attnstitch","attnstitchb"].contains(name)
    static let reduceStorage = ["attnclip","attnclipb"].contains(name)
    static let prepareViews = narrowLayer || reduceStorage || ["attnpre","attnprelate","attnwoven","attnfit","attnfitb","attnfitc"].contains(name)
    static let attention: [Int]? = {
        if ["attnstripe","attnfitc","attnready"].contains(name) { return [4,2,1,0,4,8,1,0] }
        if region != nil || prepareViews { return [4,2,1,0] }
        switch name {
        case "attn","attnlean","attncopy","attnshift","attnpack","attnmini","attnjoin",
             "attnlayer","attnlayerlow","attnlayerlate","attnrow","attnrowwide","attnrowgemm",
             "attntrim","attnlow","attnfront","attnbalance","attnfast",
             "attnnear","attnkv","attnwidth","attnhistory": return [4,2,1,0]
        case "attnalt": return [4,2,2,0]
        default: return nil
        }
    }()
    static let tiles = name.hasPrefix("tile") || attention != nil
    static let packedInputs = ["attnpack","attnmini","attnjoin","tilepack","tilemini","tilejoin"].contains(name)
    static let small = ["attnlean","attnmini","tilemini","attnrow","attntrim","attnlow",
                        "attnbalance","attnfast","attnnear","attnwidth","attnhistory"].contains(name)
    static let rowKernel = ["attnrow","attnrowwide","attnrowgemm","attntrim","attnlow"].contains(name)
    static let direct = attention != nil || packedInputs || ["direct","dualout","lean","tuned","synchronized","overlap","tiledual","tiledirect","tilelean","tilerun","tilesync","tileearly"].contains(name)
    static let fused = direct || tiles || ["fuse","fuserows","fusecopy","narrow","tight","splitcopy"].contains(name)
    static let cast = name=="attnstitchb" || ["attnjoin","tilejoin","attncopy","fusecopy","narrow","tight","splitcopy","cast"].contains(name)
    static let pipeline = (fused && !direct && !tiles) || ["attnfront","overlap","tileearly","flow","flowb","flowc","flowd","mono","rows","both","twin","low","high","trace"].contains(name)
    static let dualOutput = direct && !small && !["direct","lean","tiledirect","tilelean"].contains(name)
    static let reuse = name != "control" && name != "cap"
    static let single = ["mono","both","low","high"].contains(name)
    static let joint = fused || single || ["pair","flowb","flowc","twin"].contains(name)
    static let rowDown = ["rows","both","low","high","twin","fuserows","splitcopy"].contains(name)
    static let trace = name == "trace"
    static func gpu(_ x: MLXArray,_ w: MLXArray) -> MLXArray {
        tiles ? Tiles.projection(x,w) : matmul(x,w.T)
    }
    static func attentionCut(_ offset:Int,_ width:Int) -> Int {
        if offset == 0 {
            switch name {
            case "attnfast","attnkv","attnfront","attnready": return 2*width+1088
            case "attnnear","attnwidth": return 2*width+1024
            default: return 2*width+1152
            }
        }
        if name=="attnbalance" || name=="attnfast" {
            return 3*width+[0,0,448,832][min(3,offset/(4*width))]
        }
        return 3*width
    }
    static func leading(_ block: Int) -> (Int,Int)? {
        guard pipeline, (1...3).contains(block) else { return nil }
        if name=="attnfront" {
            let e=[0,1664,2496,3200][block]
            return (e,e+[0,512,576,512][block])
        }
        // The CPU projects completed rows while the GPU processes the longer causal suffix.
        let e = [0, 2048, 2688, 3200][block] + (name == "flowc" || name == "high" ? 256 :
                                               name == "flowd" || name == "low" ? -256 : 0)
        // Do not split attention into tiny calls. An absolute cut at 2048
        // would leave a four-row panel after the 2044-token boundary.
        let first = e == 2048 ? 2044 : e
        return (first, first + [0, 768, 640, 512][block])
    }
    static func schedule(m: Int, n: Int, k: Int, suggested: Int) -> Int {
        guard reuse, m > 4096 else { return suggested }
        if tiles {
            if attention != nil || packedInputs {
                if region != nil { return n==17408 ? 5504 : k==17408 ? 1408 : 2304 }
                if ["attnbalance","attnfast","attnnear","attnkv","attnwidth","attnfront","attnhistory"].contains(name) {
                    if n==17408 { return ["attnnear","attnwidth"].contains(name) ? 5440 : 5504 }
                    if k==17408 { return ["attnnear","attnhistory"].contains(name) ? 1408 : 1472 }
                    return name=="attnwidth" ? 2432 : name=="attnhistory" ? 2304 : 2368
                }
                if n == 17408 { return name == "attnshift" ? 5568 : name == "attnlow" ? 5440 : 5504 }
                if k == 17408 { return small && name != "attntrim" ? 1408 : 1472 }
                return small || name=="attnrowgemm" ? 2304 : 2368
            }
            if n == 17408 { return ["tilelean","tilerun"].contains(name) ? 5504 : 5632 }
            if k == 17408 { return name == "tilelean" ? 1408 : 1472 }
            return name == "tilelean" ? 2304 : 2368
        }
        if direct {
            if n == 17408 { return name == "lean" ? 5504 : name == "tuned" ? 5760 : 5632 }
            if k == 17408 { return name == "tuned" ? 1536 : 1472 }
            return name == "lean" ? 2304 : 2368
        }
        if n == 17408 { return name == "wide" ? 5888 : name == "narrow" ? 5504 : m >= 7500 ? 5632 : 5504 }
        if k == 17408 { return name == "wide" ? 1664 : name == "narrow" || name == "tight" ? 1472 : 1536 }
        if fused { return name == "tight" ? 2368 : 2304 }
        return name == "wide" ? 2432 : 2304
    }
}

// Keep the same BF16 conversion as the ordinary adapter, but write straight
// into the joined matrix. Sizes are multiples of four within every row.
enum Join {
    // Store both GPU results and the narrowed CPU rectangle directly in their
    // final positions. Only the top-left panel starts as Float.
    private static let stitchKernel=MLXFast.metalKernel(
        name:"oscilla_join_region",inputNames:["cpu","right","tail"],outputNames:["joined"],
        source:"""
            const uint row=thread_position_in_grid.y, col=thread_position_in_grid.x*4;
            const uint r=cpu_shape[1], c=cpu_shape[2], n=tail_shape[2];
            const uint dst=row*n+col;
            for(uint j=0;j<4;++j) {
                if(row>=r) joined[dst+j]=tail[(row-r)*n+col+j];
                else if(col<c) joined[dst+j]=bfloat16_t(cpu[row*c+col+j]);
                else joined[dst+j]=right[row*(n-c)+col-c+j];
            }
            """,ensureRowContiguous:true)
    static func stitch(_ cpu:MLXArray,_ edge:MLXArray,_ tail:MLXArray)->MLXArray {
        let r=cpu.dim(1), c=cpu.dim(2), n=tail.dim(2), m=r+tail.dim(1)
        precondition(cpu.dtype == .float32 && edge.dtype == .bfloat16 && tail.dtype == .bfloat16)
        precondition(cpu.shape == [1,r,c] && edge.shape == [1,r,n-c] && tail.shape == [1,m-r,n])
        precondition(n==5120 && c>0 && c<n && c%4==0 && r>0 && r<m && m<=9216)
        return stitchKernel([cpu,edge,tail],grid:(n/4,m,1),threadGroup:(256,1,1),
            outputShapes:[[1,m,n]],outputDTypes:[.bfloat16])[0]
    }
    static let kernel = MLXFast.metalKernel(
        name: "oscilla_prompt_join4",
        inputNames: ["cpu", "gpu", "geometry"], outputNames: ["combined"],
        source: """
            uint i = thread_position_in_grid.x;
            uint w = geometry[0], cut = geometry[1];
            uint row = i / w, col = i - row*w;
            if (col < cut) {
                uint offset = (row*cut+col)*4;
                for (uint j = 0; j < 4; ++j) combined[i*4+j] = bfloat16_t(cpu[offset+j]);
            } else {
                uint offset = (row*(w-cut)+col-cut)*4;
                for (uint j = 0; j < 4; ++j) combined[i*4+j] = gpu[offset+j];
            }
            """, ensureRowContiguous: true)
    static func output(_ a: MLXArray, _ b: MLXArray, byRow: Bool) -> MLXArray {
        guard DayPlan.cast else { return concatenated([a.asType(.bfloat16),b],axis:byRow ? 1 : 2) }
        let m = a.dim(1)+(byRow ? b.dim(1) : 0)
        let n = a.dim(2)+(byRow ? 0 : b.dim(2))
        precondition(a.dtype == .float32 && b.dtype == .bfloat16 && a.dim(0)==1 && b.dim(0)==1)
        precondition(a.dim(2)%4==0 && b.dim(2)%4==0 && (byRow ? a.dim(2)==b.dim(2) : a.dim(1)==b.dim(1)))
        let geom = MLXArray([UInt32((byRow ? m*n : n)/4),UInt32((byRow ? a.size : a.dim(2))/4)])
        return kernel([a,b,geom],grid:(m*n/4,1,1),threadGroup:(256,1,1),
                      outputShapes:[[1,m,n]],outputDTypes:[.bfloat16])[0]
    }
}

// Keep timing diagnostics in their own process. A final synchronization
// measures the exposed GPU tail and is never enabled in a benchmark build.
enum DayTrace {
    static func now() -> UInt64 { traceClock() }
    private static func traceClock() -> UInt64 {
        DayPlan.trace ? DispatchTime.now().uptimeNanoseconds : 0
    }
    static func note(_ role: String, _ m: Int, _ t0: UInt64, _ t1: UInt64, _ t2: UInt64, _ gpu: MLXArray) {
        guard DayPlan.trace else { return }
        eval(gpu)
        let t3 = now()
        let line = "\(role) \(m) \(t1-t0) \(t2-t1) \(t3-t2) \(Memory.activeMemory) \(Memory.cacheMemory)\n"
        FileHandle.standardError.write(Data(line.utf8))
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
        let cap = DayPlan.reduceStorage ? 112 : 400
        guard DayPlan.reuse && slots[bytes] == nil && held + bytes <= cap * 1024 * 1024 else {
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
        let maxRows=(DayPlan.narrowLayer && n==5120 && k==5120) ? 10240 : 9216
        precondition(m > 0 && m <= maxRows && n > 0 && n <= 17408 && (k == 5120 || k == 17408))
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
    func downRegion(_ gpuInput:MLXArray,_ w:MLXArray,_ m:Int,pool:DayScratch) -> MLXArray {
        let region=DayPlan.region!
        let a=wideHidden!
        wideHidden=nil
        let r=region.rows, c=region.columns
        let full=c==5120
        precondition(a.shape==[1,r,17408] && w.shape==[5120,17408])
        precondition(gpuInput.shape==[1,full ? m-r : m,17408] && r<m)
        let b=w[..<c].asType(.float32)
        let suffix=DayPlan.gpu(full ? gpuInput : gpuInput[0...,r...,0...],w)
        let edge=full ? nil : DayPlan.gpu(gpuInput[0...,..<r,0...],w[c...])
        eval(a,b)
        if let edge { asyncEval([suffix,edge]) } else { asyncEval(suffix) }
        let product=pool.product(a,b)
        if DayPlan.stitch, let edge { return Join.stitch(product,edge,suffix) }
        let top=product.asType(.bfloat16)
        let head=edge.map { concatenated([top,$0],axis:2) } ?? top
        return concatenated([head,suffix],axis:1)
    }
    func downRows(_ x: MLXArray, _ w: MLXArray, pool: DayScratch) -> MLXArray {
        let cut = DayPlan.name == "high" ? 2688 : (DayPlan.name == "low" ? 2432 : 2560)
        let a = x[0..., ..<cut, 0...].asType(.float32)
        let b = w.asType(.float32)
        let tail = matmul(x[0..., cut..., 0...],w.T)
        eval(a,b)
        asyncEval(tail)
        return Join.output(pool.product(a,b),tail,byRow:true)
    }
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
        let rest = DayPlan.gpu(concatenated([p.middle,p.last],axis:1),dense)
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
        if DayPlan.single {
            // Give one contiguous range of the gate projection to Accelerate.
            // The GPU evaluates the rest of gate and all of up in parallel.
            let cut = 2 * columns + (DayPlan.name == "high" ? 256 : DayPlan.name == "low" ? -256 : 0)
            let b = g[..<cut].asType(.float32)
            let gr = matmul(x,g[cut...].T)
            let ur = matmul(x,u.T)
            eval(a,b)
            asyncEval([gr,ur])
            let gl = pool.product(a,b).asType(.bfloat16)
            pairedUp = firstUp.map { concatenated([$0,ur],axis:1) } ?? ur
            firstUp = nil
            return concatenated([gl,gr],axis:2)
        }
        let (b,gw) = DayPlan.packedInputs ? SplitWeights.weights(gate!,columns)
            : (g[..<columns].asType(.float32),g[columns...])
        let (c,uw) = DayPlan.packedInputs ? SplitWeights.weights(up,columns)
            : (u[..<columns].asType(.float32),u[columns...])
        let gr = DayPlan.gpu(x,gw)
        let ur = DayPlan.gpu(x,uw)
        eval([a,b,c])
        asyncEval([gr,ur])
        let gl32 = pool.product(a,b)
        let ul32 = pool.product(a,c)
        let gl = gl32.asType(.bfloat16)
        let ul = ul32.asType(.bfloat16)
        if DayPlan.fused {
            // SwiGLU is independent per element. Apply the pinned implementation
            // on each side before concatenation. The model's original lazy graph
            // is still constructed but never evaluated for these calls.
            let hidden: MLXArray
            if DayPlan.direct && ((firstGate == nil && firstUp == nil) || DayPlan.name=="attnfront") {
                let wide = DayPlan.dualOutput && firstGate==nil
                let top=DayPlan.region?.rows ?? 0
                let skip=DayPlan.region?.columns==5120 ? top : 0
                let buffers = HiddenPack.call(gl32,ul32,gr,ur,wide:wide,rows:DayPlan.rowKernel,top:top,skip:skip)
                hidden = buffers[0]
                if wide { wideHidden = buffers[1] }
            } else {
                hidden = concatenated([compiledSiluProduct(gl,ul),compiledSiluProduct(gr,ur)],axis:2)
            }
            if let firstGate, let firstUp {
                combinedHidden = concatenated([compiledSiluProduct(firstGate,firstUp),hidden],axis:1)
            } else {
                precondition(firstGate == nil && firstUp == nil)
                combinedHidden = hidden
            }
        }
        let gv = concatenated([gl,gr],axis:2)
        let uv = concatenated([ul,ur],axis:2)
        pairedUp = firstUp.map { concatenated([$0,uv],axis:1) } ?? uv
        firstUp = nil
        return gv
    }
}

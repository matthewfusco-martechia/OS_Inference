// EXP-0031 S3: static decode plan. Built once per (model, attention variant, max context, ring size); encoding a
// step replays a flat array of dispatch records (pipeline, bindings with precomputed offsets, grid) and only adds a
// ring-slot offset to the few step-dependent bindings. No dictionary lookups, no setBytes, no Swift allocation in the
// encode loop. Step-dependent values live in GPU buffers:
//   params ring  [R] x 256 B: {pos, n = pos + 1, forced_next, next_slot} written by the host before encoding step i
//                (the host knows positions in advance; it never needs a GPU result to encode the next step);
//   token ring   [R] u32: step i's embedding reads slot i % R; step i's argmax writes slot (i + 1) % R (the forced
//                token for prompt / teacher-forced steps, else the argmax) -> GPU feed-back, no host round trip;
//   argmax ring  [R] u32 and logits ring [R] x vocab bf16: step i's results, read by the host after step i completes.
// With K steps in flight and R = K + 1 no slot is reused before the host has read it.
//
// Dispatch fusion WITHOUT arithmetic change (every fused kernel repeats the separate kernels' operation order and
// rounding points; bit-identity against the round-1 step is a test): q/k/v -> one multi-matrix qmv (v written into its
// cache slot); q_norm + k_norm -> one; RoPE q + k -> one (k into its cache slot); residual add + next RMSNorm -> one
// (twice per layer; the last one is the final norm); embedding + layer-0 input norm -> one; gate + up -> one.
// Per step: 1 + 28 x 10 + 2 = 283 dispatches (311 when MLX's routing selects two-pass attention).
import Foundation
import Metal
#if !OSCILLA_APP_SINGLE_MODULE  // the iOS bench app compiles these sources into one module
import OscillaKernels
#endif

public final class DecodePlan: @unchecked Sendable {
    public enum Slot: Int, Sendable { case none, params, paramsN, token, tokenRing, argmax, logits }

    public struct Bind: @unchecked Sendable {
        init(index: Int, buffer: MTLBuffer, offset: Int, slot: Slot, kvLayer: Int = -1, kvIsV: Bool = false) {
            self.index = index; self.buffer = buffer; self.offset = offset; self.slot = slot
            self.kvLayer = Int32(kvLayer); self.kvIsV = kvIsV
        }
        let index: Int
        let buffer: MTLBuffer
        let offset: Int
        let slot: Slot
        /// EXP-0033 part 4: >= 0 marks a K (or V, kvIsV) cache binding of that layer, re-bound by bindKV.
        let kvLayer: Int32
        let kvIsV: Bool
    }

    public struct Dispatch: @unchecked Sendable {
        let pipeline: MTLComputePipelineState
        var binds: ContiguousArray<Bind>
        let size: MTLSize
        let threadgroup: MTLSize
        let threadgroups: Bool  // dispatchThreadgroups vs dispatchThreads
    }

    public let model: NativeQwen3
    public let ringSize: Int
    public let params, tokenRing, argmaxRing, logitsRing: MTLBuffer
    let constants: MTLBuffer
    let paramsStride = 256
    /// The two step encodings; the host picks per step with AttentionPolicy (positions are known in advance).
    public private(set) var onePass = ContiguousArray<Dispatch>()
    public private(set) var twoPass = ContiguousArray<Dispatch>()
    let twoPassBlocks: Int?
    let vocab: Int
    /// EXP-0033 part 4: constant offsets (layout constants are rewritten by bindKV) and the engine's kvGeneration the
    /// current bindings belong to.
    let coff: [String: Int]
    public private(set) var boundKVGeneration: Int
    public private(set) var boundKVLabel: String

    public init(model m: NativeQwen3, ringSize: Int) throws {
        self.model = m
        self.ringSize = ringSize
        let dev = m.ctx.device
        let c = m.config
        vocab = c.vocab_size
        params = dev.makeBuffer(length: ringSize * paramsStride, options: .storageModeShared)!
        tokenRing = dev.makeBuffer(length: ringSize * 4, options: .storageModeShared)!
        argmaxRing = dev.makeBuffer(length: ringSize * 4, options: .storageModeShared)!
        logitsRing = dev.makeBuffer(length: ringSize * c.vocab_size * 2, options: .storageModeShared)!

        // Constants, each at its own 16-byte-aligned offset in one buffer.
        var cbytes = [UInt8]()
        var coff: [String: Int] = [:]
        func put<V>(_ name: String, _ v: V) {
            while cbytes.count % 16 != 0 { cbytes.append(0) }
            coff[name] = cbytes.count
            withUnsafeBytes(of: v) { cbytes.append(contentsOf: $0) }
        }
        let D = c.hidden_size, I = c.intermediate_size, hd = c.head_dim
        let nq = c.num_attention_heads, nkv = c.num_key_value_heads
        put("K_D", Int32(D))
        put("K_I", Int32(I))
        put("K_QD", Int32(nq * hd))
        put("eps", c.rms_norm_eps)
        put("axisD", UInt32(D))
        put("axisHD", UInt32(hd))
        put("nq", UInt32(nq))
        put("boundsQKV", SIMD2<Int32>(Int32(nq * hd), Int32(nq * hd + nkv * hd)))
        put("boundsGU", SIMD2<Int32>(Int32(I), Int32(2 * I)))
        put("vSlot", Int32(m.kvStride))
        put("zero", Int32(0))
        put("base", m.baseLog2)
        put("kvStride", UInt32(m.kvStride))
        put("gqa", Int32(nq / nkv))
        put("kvHeadStride", UInt32(hd))
        put("seqStride", UInt32(m.kvStride))
        // EXP-0033 part 4 kernel parameters: K-cache head stride (rope_qk) and V (head size, head stride)
        // (qmv_q4_multi matrix 2); position-major values give the same addresses as before.
        precondition(hd % 8 == 0, "qmv_q4_multi head-mapped V store needs headDim % (SG * ROWS) == 0")
        put("kHeadStride", UInt32(hd))
        put("vHead", SIMD2<Int32>(Int32(hd), Int32(hd)))
        put("scale", m.scale)
        put("vocab", UInt32(c.vocab_size))
        let blocks: Int? = {
            // The 2-pass block count does not depend on the key count for GQA 2 on any class in MLX's rule except
            // 'd' past 8192 keys; recorded per plan and checked per step.
            if case .twoPass(let b) = AttentionPolicy.choose(gpuClass: m.gpuClass, keys: 4096, qHeads: nq, kvHeads: nkv)
            { return b }
            return nil
        }()
        twoPassBlocks = blocks
        put("blocks", Int32(blocks ?? 32))
        put("rowBase0", Int32(0))
        constants = cbytes.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 16), options: .storageModeShared)! }
        self.coff = coff
        boundKVGeneration = -1
        boundKVLabel = ""
        let C = constants
        func k(_ name: String, _ index: Int) -> Bind { Bind(index: index, buffer: C, offset: coff[name]!, slot: .none) }
        func b(_ ref: BufferRef, _ index: Int, _ slot: Slot = .none) -> Bind {
            Bind(index: index, buffer: ref.buffer, offset: ref.offset, slot: slot)
        }
        func b(_ buf: MTLBuffer, _ index: Int, _ slot: Slot = .none, offset: Int = 0) -> Bind {
            Bind(index: index, buffer: buf, offset: offset, slot: slot)
        }
        // K / V cache bindings start on placeholders; bindKV (below) points them at the engine's current storage.
        func kvb(_ l: Int, v: Bool, _ index: Int) -> Bind {
            Bind(index: index, buffer: C, offset: 0, slot: .none, kvLayer: l, kvIsV: v)
        }
        func p(_ name: String) -> MTLComputePipelineState { m.ctx.pipeline(name) }
        func tgs(_ w: Int, _ h: Int = 1, _ d: Int = 1) -> MTLSize { MTLSize(width: w, height: h, depth: d) }
        let a = m.arena
        let normTG = ((D / 4 + 31) / 32) * 32

        for variant in 0 ..< 2 {
            var list = ContiguousArray<Dispatch>()
            func add(_ pl: MTLComputePipelineState, _ binds: [Bind], _ size: MTLSize, _ tg: MTLSize, groups: Bool = true) {
                list.append(Dispatch(pipeline: pl, binds: ContiguousArray(binds), size: size, threadgroup: tg, threadgroups: groups))
            }
            add(p("embed_rms_norm_g64_n4_bf16"), [
                b(m.embed.weight, 0), b(m.embed.scales, 1), b(m.embed.biases, 2), b(tokenRing, 3, .token),
                b(m.layers[0].inputNorm, 4), b(a.x, 5), b(a.xn, 6), k("K_D", 7), k("eps", 8),
            ], tgs(1), tgs(normTG))
            for l in 0 ..< c.num_hidden_layers {
                let L = m.layers[l]
                add(p("qmv_q4_multi_g64_sg2_r4_bf16"), [
                    b(L.q.weight, 0), b(L.q.scales, 1), b(L.q.biases, 2), b(a.q, 3),
                    b(L.k.weight, 4), b(L.k.scales, 5), b(L.k.biases, 6), b(a.k, 7),
                    b(L.v.weight, 8), b(L.v.scales, 9), b(L.v.biases, 10), kvb(l, v: true, 11),
                    b(a.xn, 12), k("K_D", 13), k("boundsQKV", 14), k("vSlot", 15), b(params, 16, .params),
                    k("vHead", 17),
                ], tgs(1, (L.q.n + L.k.n + L.v.n) / 8), tgs(64))
                add(p("rms_norm_qk_n4_bf16"), [
                    b(a.q, 0), b(a.k, 1), b(L.qNorm, 2), b(L.kNorm, 3), b(a.qn, 4), b(a.kn, 5), k("eps", 6),
                    k("axisHD", 7), k("nq", 8),
                ], tgs(nq + nkv), tgs(32))
                add(p("rope_qk_bf16"), [
                    b(a.qn, 0), b(a.kn, 1), b(a.qr, 2), kvb(l, v: false, 3), b(params, 4, .params), k("base", 5), k("nq", 6),
                    k("kvStride", 7), k("kHeadStride", 8),
                ], tgs(hd / 2, nq + nkv), tgs(hd / 2), groups: false)
                if variant == 0 {
                    add(p("sdpa_one_query_d128_bn32_bf16"), [
                        b(a.qr, 0), kvb(l, v: false, 1), kvb(l, v: true, 2), b(a.ao, 3), k("gqa", 4), b(params, 5, .paramsN),
                        k("kvHeadStride", 6), k("seqStride", 7), k("scale", 8),
                        k("rowBase0", 9),
                    ], tgs(nq), tgs(1024))
                } else {
                    let bl = blocks ?? 32
                    add(p("sdpa_two_pass_1_d128_bf16"), [
                        b(a.qr, 0), kvb(l, v: false, 1), kvb(l, v: true, 2), b(a.partials, 3), b(a.sums, 4), b(a.maxs, 5),
                        b(params, 6, .paramsN), k("kvHeadStride", 7), k("seqStride", 8), k("scale", 9),
                        k("rowBase0", 10),
                    ], tgs(nkv, 1, bl), tgs(32, nq / nkv))
                    add(p("sdpa_two_pass_2_d128_bf16"), [
                        b(a.partials, 0), b(a.sums, 1), b(a.maxs, 2), b(a.ao, 3), k("blocks", 4),
                        k("rowBase0", 5),
                    ], tgs(nq), tgs(1024))
                }
                add(p("qmv_q4_g64_sg2_r4_bf16"), [
                    b(L.o.weight, 0), b(L.o.scales, 1), b(L.o.biases, 2), b(a.ao, 3), b(a.r1, 4), k("K_QD", 5),
                ], tgs(1, L.o.n / 8), tgs(64))
                add(p("add_rms_norm_n4_bf16"), [
                    b(a.x, 0), b(a.r1, 1), b(L.postNorm, 2), b(a.h, 3), b(a.hn, 4), k("eps", 5), k("axisD", 6),
                ], tgs(1), tgs(normTG))
                add(p("qmv_q4_multi_g64_sg2_r4_bf16"), [
                    b(L.gate.weight, 0), b(L.gate.scales, 1), b(L.gate.biases, 2), b(a.g, 3),
                    b(L.up.weight, 4), b(L.up.scales, 5), b(L.up.biases, 6), b(a.u, 7),
                    b(L.up.weight, 8), b(L.up.scales, 9), b(L.up.biases, 10), b(a.u, 11),
                    b(a.hn, 12), k("K_D", 13), k("boundsGU", 14), k("zero", 15), b(params, 16, .params),
                    k("vHead", 17),
                ], tgs(1, (L.gate.n + L.up.n) / 8), tgs(64))
                add(p("swiglu_bf16"), [b(a.g, 0), b(a.u, 1), b(a.a, 2)], tgs(I), tgs(256), groups: false)
                add(p("qmv_q4_g64_sg2_r4_bf16"), [
                    b(L.down.weight, 0), b(L.down.scales, 1), b(L.down.biases, 2), b(a.a, 3), b(a.r2, 4), k("K_I", 5),
                ], tgs(1, L.down.n / 8), tgs(64))
                let last = l == c.num_hidden_layers - 1
                add(p("add_rms_norm_n4_bf16"), [
                    b(a.h, 0), b(a.r2, 1), last ? b(m.finalNorm, 2) : b(m.layers[l + 1].inputNorm, 2), b(a.x, 3),
                    b(last ? a.xf : a.xn, 4), k("eps", 5), k("axisD", 6),
                ], tgs(1), tgs(normTG))
            }
            add(p("qmv_q4_g64_sg2_r4_bf16"), [
                b(m.embed.weight, 0), b(m.embed.scales, 1), b(m.embed.biases, 2), b(a.xf, 3), b(logitsRing, 4, .logits),
                k("K_D", 5),
            ], tgs(1, m.embed.n / 8), tgs(64))
            add(p("argmax_step_tg1024_bf16"), [
                b(logitsRing, 0, .logits), b(argmaxRing, 1, .argmax), k("vocab", 2), b(tokenRing, 3, .tokenRing),
                b(params, 4, .params),
            ], tgs(1), tgs(1024))
            if variant == 0 { onePass = list } else { twoPass = list }
        }
        bindKV(generation: m.kvGeneration, m.kv)
        m.addKVListener { [weak self] in
            guard let self else { return }
            self.bindKV(generation: self.model.kvGeneration, self.model.kv)
        }
    }

    /// EXP-0033 part 4: points every K / V cache binding at `s` and rewrites the layout constants (position stride:
    /// vSlot, kvStride, seqStride; head stride: kvHeadStride, kHeadStride, vHead). Called by the engine's storage-change
    /// listener (never with a step of this plan in flight; PlanRunner.run is synchronous) and checked again at the start
    /// of PlanRunner.run. With no storage (an in-place engine before its first request) bindings use a placeholder.
    /// The encode loop is unchanged.
    func bindKV(generation: Int, _ s: NativeQwen3.KVStorage) {
        let hd = model.config.head_dim
        func put<V>(_ name: String, _ v: V) {
            withUnsafeBytes(of: v) { (constants.contents() + coff[name]!).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        put("vSlot", Int32(s.posStride))
        put("kvStride", UInt32(s.posStride))
        put("seqStride", UInt32(s.posStride))
        put("kvHeadStride", UInt32(s.headStride))
        put("kHeadStride", UInt32(s.headStride))
        put("vHead", SIMD2<Int32>(Int32(hd), Int32(s.headStride)))
        func patch(_ list: inout ContiguousArray<Dispatch>) {
            for d in list.indices {
                for i in list[d].binds.indices {
                    let bd = list[d].binds[i]
                    guard bd.kvLayer >= 0 else { continue }
                    let l = Int(bd.kvLayer)
                    let ref = l < s.keys.count ? (bd.kvIsV ? s.values[l] : s.keys[l]) : BufferRef(constants)
                    list[d].binds[i] = Bind(
                        index: bd.index, buffer: ref.buffer, offset: ref.offset, slot: .none, kvLayer: l, kvIsV: bd.kvIsV)
                }
            }
        }
        patch(&onePass)
        patch(&twoPass)
        boundKVGeneration = generation
        boundKVLabel = s.label
    }

    public var dispatchesOnePass: Int { onePass.count }
    public var dispatchesTwoPass: Int { twoPass.count }

    /// Host-side parameters of step `i` (slot i % R).
    func writeParams(slot: Int, pos: Int, forcedNext: Int32, nextSlot: Int) {
        let p = (params.contents() + slot * paramsStride).bindMemory(to: Int32.self, capacity: 4)
        p[0] = Int32(pos)
        p[1] = Int32(pos + 1)
        p[2] = forcedNext
        p[3] = Int32(nextSlot)
    }

    /// Encodes one step into `enc` from the prebuilt list. No allocation, no lookup.
    func encode(_ enc: MTLComputeCommandEncoder, slot: Int, twoPassAttention: Bool) {
        let list = twoPassAttention ? twoPass : onePass
        let po = slot * paramsStride
        let lo = slot * vocab * 2
        var last: MTLComputePipelineState? = nil
        for d in list {
            if last !== d.pipeline {
                enc.setComputePipelineState(d.pipeline)
                last = d.pipeline
            }
            for bd in d.binds {
                let off: Int
                switch bd.slot {
                case .none: off = bd.offset
                case .params: off = po
                case .paramsN: off = po + 4
                case .token, .argmax: off = slot * 4
                case .tokenRing: off = 0
                case .logits: off = lo
                }
                enc.setBuffer(bd.buffer, offset: off, index: bd.index)
            }
            if d.threadgroups {
                enc.dispatchThreadgroups(d.size, threadsPerThreadgroup: d.threadgroup)
            } else {
                enc.dispatchThreads(d.size, threadsPerThreadgroup: d.threadgroup)
            }
        }
    }
}

/// Runs the plan with up to K steps in flight (one command buffer per step, unretained references, serial encoder).
public final class PlanRunner: @unchecked Sendable {
    public let plan: DecodePlan
    public let inflight: Int
    public var model: NativeQwen3 { plan.model }
    /// Host encode time and wall time of the last run (impression only; never written down as a result).
    public private(set) var encodeSeconds = 0.0
    public private(set) var wallSeconds = 0.0
    public private(set) var commandBuffers = 0
    /// EXP-0035: summed command-buffer GPU time (gpuEndTime - gpuStartTime) of the last run (diagnostics).
    public private(set) var gpuSeconds = 0.0

    public init(model: NativeQwen3, inflight: Int) throws {
        precondition(inflight >= 1)
        self.inflight = inflight
        plan = try model.ctx.stages.measure("plan_build") { try DecodePlan(model: model, ringSize: inflight + 1) }
        // EXP-0033: make the plan's own buffers resident off the caller's path (NativeQwen3.warmResidencyAsync).
        model.warmResidencyAsync(
            [plan.params, plan.tokenRing, plan.argmaxRing, plan.logitsRing, plan.constants], stage: "residency_warm_plan")
    }

    /// Runs `steps` steps starting at the model's current position with input token `first`. `forced(i)` gives the
    /// input of step i + 1 when it is fixed (prompt or teacher forcing), or nil to feed back step i's argmax on the
    /// GPU. `onResult(i, argmax, logitsSlotPointer)` is called in step order after step i completes; return false to
    /// stop (stop condition): steps already in flight complete but are not reported. Advances model.position by the
    /// number of steps run. Returns the number of steps reported.
    /// EXP-0035: reportAfterStop = true also reports the steps that were already in flight when onResult returned
    /// false (their return value is ignored): every step that ran is reported, so the caller can continue from the
    /// last reported token at model.position (speculation: plain stretches stop when a draft becomes available).
    @discardableResult
    public func run(
        first: UInt32, steps: Int, forced: (Int) -> Int?, reportAfterStop: Bool = false,
        onResult: (Int, UInt32, UnsafePointer<UInt16>) -> Bool
    ) throws -> Int {
        let m = model, R = plan.ringSize, start = m.position
        // EXP-0033 part 4: follow the engine's KV storage (MLX's cache in place, or the engine-owned arena).
        if plan.boundKVGeneration != m.kvGeneration { plan.bindKV(generation: m.kvGeneration, m.kv) }
        guard start + steps <= m.kvCapacity else { throw NativeError.contextFull(m.kvCapacity) }
        plan.tokenRing.contents().storeBytes(of: first, toByteOffset: 0, as: UInt32.self)
        var queue = ContiguousArray<MTLCommandBuffer>()
        queue.reserveCapacity(inflight)
        var reported = 0, stopped = false
        var enc0 = 0.0
        var gpu = 0.0
        let t0 = DispatchTime.now().uptimeNanoseconds
        func complete(_ i: Int) throws {
            let cb = queue.removeFirst()
            cb.waitUntilCompleted()
            if let e = cb.error { throw e }
            if cb.gpuEndTime > cb.gpuStartTime { gpu += cb.gpuEndTime - cb.gpuStartTime }
            if stopped && !reportAfterStop { return }
            let s = i % R
            let tok = plan.argmaxRing.contents().load(fromByteOffset: s * 4, as: UInt32.self)
            let lp = (plan.logitsRing.contents() + s * plan.vocab * 2).bindMemory(to: UInt16.self, capacity: plan.vocab)
            reported += 1
            if !onResult(i, tok, lp) || stopped { stopped = true }
        }
        var done = 0
        for i in 0 ..< steps {
            if stopped { break }
            if queue.count == inflight {
                try complete(done)
                done += 1
                if stopped { break }
            }
            let e0 = DispatchTime.now().uptimeNanoseconds
            let pos = start + i
            let slot = i % R
            let f = forced(i).map { Int32($0) } ?? -1
            plan.writeParams(slot: slot, pos: pos, forcedNext: f, nextSlot: (i + 1) % R)
            let two: Bool
            switch AttentionPolicy.choose(gpuClass: m.gpuClass, keys: pos + 1, qHeads: m.config.num_attention_heads,
                kvHeads: m.config.num_key_value_heads)
            {
            case .onePass: two = false
            case .twoPass(let b):
                precondition(b == plan.twoPassBlocks, "two-pass block count changed with key count; rebuild the plan")
                two = true
            }
            // Metal returns autoreleased command-buffer / encoder objects: drain them every step so nothing
            // accumulates across tokens.
            autoreleasepool {
                let cb = m.ctx.queue.makeCommandBufferWithUnretainedReferences()!
                let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
                plan.encode(enc, slot: slot, twoPassAttention: two)
                enc.endEncoding()
                cb.commit()
                queue.append(cb)
            }
            commandBuffers += 1
            enc0 += Double(DispatchTime.now().uptimeNanoseconds - e0) / 1e9
        }
        while !queue.isEmpty {
            try complete(done)
            done += 1
        }
        encodeSeconds = enc0
        gpuSeconds = gpu
        wallSeconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        m.setPosition(start + done)
        return reported
    }
}

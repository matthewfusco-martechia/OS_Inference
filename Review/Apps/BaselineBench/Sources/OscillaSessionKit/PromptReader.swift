import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import OscillaEngine
import OscillaKernels

struct EngineError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String = String(cString: osc_error())) { self.description = description }
}

/// Keeps both the C++ session and its mappings alive for the MLX views.
final class NativeHandle {
    let value: OpaquePointer
    let config: OscConfig

    init(_ directory: URL) throws {
        guard let pointer = osc_open(directory.path, KernelSource.all) else { throw EngineError() }
        value = pointer
        config = osc_config(pointer)
    }
    deinit { osc_close(value) }

    func promptModel(_ directory: URL, densePrefill: Bool, split: SplitCount?) async throws -> any LanguageModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let model = try await LLMModelFactory.shared.typeRegistry.createModel(
            configuration: data, modelType: base.modelType)
        if config.yarn_factor > 1 {
            // Use the same frequency generation as Qwen3 prefill down to Float rounding.
            let rope = YarnRoPE(dimensions: 128, maxPositionEmbeddings: Int(config.context),
                                base: config.theta, scalingFactor: config.yarn_factor,
                                originalMaxPositionEmbeddings: 32768)
            guard let table = rope.innerState().first(where: { $0.size == 64 && $0.dtype == .float32 }),
                  table.asArray(Float.self).withUnsafeBufferPointer({
                      osc_set_yarn(value, $0.baseAddress, $0.count)
                  }) else { throw EngineError("Invalid Qwen3 YaRN frequencies") }
        }
        let files = (0 ..< osc_shard_count(value)).map { index in
            let s = osc_shard(value, index)
            return MLXArray(rawPointer: s.data!, [s.bytes / 4], dtype: .uint32) { [self] in
                withExtendedLifetime(self) {}
            }
        }
        var views: [String: MLXArray] = [:]
        for i in 0 ..< osc_tensor_count(value) {
            let t = osc_tensor(value, i)
            let shape = t.columns == 0 ? [Int(t.rows)] : [Int(t.rows), Int(t.columns)]
            let start = t.byte_offset / 4, count = shape.reduce(1, *) / (t.packed ? 1 : 2)
            let raw = files[t.shard][start ..< start + count]
            let array = t.packed ? raw : raw.view(dtype: .bfloat16)
            views[String(cString: t.name)] = array.reshaped(shape)
        }
        let checkpoint = try model.prepareCheckpoint(
            ModelCheckpoint(weights: views, perLayerQuantization: base.perLayerQuantization))
        let weights = checkpoint.weights
        if let settings = checkpoint.perLayerQuantization {
            quantize(model: model) { path, _ in
                guard weights["\(path).scales"] != nil else { return nil }
                return settings.quantization(layer: path)?.asTuple
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        if densePrefill || split != nil {
            guard config.layers == 40, config.hidden == 5120, config.intermediate == 17408 else {
                throw EngineError("Experimental prompt projections require Qwen3-14B")
            }
            if split != nil && (config.yarn_factor != 4 || osc_projection_columns(2048, 5120, 5120) == 0) {
                throw EngineError("Split prefill requires Apple Silicon and 4× YaRN")
            }
            try PromptProjection.install(in: model, split: split)
        }
        try model.prepare()
        eval(model)
        MLX.Stream.gpu.synchronize()
        Memory.clearCache()
        return model
    }
}

/// Per serial session. Count successful dispatches, including across chunk boundaries.
final class SplitCount {
    var value = 0
    var overlaps = 0
    let layers: [AttentionWork]
    init(grouped: Bool) {
        layers = grouped ? (0..<39).map { _ in AttentionWork() } : []
    }
}

/// One per layer in the serial Qwen3 adapter. K and V can run on the same GPU
/// submission as Q, and early attention rows can be projected while later rows run.
/// The original linear modules have no reference back to this schedule.
final class AttentionWork {
    var key: QuantizedLinear?
    var value: QuantizedLinear?
    var pending: (input: MLXArray, key: MLXArray, value: MLXArray)?
    var rows: (early: MLXArray, late: MLXArray)?
    func clear() { pending = nil; rows = nil }
}

/// Materialize just the projection in use, retaining the original affine4 weights
/// for small forwards. Never materialize the vocabulary matrix or persist a copy.
private final class PromptProjection: QuantizedLinear {
    private var split: SplitCount?
    private var work: AttentionWork?
    private var role = ""

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.ndim >= 2, x.dim(-2) >= 1024, x.dtype == .bfloat16 else {
            return super.callAsFunction(x)
        }
        if let work, let pending = work.pending, pending.input === x {
            if role == "k_proj" { return pending.key }
            if role == "v_proj" { work.pending = nil; return pending.value }
        }
        let dense = dequantized(weight, scales: scales, biases: biases,
                                groupSize: groupSize, bits: bits, dtype: x.dtype)
        if role == "o_proj", let split, let work, let pair = work.rows {
            work.rows = nil
            if pair.early.dim(1) + pair.late.dim(1) == x.dim(1),
               let projected = project(pair.early, dense, cpu: 5120, later: pair.late) {
                split.value += 1
                split.overlaps += 1
                return projected
            }
        }
        if let split, let routed = projectColumns(x, dense) {
            split.value += 1
            return routed
        }
        return matmul(x, dense.T)
    }

    private func projectColumns(_ x: MLXArray, _ dense: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, dense.ndim == 2, x.dim(2) == dense.dim(1) else { return nil }
        let m = x.dim(1), n = dense.dim(0), k = dense.dim(1)
        let cpu = osc_projection_columns(m, n, k)
        guard cpu > 0, cpu < n else { return nil }
        if m >= 6144, role == "q_proj", let work, let key = work.key, let value = work.value {
            work.pending = (x, key(x), value(x))
        }
        return project(x, dense, cpu: cpu, later: nil)
    }

    private func project(_ x: MLXArray, _ dense: MLXArray, cpu: Int, later: MLXArray?) -> MLXArray? {
        let m = x.dim(1), n = dense.dim(0), k = dense.dim(1)

        // Convert *after* affine4 unpacking so both sides start with identical
        // BF16 values. The CPU accumulates in Float and MLX rounds the result.
        let a = x.asType(.float32)
        let b = dense[..<cpu].asType(.float32)
        let gpu = later.map { matmul($0, dense.T) } ?? matmul(x, dense[cpu...].T)
        eval(a, b)
        if role == "q_proj", let pending = work?.pending {
            asyncEval([gpu, pending.key, pending.value])
        } else {
            asyncEval(gpu)
        }
        let bytes = m * cpu * MemoryLayout<Float>.stride
        var base: UnsafeMutableRawPointer?
        guard posix_memalign(&base, Int(getpagesize()), bytes) == 0, let base else { return nil }
        let ok = withExtendedLifetime((a, b)) {
            a.asData(access: .noCopyIfContiguous).data.withUnsafeBytes { lhs in
                b.asData(access: .noCopyIfContiguous).data.withUnsafeBytes { rhs in
                    let l = OscBuffer(data: UnsafeMutableRawPointer(mutating: lhs.baseAddress), bytes: lhs.count)
                    let r = OscBuffer(data: UnsafeMutableRawPointer(mutating: rhs.baseAddress), bytes: rhs.count)
                    let out = OscBuffer(data: base, bytes: bytes)
                    return later == nil ? osc_project_columns(m, n, k, l, r, out)
                        : osc_project_attention_rows(m, l, r, out)
                }
            }
        }
        guard ok else { free(base); return nil }
        let left = MLXArray(rawPointer: base, [1, m, cpu], dtype: .float32) { free(base) }
        return concatenated([left.asType(.bfloat16), gpu], axis: later == nil ? 2 : 1)
    }

    static func install(in model: any LanguageModel, split: SplitCount?) throws {
        let changes = model.leafModules().flattened().compactMap { (name, module) -> (String, Module)? in
            guard name.hasPrefix("model.layers."), let linear = module as? QuantizedLinear,
                  linear.bits == 4, linear.groupSize == 64, linear.mode == .affine,
                  linear.scales.dtype == .bfloat16, linear.biases?.dtype == .bfloat16,
                  linear.globalScale == nil, linear.bias == nil else { return nil }
            let projection = PromptProjection(weight: linear.weight, scales: linear.scales, biases: linear.biases,
                                              groupSize: linear.groupSize, bits: linear.bits)
            // Only K/V from the final layer are needed for non-final chunks.
            // Keep that layer lazy so MLX can omit all discarded operations.
            if !name.hasPrefix("model.layers.39.") { projection.split = split }
            let parts = name.split(separator: ".")
            if let split, parts.count == 5, parts[3] == "self_attn", let index = Int(parts[2]),
               split.layers.indices.contains(index) {
                let work = split.layers[index]
                projection.work = work
                projection.role = String(parts[4])
                if parts[4] == "k_proj" { work.key = linear }
                if parts[4] == "v_proj" { work.value = linear }
            }
            return (name, projection)
        }
        guard changes.count == 40 * 7 else { throw EngineError("Expected seven projections per Qwen3-14B layer") }
        try model.update(modules: ModuleChildren.unflattened(changes), verify: [.noUnusedKeys])
    }
}

/// Keep the current prefill chunk at its input precision for its own attention.
/// MLX stores all rows in affine4 immediately. Only the temporary attention input
/// sees the original rows. The cache passed to Metal never contains a BF16 copy.
private final class ChunkKVCache: BaseKVCache, KVCacheAttentionProtocol {
    private let packed: QuantizedKVCache
    var chunkWidth: Int?
    var work: AttentionWork?

    init(_ packed: QuantizedKVCache) {
        self.packed = packed
        super.init()
        offset = packed.offset
    }

    override func innerState() -> [MLXArray] { packed.innerState() }

    func updateAndAttend(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                         mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        guard let width = chunkWidth else {
            let (k, v) = update(keys: keys, values: values)
            return MLXFast.scaledDotProductAttention(queries: queries, keys: k, values: v,
                                                     scale: scale, mask: mask)
        }
        // Project four chunks together but apply attention at the original
        // boundaries. Each query still sees BF16 only for the current chunk.
        let length = queries.dim(2)
        let cut = offset == 0 ? 2 * width + 1152 : 3 * width
        var early = [MLXArray](), late = [MLXArray]()
        for lo in stride(from: 0, to: length, by: width) {
            let hi = min(lo + width, length)
            let (k, v) = update(keys: keys[0..., 0..., lo..<hi, 0...],
                                values: values[0..., 0..., lo..<hi, 0...])
            func attend(_ range: Range<Int>) -> MLXArray {
                let end = k.dim(2) - (hi - range.upperBound)
                return MLXFast.scaledDotProductAttention(
                    queries: queries[0..., 0..., range, 0...], keys: k[0..., 0..., ..<end, 0...],
                    values: v[0..., 0..., ..<end, 0...], scale: scale, mask: mask)
            }
            // Truncate the early key range as well as the query range to
            // preserve the causal diagonal when the CPU cut crosses a chunk.
            if lo < cut { early.append(attend(lo..<min(cut, hi))) }
            if hi > cut { late.append(attend(max(lo, cut)..<hi)) }
        }
        func heads(_ xs: [MLXArray]) -> MLXArray {
            (xs.count == 1 ? xs[0] : concatenated(xs, axis: 2)).transposed(0, 2, 1, 3).reshaped(1, -1, 5120)
        }
        // The very next operation in the pinned model is this layer's o_proj.
        // Its split path can evaluate the early graph independently. The normal
        // graph remains available if the projection falls back to GPU-only.
        if !late.isEmpty { work?.rows = (heads(early), heads(late)) }
        return concatenated(early + late, axis: 2)
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let start = offset
        let (k, v) = packed.updateQuantized(keys: keys, values: values)
        offset = packed.offset
        if start == 0 { return (keys, values) }

        func attentionInput(_ rows: (MLXArray, MLXArray, MLXArray?), _ current: MLXArray) -> MLXArray {
            let dense = dequantized(rows.0, scales: rows.1, biases: rows.2,
                                    groupSize: packed.groupSize, bits: packed.bits, dtype: current.dtype)
            dense[.ellipsis, start ..< offset, 0...] = current
            return dense
        }
        return (attentionInput(k, keys), attentionInput(v, values))
    }
}

/// The Apple adapter uses only the pinned MLX prompt API. C++ validates the
/// prefix and writes subsequent cache rows through the same evaluated buffers.
final class PromptReader {
    let splitCount: SplitCount?
    let handle: NativeHandle
    private let model: any LanguageModel
    private var cache: [BaseKVCache] = []
    private var capacity = 0
    private let prefill = PrefillParameters(stepSize: 2048, chunking: .balanced)
    private var priorChunks: (width: Int, end: Int)?
    let kvBits: Int
    var allocatedBytes: Int { cache.flatMap { $0.innerState() }.reduce(0) { $0 + $1.nbytes } }
    private var layout: [(Int, DType)] {
        let row: [(Int, DType)] = kvBits == 4
            ? [(16, .uint32), (2, .bfloat16), (2, .bfloat16)]
            : [(128, .bfloat16)]
        return row + row
    }

    init(directory: URL, kvBits: Int, densePrefill: Bool, splitPrefill: PromptSplit) async throws {
        let native = try NativeHandle(directory)
        guard kvBits == 16 || (kvBits == 4 && native.config.kv_heads == 8)
        else { throw EngineError("Expected a 16-bit cache or a 4-bit cache with 8 KV heads") }
        self.kvBits = kvBits
        handle = native
        splitCount = splitPrefill == .off ? nil : SplitCount(grouped: splitPrefill == .grouped)
        model = try await native.promptModel(directory, densePrefill: densePrefill, split: splitCount)
        if splitPrefill == .grouped {
            guard model is Qwen3Model, native.config.heads == 40,
                  splitCount?.layers.allSatisfy({ $0.key != nil && $0.value != nil }) == true else {
                throw EngineError("Expected Qwen3-14B attention layers")
            }
        }
    }

    private func reserve(_ total: Int, keep: Int) {
        let c = handle.config
        if capacity < total {
            // Even a single scale array must span whole 16 KiB Metal pages.
            let step = kvBits == 4 ? 512 : 256
            capacity = ((min(Int(c.context), total + 1024) + step - 1) / step) * step
            if cache.isEmpty {
                cache = (0 ..< c.layers).map { _ -> BaseKVCache in
                    if kvBits == 4 { return QuantizedKVCache(groupSize: 64, bits: 4) }
                    return KVCacheSimple()
                }
            }
            for layer in cache {
                let next = layout.map { MLXArray.zeros([1, Int(c.kv_heads), capacity, $0.0], dtype: $0.1) }
                if keep > 0 {
                    for (i, old) in layer.innerState().enumerated() {
                        next[i][.ellipsis, ..<keep, 0...] = old[.ellipsis, ..<keep, 0...]
                    }
                    eval(next)
                }
                layer.state = next
            }
        }
        for layer in cache { layer.offset = keep }
    }

    // A new question about the same document may diverge inside a chunk. The
    // new chunk must see its own BF16 keys, including its unchanged first rows.
    // Reuse only whole chunks with the same boundaries in both requests.
    private func resume(_ input: LMInput.Text, prefix: Int, cache: [BaseKVCache]) throws -> LMInput.Text {
        let consumed = try withPreparedCache(cache, lengths: input.sequenceLengths) {
            let count = try prefill.forEachChunk(total: input.tokens.size, reserving: 1) { range in
                guard range.lowerBound >= prefix else { return }
                _ = model(input[.newAxis, range], cache: cache, state: nil)
                asyncEval(cache)
            }
            eval(cache)
            return count
        }
        return input[consumed...]
    }

    func generate(_ prompt: [UInt32], limit: Int, independent: Bool, sink: TokenSink) throws -> Int {
        splitCount?.value = 0
        splitCount?.overlaps = 0
        let native = handle.value, c = handle.config
        guard !prompt.isEmpty, limit > 0, limit <= Int(c.context),
              prompt.count <= Int(c.context) - limit, prompt.allSatisfy({ $0 < c.vocab })
        else { throw EngineError("Invalid token or request exceeds the \(c.context)-token model context") }
        var success = false
        defer { if !success { osc_reset(native); priorChunks = nil } }
        let prefillStep = prefill.resolvedStepSize()
        let extended = kvBits == 4 && c.yarn_factor > 1
        let matching = osc_reusable(native, prompt, prompt.count)
        let width = prefill.chunkLength(forChunking: prompt.count - 1)
        var reused = independent ? 0 : matching
        if independent, extended, prompt.count > prefillStep, let width,
           let priorChunks, priorChunks.width == width {
            reused = min(matching, priorChunks.end) / width * width
        }
        reserve(prompt.count + limit, keep: reused)
        let input = LMInput(tokens: MLXArray(prompt.dropFirst(independent ? 0 : reused).map(Int32.init)))
        // Only wrap a multi-chunk prefill. Short turns use the original affine
        // path so the same rows are rounded on a warm turn and a short replay.
        let promptCache: [BaseKVCache]
        if extended && input.text.tokens.size > prefillStep {
            guard let packed = cache as? [QuantizedKVCache] else { throw EngineError("Expected affine cache") }
            promptCache = packed.map { ChunkKVCache($0) }
        } else {
            promptCache = cache
        }
        let rem: LMInput.Text
        let total = input.text.tokens.size - 1
        if reused == 0, let splitCount, !splitCount.layers.isEmpty, let width, width >= 1536,
           total >= 6144, ((total + width - 1) / width).isMultiple(of: 4),
           let grouped = promptCache as? [ChunkKVCache] {
            // Group only fresh documents with complete groups. All warm turns
            // retain the existing cache boundaries and ordinary prefill route.
            for (index, layer) in grouped.enumerated() {
                layer.chunkWidth = width
                if index < splitCount.layers.count { layer.work = splitCount.layers[index] }
            }
            defer {
                for layer in grouped { layer.chunkWidth = nil; layer.work = nil }
                splitCount.layers.forEach { $0.clear() }
            }
            try withPreparedCache(promptCache, lengths: input.text.sequenceLengths) {
                for start in stride(from: 0, to: total, by: 4 * width) {
                    try Task.checkCancellation()
                    autoreleasepool {
                        let range = start..<min(start + 4 * width, total)
                        _ = model(input.text[.newAxis, range], cache: promptCache, state: nil)
                        eval(promptCache)
                        Memory.clearCache()
                    }
                }
            }
            rem = input.text[total...]
        } else if independent && reused > 0 {
            rem = try resume(input.text, prefix: reused, cache: promptCache)
        } else {
            guard case .tokens(let tail) = try model.prepare(
                input, cache: promptCache, state: nil, prefill: prefill)
            else { throw EngineError("Expected Qwen3 prompt tokens") }
            rem = tail
        }
        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {
            model.nextTokenLogits(rem[text: .newAxis], cache: promptCache, state: nil)
        }
        let prediction = argMax(output.logits[0, -1], axis: -1)
        eval(prediction)
        let first = prediction.item(UInt32.self)
        let tensors = cache.flatMap { $0.innerState() }
        eval(tensors)
        guard cache.allSatisfy({ $0.offset == prompt.count }) else { throw EngineError("Incomplete prompt cache") }
        let rows = layout
        let buffers = try tensors.enumerated().map { i, array -> OscBuffer in
            let (width, dtype) = rows[i % rows.count]
            let view = array.asData(access: .noCopy)
            guard array.dtype == dtype, view.shape == [1, Int(c.kv_heads), capacity, width],
                  Array(view.strides.suffix(3)) == [capacity * width, width, 1]
            else { throw EngineError("Unexpected KV cache layout") }
            return view.data.withUnsafeBytes {
                OscBuffer(data: UnsafeMutableRawPointer(mutating: $0.baseAddress), bytes: $0.count)
            }
        }
        // Cache arrays own the borrowed pointers. The synchronous C++ call drains all commands.
        let ok = withExtendedLifetime((tensors, sink)) {
            osc_generate(native, prompt, prompt.count, buffers, buffers.count, UInt32(capacity),
                         first, UInt32(limit), { context, token in
                Unmanaged<TokenSink>.fromOpaque(context!).takeUnretainedValue().push(token)
            }, Unmanaged.passUnretained(sink).toOpaque())
        }
        guard ok else { throw EngineError() }
        priorChunks = nil
        if (independent || reused == 0), extended, prompt.count > prefillStep, let width {
            priorChunks = (width, (prompt.count - 1) / width * width)
        }
        success = true
        return reused
    }
}

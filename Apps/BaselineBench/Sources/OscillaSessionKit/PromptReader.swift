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

    func promptModel(_ directory: URL) async throws -> any LanguageModel {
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
        try model.prepare()
        eval(model)
        MLX.Stream.gpu.synchronize()
        Memory.clearCache()
        return model
    }
}

/// Keep the current prefill chunk at its input precision for its own attention.
/// MLX stores all rows in affine4 immediately. Only the temporary attention input
/// sees the original rows. The cache passed to Metal never contains a BF16 copy.
private final class ChunkKVCache: BaseKVCache {
    private let packed: QuantizedKVCache

    init(_ packed: QuantizedKVCache) {
        self.packed = packed
        super.init()
        offset = packed.offset
    }

    override func innerState() -> [MLXArray] { packed.innerState() }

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
    let handle: NativeHandle
    private let model: any LanguageModel
    private var cache: [BaseKVCache] = []
    private var capacity = 0
    let kvBits: Int
    var allocatedBytes: Int { cache.flatMap { $0.innerState() }.reduce(0) { $0 + $1.nbytes } }
    private var layout: [(Int, DType)] {
        let row: [(Int, DType)] = kvBits == 4
            ? [(16, .uint32), (2, .bfloat16), (2, .bfloat16)]
            : [(128, .bfloat16)]
        return row + row
    }

    init(directory: URL, kvBits: Int) async throws {
        let native = try NativeHandle(directory)
        guard kvBits == 16 || (kvBits == 4 && native.config.kv_heads == 8)
        else { throw EngineError("Expected a 16-bit cache or a 4-bit cache with 8 KV heads") }
        self.kvBits = kvBits
        handle = native
        model = try await native.promptModel(directory)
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

    func generate(_ prompt: [UInt32], limit: Int, sink: TokenSink) throws -> Int {
        let native = handle.value, c = handle.config
        guard !prompt.isEmpty, limit > 0, limit <= Int(c.context),
              prompt.count <= Int(c.context) - limit, prompt.allSatisfy({ $0 < c.vocab })
        else { throw EngineError("Invalid token or request exceeds the \(c.context)-token model context") }
        var success = false
        defer { if !success { osc_reset(native) } }
        let reused = osc_reusable(native, prompt, prompt.count)
        reserve(prompt.count + limit, keep: reused)
        let suffix = MLXArray(prompt.dropFirst(reused).map(Int32.init))
        let prefillStep = 2048
        // Only wrap a multi-chunk prefill. Short turns use the original affine
        // path so the same rows are rounded on a warm turn and a short replay.
        let promptCache: [BaseKVCache]
        if kvBits == 4 && c.yarn_factor > 1 && suffix.size > prefillStep {
            guard let packed = cache as? [QuantizedKVCache] else { throw EngineError("Expected affine cache") }
            promptCache = packed.map { ChunkKVCache($0) }
        } else {
            promptCache = cache
        }
        guard case .tokens(let rem) = try model.prepare(
            LMInput(tokens: suffix), cache: promptCache, state: nil,
            prefill: PrefillParameters(stepSize: prefillStep, chunking: .balanced))
        else { throw EngineError("Expected Qwen3 prompt tokens") }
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
        success = true
        return reused
    }
}

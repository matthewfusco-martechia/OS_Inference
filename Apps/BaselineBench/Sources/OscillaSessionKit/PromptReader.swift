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

/// The Apple adapter uses only the pinned MLX prompt API. C++ validates the
/// prefix and writes subsequent cache rows through the same evaluated buffers.
final class PromptReader {
    let handle: NativeHandle
    private let model: any LanguageModel
    private var cache: [KVCacheSimple] = []
    private var capacity = 0

    init(directory: URL) async throws {
        let native = try NativeHandle(directory)
        handle = native
        model = try await native.promptModel(directory)
    }

    private func reserve(_ total: Int, keep: Int) {
        let c = handle.config
        if capacity < total {
            capacity = ((min(Int(c.context), total + 1024) + 255) / 256) * 256
            let shape = [1, Int(c.kv_heads), capacity, 128]
            if cache.isEmpty { cache = (0 ..< c.layers).map { _ in KVCacheSimple() } }
            for layer in cache {
                let next = [MLXArray.zeros(shape, dtype: .bfloat16), MLXArray.zeros(shape, dtype: .bfloat16)]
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
        guard case .tokens(let rem) = try model.prepare(
            LMInput(tokens: suffix), cache: cache, state: nil,
            prefill: PrefillParameters(stepSize: 2048, chunking: .balanced))
        else { throw EngineError("Expected Qwen3 prompt tokens") }
        let output = withPreparedCache(cache, lengths: rem.sequenceLengths) {
            model.nextTokenLogits(rem[text: .newAxis], cache: cache, state: nil)
        }
        let prediction = argMax(output.logits[0, -1], axis: -1)
        eval(prediction)
        let first = prediction.item(UInt32.self)
        let tensors = cache.flatMap { $0.innerState() }
        eval(tensors)
        guard cache.allSatisfy({ $0.offset == prompt.count }) else { throw EngineError("Incomplete prompt cache") }
        let buffers = try tensors.map { array -> OscBuffer in
            let view = array.asData(access: .noCopy)
            guard array.dtype == .bfloat16, view.shape == [1, Int(c.kv_heads), capacity, 128],
                  Array(view.strides.suffix(3)) == [capacity * 128, 128, 1]
            else { throw EngineError("Expected a contiguous BF16 KV cache") }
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

// Scratch-only multi-row prompt forward. The model owns all checkpoint
// views and handles the last token, logits, and every unsupported request.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import OscillaEngine

final class M5Unified {
    static let request = ProcessInfo.processInfo.environment["OS_M5_UNIFIED"] ?? ""
    static let strict = !request.isEmpty && ProcessInfo.processInfo.environment["OS_M5_UNIFIED_STRICT"] == "1"
    private static let scale = pow(Float(128), -0.5)
    // Verified settings in gate, up, down, Q, O, K, V order.
    private static let short = "naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64"
    private static let long = "naxlocal64,naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64"
    private enum Role: Int { case gate, up, down, query, output, key, value }
    private struct Block {
        let pre: RMSNorm, post: RMSNorm, queryNorm: RMSNorm, keyNorm: RMSNorm
        let products: [QuantizedLinear]

        init?(_ modules: [String: Module], _ layer: Int) {
            let prefix = "model.layers.\(layer)."
            guard let a = modules[prefix + "input_layernorm"] as? RMSNorm,
                  let b = modules[prefix + "post_attention_layernorm"] as? RMSNorm,
                  let q = modules[prefix + "self_attn.q_norm"] as? RMSNorm,
                  let k = modules[prefix + "self_attn.k_norm"] as? RMSNorm,
                  [a,b].allSatisfy({ $0.weight.shape == [5120] }),
                  [q,k].allSatisfy({ $0.weight.shape == [128] }),
                  [a,b,q,k].allSatisfy({ $0.weight.dtype == .bfloat16 }) else { return nil }
            pre = a
            post = b
            queryNorm = q
            keyNorm = k
            var projections = [QuantizedLinear]()
            let specs = [
                ("mlp.gate_proj", 5120, 17408), ("mlp.up_proj", 5120, 17408),
                ("mlp.down_proj", 17408, 5120), ("self_attn.q_proj", 5120, 5120),
                ("self_attn.o_proj", 5120, 5120), ("self_attn.k_proj", 5120, 1024),
                ("self_attn.v_proj", 5120, 1024)
            ]
            for (role, input, output) in specs {
                guard let p = modules[prefix + role] as? QuantizedLinear,
                      p.bits == 4, p.groupSize == 64, p.mode == .affine,
                      p.bias == nil, p.globalScale == nil,
                      p.weight.dtype == .uint32, p.weight.shape == [output, input / 8],
                      p.scales.dtype == .bfloat16, p.scales.shape == [output, input / 64],
                      let bias = p.biases, bias.dtype == .bfloat16, bias.shape == p.scales.shape
                else { return nil }
                projections.append(p)
            }
            products = projections
        }
    }

    private let embedding: QuantizedEmbedding
    private let rope: YarnRoPE
    private let blocks: [Block]

    init?(_ model: any LanguageModel, _ handle: NativeHandle, _ directory: URL) {
        let c = handle.config
        guard Self.request == "on" || Self.request == "ffn",
              CommandLine.arguments.dropFirst().first == "probe", model is Qwen3Model,
              osc_shard_count(handle.value) == 2, c.yarn_factor == 4,
              c.layers == 40, c.heads == 40, c.kv_heads == 8, c.hidden == 5120,
              c.intermediate == 17408, let yarn = handle.promptYarn,
              let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
              M5Attention.matchesProfile(data, directory) else { return nil }
        let modules = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        guard let embed = modules["model.embed_tokens"] as? QuantizedEmbedding,
              embed.bits == 4, embed.groupSize == 64, embed.mode == .affine,
              embed.globalScale == nil, embed.scales.dtype == .bfloat16, embed.shape.1 == 5120
        else { return nil }
        let layers = (0..<40).compactMap { Block(modules, $0) }
        guard layers.count == 40 else { return nil }
        embedding = embed
        rope = yarn
        blocks = layers
    }

    private struct Counts {
        var projections = [Int](repeating: 0, count: 39 * 7)
        var tails = [Int](repeating: 0, count: 39 * 7)
        var fused = 0
    }

    private func forward(_ tokens: MLXArray, _ layers: [ChunkKVCache], _ modes: [String],
                         _ tail: Bool, _ counts: inout Counts) {
        let m = tokens.dim(1)
        var hidden = embedding(tokens)
        for (index, block) in blocks.enumerated() {
            let cache = layers[index]
            let x = block.pre(hidden)
            let start = cache.offset
            func project(_ role: Role, _ input: MLXArray) -> MLXArray {
                let i = role.rawValue
                let p = block.products[i]
                guard index < 39, input.dtype == .bfloat16, input.shape == [1, m, p.shape.1],
                      let biases = p.biases else { return p(input) }
                let slot = index * 7 + i
                counts.projections[slot] += 1
                if tail { counts.tails[slot] += 1 }
                return M5Packed.run(modes[i], input, p.weight, p.scales, biases)
            }
            // Only the final layer's K/V are consumers of this chunk.
            // Keep those two projections on the original QuantizedLinear.
            let query = index == 39 ? nil : project(.query, x)
            let key = project(.key, x)
            let value = project(.value, x)
            let k = rope(block.keyNorm(key.reshaped(1, m, 8, 128)).transposed(0, 2, 1, 3),
                         offset: start)
            let v = value.reshaped(1, m, 8, 128).transposed(0, 2, 1, 3)
            guard let query else {
                cache.appendOnly(keys: k, values: v)
                return
            }
            let q = rope(block.queryNorm(query.reshaped(1, m, 40, 128)).transposed(0, 2, 1, 3),
                         offset: start)
            let attention = cache.updateAndAttend(
                queries: q, keys: k, values: v, scale: Self.scale, mask: .causal)
            let context = attention.transposed(0, 2, 1, 3).reshaped(1, m, 5120)
            let residual = hidden + project(.output, context)
            let post = block.post(residual)
            let gate = project(.gate, post)
            let up = project(.up, post)
            let active: MLXArray
            if Self.request == "ffn", let result = M5UnifiedFFN.run(gate, up) {
                active = result
                counts.fused += 1
            } else {
                // This is the original Qwen3 swiGLU dispatch.
                active = gate.dtype == up.dtype ? compiledSiluProduct(gate, up) : MLXNN.silu(gate) * up
            }
            hidden = residual + project(.down, active)
        }
    }

    // A nil return is possible only before the first cache update.
    func prepare(_ input: LMInput, _ cache: [BaseKVCache], _ prefill: PrefillParameters,
                 reused: Int, kvBits: Int, limit: Int) throws -> LMInput.Text? {
        let n = input.text.tokens.size
        let chunks = n == 8192 ? 4 : 16
        let width = n == 8192 ? 2048 : 2044
        let csv = n == 8192 ? Self.short : Self.long
        let modes = csv.components(separatedBy: ",")
        guard reused == 0, kvBits == 4, limit == 64, n == 8192 || n == 32704,
              input.text.tokens.shape == [n], input.text.mask == nil,
              prefill.chunkLength(forChunking: n - 1) == width,
              modes.count == 7, modes.allSatisfy({ M5Packed.modes.contains($0) }),
              MLX.Device.defaultDevice().deviceType == .gpu,
              let layers = cache as? [ChunkKVCache], layers.count == 40,
              layers.allSatisfy({ $0.acceptsUnified(n) }) else { return nil }
        let active = layers.prefix(39)
        for layer in active { layer.armAttention("nax64", n) }
        defer { for layer in active { layer.disableAttention() } }
        var counts = Counts()
        let processed = try withPreparedCache(cache, lengths: input.text.sequenceLengths) {
            let rows = try prefill.forEachChunk(total: n, reserving: 1) { span in
                forward(input.text[.newAxis, span].tokens, layers, modes, span.count < width, &counts)
                asyncEval(cache)
            }
            eval(cache)
            return rows
        }
        guard processed == n - 1, layers.allSatisfy({ $0.offset == processed })
        else { throw EngineError("Incomplete M5 unified prompt cache") }
        let calls = counts.projections.reduce(0, +), tails = counts.tails.reduce(0, +)
        let history = active.reduce(0) { $0 + $1.historyCalls }
        let historyTails = active.reduce(0) { $0 + $1.historyTails }
        if counts.projections.allSatisfy({ $0 == chunks }), counts.tails.allSatisfy({ $0 == 1 }),
           active.allSatisfy({ $0.completeAttention }),
           counts.fused == (Self.request == "ffn" ? chunks * 39 : 0) {
            let note = "M5UNIFIED \(Self.request) \(csv) \(calls) \(tails) \(history) \(historyTails) \(counts.fused)\n"
            FileHandle.standardError.write(Data(note.utf8))
        } else if Self.strict {
            throw EngineError("Incomplete M5 unified schedule \(calls) \(tails) \(history) \(historyTails) \(counts.fused)")
        }
        return input.text[processed...]
    }
}

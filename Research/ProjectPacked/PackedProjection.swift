// Isolated interactive probe only. The stock arm installs no module overrides.
import Foundation
import Metal
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import OscillaEngine

private final class ProjectPackedLinear: QuantizedLinear {
    private var window: PackedWindow?
    private var index = 0
    private var inputFeatures = 0
    private var variant = ""

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let window, window.rows != 0 else { return super.callAsFunction(x) }
        // Throw at the end of graph construction on any unexpected call.
        // Never retry a forward that has already appended live K/V.
        guard window.visit(index, valid: x.dtype == .bfloat16 &&
                           x.shape == [1, window.rows, inputFeatures] && biases != nil),
              let b = biases else { return super.callAsFunction(x) }
        return M5Packed.run(variant, x, weight, scales, b)
    }

    static func install(_ trial: PackedTrial, in model: any LanguageModel, native: NativeHandle) throws {
        guard let window = trial.window else { return }
        let c = native.config
        guard model is Qwen3Model, osc_shard_count(native.value) == 2,
              c.layers == 40, c.hidden == 5120, c.intermediate == 17408,
              c.heads == 40, c.kv_heads == 8, c.yarn_factor == 4,
              trial.modes.count == 7, trial.modes.allSatisfy({ M5Packed.modes.contains($0) })
        else { throw PackedError.module }
        let roles = [
            ("mlp.gate_proj", 5120, 17408), ("mlp.up_proj", 5120, 17408),
            ("mlp.down_proj", 17408, 5120), ("self_attn.q_proj", 5120, 5120),
            ("self_attn.o_proj", 5120, 5120), ("self_attn.k_proj", 5120, 1024),
            ("self_attn.v_proj", 5120, 1024)
        ]
        let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        var changes = [(String, Module)]()
        for layer in 0..<39 {
            for (spec, mode) in zip(roles, trial.modes) {
                let (suffix, input, output) = spec
                let key = "model.layers.\(layer).\(suffix)"
                guard let source = leaves[key] as? QuantizedLinear,
                      source.bits == 4, source.groupSize == 64, source.mode == .affine,
                      source.bias == nil, source.globalScale == nil,
                      source.weight.dtype == .uint32, source.weight.shape == [output, input / 8],
                      source.scales.dtype == .bfloat16, source.scales.shape == [output, input / 64],
                      let b = source.biases, b.dtype == .bfloat16, b.shape == source.scales.shape
                else { throw PackedError.module }
                let leaf = ProjectPackedLinear(weight: source.weight, scales: source.scales,
                                               biases: b, groupSize: 64, bits: 4)
                leaf.window = window
                leaf.index = changes.count
                leaf.inputFeatures = input
                leaf.variant = mode
                changes.append((key, leaf))
            }
        }
        guard changes.count == PackedWindow.slots else { throw PackedError.module }
        try model.update(modules: ModuleChildren.unflattened(changes), verify: [.noUnusedKeys])
    }
}

package final class PackedTrial {
    let n: Int
    let requested: Bool
    let profile: String
    let window: PackedWindow?
    let modes: [String]
    private var turns = [Int: PackedTurn]()
    private var receipts = [Int: [String: Any]]()
    private weak var lease: CheckpointLease?

    init(_ n: Int, stock: String, option: String?) throws {
        guard n == 8192 || n == 32704, option == nil || option == "0" || option == "1"
        else { throw PackedError.selection }
        self.n = n
        let ask = option == "1"
        requested = ask
        // No Metal inquiry on the reference path. An unsupported device can
        // still run the stock reader, but cannot submit a candidate result.
        let active = ask && ProcessInfo.processInfo.physicalMemory == (UInt64(48) << 30)
            && MTLCreateSystemDefaultDevice()?.name == "Apple M5 Pro"
            && MLX.Device.defaultDevice().deviceType == .gpu
        profile = active ? stock + "-p7-v1-\(n)" : stock
        window = active ? PackedWindow() : nil
        // Order is gate/up/down/Q/O/K/V. Selection is frozen per reader.
        modes = active ? (0..<7).map {
            $0 == (n == 8192 ? 3 : 4) ? "nax64" : "naxlocal64"
        } : []
    }

    func bind(_ authorization: (any ProjectAuthorization)?, scope: String) throws {
        guard lease == nil, let pinned = authorization as? CheckpointLease,
              pinned.packedProfile == profile, pinned.scope.utf8.elementsEqual(scope.utf8)
        else { throw PackedError.scope }
        try pinned.requireActive(owner: scope)
        lease = pinned
    }

    func install(in model: any LanguageModel, native: NativeHandle) throws {
        guard lease?.active == true else { throw PackedError.scope }
        try ProjectPackedLinear.install(self, in: model, native: native)
    }

    func begin(slot: Int, count: Int, plan: ProjectPlan, cap: Int, creating: Bool,
               match: Int, limit: Int, reuse: Bool, scope: String) throws -> PackedTurn {
        guard let lease, turns[slot] == nil else { throw PackedError.scope }
        try lease.requireActive(owner: scope)
        let turn = try PackedTurn(slot: slot, n: n, count: count, plan: plan, cap: cap, creating: creating,
                                  match: match, limit: limit, reuse: reuse, window: window)
        turns[slot] = turn
        return turn
    }

    func record(slot: Int, usage: ProjectUsage, first: UInt64, visible: UInt64?) throws {
        guard let visible, let turn = turns[slot], receipts[slot] == nil,
              let prediction = turn.prediction, prediction <= first, first <= visible,
              turn.reused == usage.reused, turn.prefix == usage.prefixUsed,
              turn.prompt == usage.processed + usage.reused,
              usage.activeTokens == usage.prefixUsed + usage.privateTokens,
              usage.activeBytes == usage.activeTokens * rowBytes else { throw PackedError.receipt }
        receipts[slot] = [
            "slot": slot, "prompt_rows": turn.prompt, "reused_rows": usage.reused,
            "processed_rows": usage.processed, "prefix_rows": usage.prefixUsed,
            "chunk_rows": turn.chunks, "calls": turn.calls, "tail_calls": turn.tailCalls,
            "active_rows": usage.activeTokens, "active_bytes": usage.activeBytes,
            "private_rows": usage.privateTokens, "allocated_bytes": usage.allocatedBytes,
            "prediction_ns": prediction, "first_ns": first, "visible_ns": visible
        ]
    }

    func emit(run: String, mode: InteractiveMode, value: Int, owner: CheckpointLease) throws {
        let slots = mode == .alone ? [2] : [0, 1, 2]
        guard lease === owner, !owner.active, (window?.rows ?? 0) == 0,
              receipts.keys.sorted() == slots, turns.keys.sorted() == slots
        else { throw PackedError.receipt }
        let message: [String: Any] = [
            "schema": 1, "run": run, "n": n, "mode": mode.rawValue, "value": value,
            "profile": profile, "requested": requested,
            "route": window == nil ? "stock" : "packed",
            "fallback": requested && window == nil ? "unsupported_device" : "none",
            "modes": modes, "jobs": slots.compactMap { receipts[$0] }
        ]
        let json = try JSONSerialization.data(withJSONObject: message, options: [.sortedKeys])
        FileHandle.standardError.write(Data("PROJECT_PACKED ".utf8) + json + Data([10]))
    }
}

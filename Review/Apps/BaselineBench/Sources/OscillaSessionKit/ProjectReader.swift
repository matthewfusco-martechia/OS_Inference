import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import OscillaEngine
import Tokenizers

/// Payload byte counts exclude pitch padding. allocatedBytes includes padding
/// for all retained KV planes, excluding weights and temporary MLX allocations.
package struct ProjectUsage {
    package let reused, processed, width, generated: Int
    package let prefixUsed, activeTokens, activeBytes: Int
    package let sharedTokens, sharedBytes, privateTokens, agentPrivateBytes: Int
    package let privateBytes, allocatedBytes: Int
    package let cacheSHA256: String?
}

/// One privately owned chat offered by the host at a prefill boundary.
/// Completion runs synchronously before the background prompt resumes.
package struct ProjectChat {
    fileprivate let scope: String
    fileprivate let prompt: [UInt32]
    fileprivate let limit: Int
    fileprivate let audit: Bool
    fileprivate let cancelled: () -> Bool
    fileprivate let onToken: (UInt32) -> Bool
    fileprivate let completion: (Result<ProjectUsage, Error>) -> Void

    package init(scope: String, prompt: [UInt32], limit: Int, audit: Bool = false,
                 cancelled: @escaping () -> Bool = { false }, onToken: @escaping (UInt32) -> Bool,
                 completion: @escaping (Result<ProjectUsage, Error>) -> Void) {
        self.scope = scope
        self.prompt = prompt
        self.limit = limit
        self.audit = audit
        self.cancelled = cancelled
        self.onToken = onToken
        self.completion = completion
    }
}

#if OS_PROJECT_LAYER_CHAT
// A request-local choice, never retained on the reader or its caches.
private enum ProjectOffer {
    case chunk((Int) -> ProjectChat?)
    case layer(ProjectLayerSchedule.Interval, (Int, UInt64) -> ProjectChat?)
}
#else
private typealias ProjectOffer = (Int) -> ProjectChat?
#endif

private let layerBytes = 8 * 2 * (64 + 4 + 4)
private let tokenBytes = 40 * layerBytes
private let rowLayout: [(Int, DType)] = [(16, .uint32), (2, .bfloat16), (2, .bfloat16)]

private func privateCache(capacity: Int) -> QuantizedKVCache {
    let packed = QuantizedKVCache(groupSize: 64, bits: 4)
    packed.state = (0..<6).map {
        let (words, dtype) = rowLayout[$0 % 3]
        return MLXArray.zeros([1, 8, capacity, words], dtype: dtype)
    }
    packed.offset = 0
    return packed
}

// This object keeps the mapping and its model alive through every borrowed
// MLX view and the synchronous native generation call. Only the writer sees
// an unsealed mapping, and then only rows in previously completed chunks.
private final class ProjectMapping {
    let owner: NativeHandle
    let scope: String
    let value: OpaquePointer
    let width, capacity: Int
    private(set) var ids: [UInt32]
    var allocated: Int { osc_project_bytes(value) }

    init(owner: NativeHandle, scope: String, ids: [UInt32], width: Int) throws {
        guard let p = osc_project_create(owner.value, scope, ids, ids.count, UInt32(width))
        else { throw EngineError() }
        self.owner = owner
        self.scope = scope
        self.ids = ids
        self.width = width
        self.value = p
        self.capacity = Int(osc_project_capacity(p))
    }

    deinit { osc_project_destroy(value) }

    func seal(completed: Int) throws {
        guard osc_project_seal(value, scope) else { throw EngineError() }
        ids = Array(ids.prefix(completed))
    }

    func view(_ index: Int) throws -> UnsafeRawPointer {
        let plane = osc_project_plane(value, scope, index)
        guard let data = plane.data, plane.bytes == 8 * capacity * (index % 3 == 0 ? 64 : 4)
        else { throw EngineError("Missing project plane") }
        return data
    }

    func rows(_ index: Int, count: Int) throws -> MLXArray {
        let (words, dtype) = rowLayout[index % 3]
        let raw = UnsafeMutableRawPointer(mutating: try view(index))
        let plane = MLXArray(rawPointer: raw, [1, 8, capacity, words], dtype: dtype) { [self] in
            withExtendedLifetime(self) {}
        }
        return plane[0..., 0..., ..<count, 0...]
    }
}

/// The outer offset is the absolute RoPE position. QuantizedKVCache owns
/// only private rows, so an update can never write through a project view.
private final class ProjectLayer: BaseKVCache, KVCacheAttentionProtocol {
    private let packed: QuantizedKVCache
    private let prefix: [MLXArray]
    private let shared: Int

    init(layer: Int, project: ProjectMapping?, shared: Int, capacity: Int) throws {
        self.shared = shared
        packed = privateCache(capacity: capacity)
        if let project {
            prefix = try (0..<6).map { try project.rows(6 * layer + $0, count: shared) }
        } else {
            prefix = []
        }
        super.init()
        offset = shared
    }

    override func innerState() -> [MLXArray] { packed.innerState() }

    func updateAndAttend(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                         mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        let (k, v) = update(keys: keys, values: values)
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: k, values: v, scale: scale, mask: mask)
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let start = offset
        let (k, v) = packed.updateQuantized(keys: keys, values: values)
        offset = shared + packed.offset
        if start == 0 { return (keys, values) }

        func attention(_ rows: (MLXArray, MLXArray, MLXArray?), _ live: MLXArray, _ base: Int) -> MLXArray {
            func plane(_ tail: MLXArray, _ slot: Int) -> MLXArray {
                if shared == 0 { return tail }
                return concatenated([prefix[base + slot], tail], axis: 2)
            }
            let dense = dequantized(plane(rows.0, 0), scales: plane(rows.1, 1),
                                    biases: rows.2.map { plane($0, 2) },
                                    groupSize: packed.groupSize, bits: packed.bits, dtype: live.dtype)
            // Identical to ChunkKVCache. Only historical rows use affine4.
            dense[.ellipsis, start ..< offset, 0...] = live
            return dense
        }
        return (attention(k, keys, 0), attention(v, values, 3))
    }
}

private struct ProjectTail {
    let layers: [BaseKVCache]
    let capacity: Int

    init(project: ProjectMapping?, shared: Int, rows: Int, ordinary: Bool = false) throws {
        let pitch = (rows + 511) / 512 * 512
        capacity = pitch
        if ordinary {
            guard shared == 0, project == nil else { throw EngineError("Unexpected shared short prompt") }
            layers = (0..<40).map { _ in privateCache(capacity: pitch) }
        } else {
            layers = try (0..<40).map {
                try ProjectLayer(layer: $0, project: project, shared: shared, capacity: pitch)
            }
        }
    }

    func evaluated(_ count: Int) throws -> [MLXArray] {
        let tensors = layers.flatMap { $0.innerState() }
        eval(tensors)
        guard tensors.count == 240, layers.allSatisfy({ $0.offset == count })
        else { throw EngineError("Incomplete project cache") }
        return tensors
    }

    func buffers(_ tensors: [MLXArray]) throws -> [OscBuffer] {
        try tensors.enumerated().map { i, array in
            let (words, dtype) = rowLayout[i % 3]
            let view = array.asData(access: .noCopy)
            guard array.dtype == dtype, view.shape == [1, 8, capacity, words],
                  Array(view.strides.suffix(3)) == [capacity * words, words, 1]
            else { throw EngineError("Unexpected private cache stride") }
            return view.data.withUnsafeBytes {
                OscBuffer(data: UnsafeMutableRawPointer(mutating: $0.baseAddress), bytes: $0.count)
            }
        }
    }
}

private struct ProjectBranch {
    // Only private IDs, including the last prediction, which has no KV row yet.
    let history: [UInt32]
    let prefixUsed, capacity: Int
    let tensors: [MLXArray]
    var privateRows: Int { history.count - 1 }

    func digest(_ mapping: ProjectMapping?) throws -> String {
        var hash = SHA256()
        for (index, tensor) in tensors.enumerated() {
            let stride = index % 3 == 0 ? 64 : 4
            let view = tensor.asData(access: .noCopy)
            let common = prefixUsed == 0 ? nil : try mapping?.view(index)
            guard prefixUsed == 0 || common != nil else { throw EngineError("Missing digest prefix") }
            view.data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                for h in 0..<8 {
                    if let common, let mapping {
                        let first = common.advanced(by: h * mapping.capacity * stride)
                        hash.update(bufferPointer: UnsafeRawBufferPointer(start: first, count: prefixUsed * stride))
                    }
                    let tail = bytes.baseAddress!.advanced(by: h * capacity * stride)
                    hash.update(bufferPointer: UnsafeRawBufferPointer(start: tail, count: privateRows * stride))
                }
            }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// One owner, one loaded model and a serial execution lane. Each call takes
/// the caller's complete prompt. Only authorized project rows can cross slots.
/// Successful generation replaces one branch. Cancellation commits nothing.
package final class ProjectReader {
    private let handle: NativeHandle
    private let model: any LanguageModel
    private let tokenizer: any Tokenizers.Tokenizer
    private let owner: String
    private let cacheBudget: UInt64
    private static let chatReserve = UInt64(2560 * tokenBytes)
    private let authorization: (any ProjectAuthorization)?
    private var revoked = false
    private let lane = NSLock()
    private let prefill = PrefillParameters(stepSize: 2048, chunking: .balanced)
    private var project: ProjectMapping?
    private var branches: [Int: ProjectBranch] = [:]

    #if OS_PROJECT_SCALE
    private var scale: ProjectScalePlan?
    private var admission: (held: UInt64, required: UInt64)?

    convenience init(directory: URL, scope: String, scale: ProjectScalePlan) async throws {
        try await self.init(directory: directory, scope: scope, cacheBudget: scale.budget)
        self.scale = scale
    }

    // Inspect actual retained branches after a successful request or a
    // rejected allocation. The final pass re-reads all live KV planes.
    func scaleState(scope: String, final: Bool) throws ->
        (held: UInt64, required: UInt64, retained: Int, hashes: [String: String]?) {
        try enter(scope)
        defer { lane.unlock() }
        guard scale != nil, let admission else { throw EngineError("Missing scale admission") }
        let retained = branches.values.reduce(project?.allocated ?? 0) { $0 + $1.capacity * tokenBytes }
        var hashes = [String: String]()
        if final {
            for (slot, branch) in branches { hashes[String(slot)] = try branch.digest(project) }
        }
        return (admission.held, admission.required, retained, final ? hashes : nil)
    }
    #endif

    private func validSlot(_ agent: Int) -> Bool {
        #if OS_PROJECT_SCALE
        if let scale { return (0..<scale.slots).contains(agent) }
        #endif
        return (0...2).contains(agent)
    }

    package init(directory: URL, scope: String, authorization: (any ProjectAuthorization)? = nil,
                 cacheBudget: UInt64 = 2560 << 20) async throws {
        guard cacheBudget >= Self.chatReserve else { throw EngineError("Insufficient chat reserve") }
        self.cacheBudget = cacheBudget
        self.authorization = authorization
        if let authorization {
            guard authorization.scope.utf8.elementsEqual(scope.utf8),
                  directory.standardizedFileURL == authorization.directory else {
                throw ProjectAccessError.mismatched
            }
            try authorization.validate()
        }
        guard !scope.isEmpty, !scope.utf8.contains(0) else { throw EngineError("Invalid project scope") }
        let native = try NativeHandle(directory)
        guard osc_prepare_project(native.value) else { throw EngineError() }
        owner = scope
        handle = native
        tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        model = try await native.promptModel(directory, densePrefill: false, split: nil)
        guard model is Qwen3Model else { throw EngineError("Expected extended Qwen3-14B") }
        if let authorization {
            try authorization.validate()
            let pinned = authorization.shards
            guard pinned.count == 2, pinned.count == osc_shard_count(native.value) else {
                throw ProjectAccessError.mismatched
            }
            for (index, file) in pinned.enumerated() {
                guard osc_project_matches_source(native.value, index, file.device, file.inode, file.bytes)
                else { throw ProjectAccessError.mismatched }
            }
        }
    }

    package func decode(_ tokens: [UInt32]) -> String {
        tokenizer.decode(tokens: tokens.map(Int.init), skipSpecialTokens: true)
    }

    private func enter(_ scope: String) throws {
        guard owner.utf8.elementsEqual(scope.utf8) else { throw EngineError("Unauthorized project scope") }
        guard lane.try() else { throw EngineError("Project model is busy") }
        if revoked {
            lane.unlock()
            throw ProjectAccessError.revoked
        }
    }

    /// An explicit forget permanently invalidates this reader, including when
    /// deleting the file or its key fails. Report that failure and retry deletion.
    package func forget(scope: String, remove: () throws -> Void) throws {
        try enter(scope)
        defer { lane.unlock() }
        revoked = true
        authorization?.revoke()
        branches.removeAll()
        project = nil
        try remove()
    }

    package func reset(scope: String) throws {
        try enter(scope)
        defer { lane.unlock() }
        branches.removeAll()
        project = nil
    }

    package func reset(scope: String, agent: Int) throws {
        try enter(scope)
        defer { lane.unlock() }
        guard validSlot(agent) else { throw EngineError("Invalid project slot") }
        branches[agent] = nil
    }

    package func auditBranch(scope: String, agent: Int) throws -> (activeTokens: Int, cacheSHA256: String) {
        try enter(scope)
        defer { lane.unlock() }
        try authorization?.requireActive(owner: owner)
        guard let branch = branches[agent] else { throw EngineError("No committed branch") }
        let digest = try branch.digest(project)
        try authorization?.requireActive(owner: owner)
        return (branch.prefixUsed + branch.privateRows, digest)
    }

    private func plan(_ prompt: [UInt32], shareable: Int) throws -> ProjectPlan {
        let c = handle.config
        guard !prompt.isEmpty, prompt.count < Int(c.context),
              (0...prompt.count).contains(shareable), prompt.allSatisfy({ $0 < c.vocab })
        else { throw EngineError("Invalid project prompt or sharing cap") }
        let width = prompt.count > prefill.resolvedStepSize()
            ? prefill.chunkLength(forChunking: prompt.count - 1) : nil
        return ProjectPlan(total: prompt.count, shareable: shareable, balancedWidth: width)
    }

    /// Preflight retained and incoming cache pages. Weights, Metal workspace,
    /// allocator slack, the tokenizer and archive buffers have separate costs.
    private func admit(_ work: OscProjectWork, count: Int, limit: Int, shared: Int,
                       candidate: Int = 0, paused: UInt64 = 0) throws -> UInt64 {
        var input = OscProjectBudgetInput()
        input.ceiling_bytes = cacheBudget
        input.chat_reserve_bytes = Self.chatReserve
        input.held_prefix_bytes = UInt64(project?.allocated ?? 0)
        input.held_private_bytes = UInt64(branches.values.reduce(0) { $0 + $1.capacity * tokenBytes })
        input.in_flight_bytes = paused
        input.page_bytes = UInt32(getpagesize())
        input.prompt_tokens = UInt32(count)
        input.output_limit = UInt32(limit)
        input.shared_rows = UInt32(shared)
        input.candidate_rows = UInt32(candidate)
        input.work = work
        var budget = OscProjectBudget()
        let admitted = osc_project_budget(&input, &budget)
        #if OS_PROJECT_SCALE
        if scale != nil { admission = (budget.held_bytes, budget.required_bytes) }
        #endif
        guard admitted else {
            if budget.required_bytes > 0 { throw ProjectAccessError.deferForMemory }
            throw EngineError("Invalid KV allocation plan")
        }
        return budget.extra_bytes
    }

    /// Records are bounded to one layer and one balanced chunk. The host
    /// authenticates the scope, model, settings and preceding token sequence.
    package func exportPrefix(scope: String, to records: any ProjectRecords) throws {
        try enter(scope)
        defer { lane.unlock() }
        guard let authorization else { throw ProjectAccessError.mismatched }
        try authorization.authorize(records, owner: scope)
        guard let p = project else { return }
        for chunk in 0..<(p.ids.count / p.width) {
            try authorization.requireActive(owner: owner)
            let ids = Array(p.ids[(chunk * p.width)..<((chunk + 1) * p.width)])
            for layer in 0..<40 {
                try Task.checkCancellation()
                var data = Data(count: p.width * layerBytes)
                let ok = data.withUnsafeMutableBytes { bytes in
                    osc_project_export(p.value, scope, UInt32(chunk), UInt32(layer),
                                       bytes.baseAddress, bytes.count)
                }
                guard ok else { throw EngineError() }
                try records.write(chunk, ids, layer, data)
            }
        }
        try authorization.authorize(records, owner: owner)
    }

    /// A miss terminates the prefix at the preceding complete chunk. Any
    /// validation error or failed authentication leaves the session empty.
    package func restorePrefix(_ prompt: [UInt32], scope: String, shareable: Int,
                               from records: any ProjectRecords) throws -> Int {
        try enter(scope)
        defer { lane.unlock() }
        guard branches.isEmpty, project == nil else { throw ProjectAccessError.nonempty }
        guard let authorization else { throw ProjectAccessError.mismatched }
        try authorization.authorize(records, owner: scope)
        let spec = try plan(prompt, shareable: shareable)
        guard spec.authorized > 0 else { return 0 }
        _ = try admit(OSC_KV_RESTORE, count: prompt.count, limit: 0, shared: 0, candidate: spec.authorized)
        var candidate: ProjectMapping?
        var complete = 0
        chunks: for chunk in 0..<(spec.authorized / spec.width) {
            try authorization.requireActive(owner: owner)
            let ids = Array(prompt[(chunk * spec.width)..<((chunk + 1) * spec.width)])
            for layer in 0..<40 {
                try Task.checkCancellation()
                guard let data = try records.read(chunk, ids, layer) else { break chunks }
                guard data.count == layerBytes * spec.width else { throw EngineError("Invalid project record") }
                if candidate == nil {
                    candidate = try ProjectMapping(owner: handle, scope: scope,
                        ids: Array(prompt.prefix(spec.authorized)), width: spec.width)
                }
                guard let p = candidate else { throw EngineError("Missing project allocation") }
                let ok = data.withUnsafeBytes { bytes in
                    osc_project_import(p.value, scope, UInt32(chunk), UInt32(layer),
                                       bytes.baseAddress, bytes.count)
                }
                guard ok else { throw EngineError() }
            }
            complete += spec.width
        }
        try authorization.authorize(records, owner: owner)
        if complete > 0, let p = candidate {
            try p.seal(completed: complete)
            project = p
        }
        return complete
    }

    package func generate(_ prompt: [UInt32], scope: String, agent: Int, shareable: Int, limit: Int,
                          reuse: Bool = true, audit: Bool = false, cancelled: @escaping () -> Bool = { false },
                          serviceChat: ((Int) -> ProjectChat?)? = nil,
                          onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        try enter(scope)
        defer { lane.unlock() }
        #if OS_PROJECT_SCALE
        if let scale {
            admission = nil
            guard scale.accepts(slot: agent, count: prompt.count, shareable: shareable, limit: limit,
                                reuse: reuse, audit: audit, offersChat: serviceChat != nil) else {
                throw EngineError("Invalid scale request")
            }
        }
        #endif
        guard serviceChat == nil || agent == 0 || agent == 1 else {
            throw EngineError("Only a background agent can offer a chat boundary")
        }
        #if OS_PROJECT_LAYER_CHAT
        let serviceChat = serviceChat.map(ProjectOffer.chunk)
        #endif
        return try generateLocked(prompt, scope: scope, agent: agent, shareable: shareable,
                                  limit: limit, reuse: reuse, audit: audit, cancelled: cancelled,
                                  serviceChat: serviceChat, onToken: onToken)
    }

    #if OS_PROJECT_LAYER_CHAT
    // Research-only entry for the empty, synthetic agent-A reader. The same
    // nonrecursive lane remains locked for both the background and chat work.
    package func generateWithLayerChat(_ prompt: [UInt32], scope: String, shareable: Int,
                                       pollEvery: Int = 2,
                                       offer: @escaping (Int, UInt64) -> ProjectChat?,
                                       onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        try enter(scope)
        defer { lane.unlock() }
        #if OS_PROJECT_SCALE
        guard scale == nil else { throw EngineError("Scale reader cannot serve chat") }
        #endif
        guard prompt.count == 8192, shareable == 6144,
              let interval = ProjectLayerSchedule.Interval(rawValue: pollEvery),
              authorization == nil, project == nil, branches.isEmpty else {
            throw EngineError("Layer trial requires an empty synthetic 8K reader")
        }
        return try generateLocked(prompt, scope: scope, agent: 0, shareable: shareable, limit: 64,
                                  reuse: true, audit: true, cancelled: { false },
                                  serviceChat: .layer(interval, offer), onToken: onToken)
    }
    #endif

    private func generateLocked(_ prompt: [UInt32], scope: String, agent: Int, shareable: Int, limit: Int,
                                reuse: Bool, audit: Bool, cancelled: @escaping () -> Bool,
                                serviceChat: ProjectOffer?, paused: UInt64 = 0,
                                onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        func checkpoint() throws {
            if Task.isCancelled || cancelled() { throw CancellationError() }
            try self.authorization?.requireActive(owner: self.owner)
        }
        try checkpoint()
        let spec = try plan(prompt, shareable: shareable)
        guard validSlot(agent), limit > 0, limit <= Int(handle.config.context) - prompt.count
        else { throw EngineError("Invalid project slot or output allowance") }
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let matched = reuse && spec.authorized > 0
            ? osc_project_match(project?.value, scope, prompt, prompt.count, spec.authorized, UInt32(spec.width))
            : 0
        let creating = reuse && project == nil && spec.authorized > 0
        let work = paused > 0 ? OSC_KV_CHAT : (creating ? OSC_KV_CREATE : OSC_KV_RUN)
        let reserved = try admit(work, count: prompt.count, limit: limit,
                                 shared: creating ? spec.authorized : matched,
                                 candidate: creating ? spec.authorized : 0, paused: paused)
        var mapping = matched > 0 ? project : nil
        var shared = matched
        var lastService = matched

        // Hold the public lock throughout. Admission is possible only after
        // the preceding chunk is evaluated and its prepared cache finalized.
        // A chat has its own cache in slot 2 and cannot yield recursively.
        func boundary(_ completed: Int) throws {
            #if OS_PROJECT_LAYER_CHAT
            guard case .chunk(let serviceChat) = serviceChat else { return }
            #else
            guard let serviceChat else { return }
            #endif
            try checkpoint()
            guard let chat = serviceChat(completed) else { return }
            guard owner.utf8.elementsEqual(chat.scope.utf8) else {
                chat.completion(.failure(EngineError("Unauthorized chat scope")))
                return
            }
            let stopped = Task.isCancelled || chat.cancelled()
            guard osc_project_admit_chat(handle.value, owner, chat.scope, prompt.count, spec.width,
                                         completed, &lastService, chat.prompt.count, chat.limit, stopped),
                  chat.prompt.allSatisfy({ $0 < handle.config.vocab }) else {
                if stopped { chat.completion(.failure(CancellationError())) }
                else { chat.completion(.failure(EngineError("Chat is outside the short request budget"))) }
                return
            }
            MLX.Stream.gpu.synchronize()
            do {
                let usage = try autoreleasepool {
                    try generateLocked(chat.prompt, scope: chat.scope, agent: 2, shareable: 0,
                                       limit: chat.limit, reuse: false, audit: chat.audit,
                                       cancelled: chat.cancelled, serviceChat: nil, paused: reserved,
                                       onToken: chat.onToken)
                }
                chat.completion(.success(usage))
            } catch {
                chat.completion(.failure(error))
                // A cancelled private turn cannot abort an unrelated agent.
                // A failed device or invalid model state must stop both.
                if case ProjectAccessError.deferForMemory = error { return }
                if !(error is CancellationError) { throw error }
            }
            try checkpoint()
        }

        #if OS_PROJECT_LAYER_CHAT
        func layerBoundary(_ part: ProjectTail, interval: ProjectLayerSchedule.Interval,
                           offer: (Int, UInt64) -> ProjectChat?) throws {
            guard creating, agent == 0, shared == 0, paused == 0, spec.width == 2048,
                  spec.authorized == 6144, part.capacity == 2048, part.layers.count == 40 else {
                throw EngineError("Unexpected layer trial layout")
            }
            // The ordinary forward and cache preparation have both returned.
            // Evaluate only new outputs of this same lazy graph. Each group
            // ends with the packed K/V writes of the next transformer block.
            let request = try ProjectLayerSchedule.firstReady(interval: interval, evaluate: { range in
                try checkpoint()
                var planes = [MLXArray]()
                for layer in part.layers[range] {
                    let rows = layer.innerState()
                    guard layer.offset == 2048, rows.count == 6 else {
                        throw EngineError("Unexpected layer cache")
                    }
                    planes.append(contentsOf: rows)
                }
                eval(planes)
                MLX.Stream.gpu.synchronize()
                try checkpoint()
            }, offer: { offer($0, reserved) })
            guard let chat = request else { throw EngineError("Missed first chunk layer window") }
            let stopped = Task.isCancelled || chat.cancelled()
            guard ProjectLayerSchedule.admits(owner: owner, scope: chat.scope, tokens: chat.prompt.count,
                                               limit: chat.limit, paused: reserved, cancelled: stopped),
                  chat.audit, chat.prompt.allSatisfy({ $0 < handle.config.vocab }) else {
                if stopped { chat.completion(.failure(CancellationError())) }
                else { chat.completion(.failure(EngineError("Invalid layer chat request"))) }
                try checkpoint()
                return
            }
            // No complete chunk exists yet. Charge the full outstanding
            // reservation to OSC_KV_CHAT and keep this candidate unpublished.
            do {
                let usage = try autoreleasepool {
                    try generateLocked(chat.prompt, scope: chat.scope, agent: 2, shareable: 0,
                                       limit: chat.limit, reuse: false, audit: true,
                                       cancelled: chat.cancelled, serviceChat: nil, paused: reserved,
                                       onToken: chat.onToken)
                }
                MLX.Stream.gpu.synchronize()
                chat.completion(.success(usage))
            } catch {
                MLX.Stream.gpu.synchronize()
                chat.completion(.failure(error))
                if case ProjectAccessError.deferForMemory = error { return }
                if !(error is CancellationError) { throw error }
            }
            try checkpoint()
        }
        #endif

        // Build a candidate in complete chunks with one temporary chunk of
        // writable rows. Never publish private data or replace a live prefix
        // in response to a diverging prompt.
        if creating {
            let p = try ProjectMapping(owner: handle, scope: scope, ids: Array(prompt.prefix(spec.authorized)),
                                       width: spec.width)
            for range in spec.ranges where range.upperBound <= spec.authorized {
                try checkpoint()
                try autoreleasepool {
                    let part = try ProjectTail(project: shared == 0 ? nil : p, shared: shared, rows: range.count)
                    withPreparedCache(part.layers, lengths: input.text.sequenceLengths) {
                        _ = model(input.text[.newAxis, range], cache: part.layers, state: nil)
                    }
                    #if OS_PROJECT_LAYER_CHAT
                    if range.lowerBound == 0, case .layer(let interval, let offer) = serviceChat {
                        try layerBoundary(part, interval: interval, offer: offer)
                    }
                    #endif
                    let tensors = try part.evaluated(range.upperBound)
                    let buffers = try part.buffers(tensors)
                    let ok = withExtendedLifetime(tensors) {
                        osc_project_append(p.value, scope, buffers, buffers.count, UInt32(part.capacity))
                    }
                    guard ok else { throw EngineError() }
                }
                Memory.clearCache()
                shared = range.upperBound
                try boundary(shared)
            }
            guard shared == spec.authorized else { throw EngineError("Incomplete project read") }
            try p.seal(completed: shared)
            mapping = p
        }
        try checkpoint()
        let tail = try ProjectTail(project: mapping, shared: shared, rows: prompt.count + limit - shared,
                                   ordinary: prompt.count <= prefill.resolvedStepSize())
        let rem: LMInput.Text
        if spec.width == 0 {
            // Original short-turn arithmetic, with private rows and no prefix lookup.
            guard case .tokens(let final) = try model.prepare(
                input, cache: tail.layers, state: nil, prefill: prefill)
            else { throw EngineError("Expected Qwen3 short prompt tokens") }
            rem = final
        } else {
            for range in spec.ranges where range.lowerBound >= shared {
                try checkpoint()
                autoreleasepool {
                    withPreparedCache(tail.layers, lengths: input.text.sequenceLengths) {
                        _ = model(input.text[.newAxis, range], cache: tail.layers, state: nil)
                        eval(tail.layers)
                    }
                }
                Memory.clearCache()
                try boundary(range.upperBound)
            }
            rem = input.text[spec.consumed...]
        }
        try checkpoint()
        let output = withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
            model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
        }
        let prediction = argMax(output.logits[0, -1], axis: -1)
        eval(prediction)
        let first = prediction.item(UInt32.self)
        let tensors = try tail.evaluated(prompt.count)
        let buffers = try tail.buffers(tensors)
        try checkpoint()
        var generated: [UInt32] = []
        var stopped: Error?
        let sink = TokenSink { token in
            // Stop scheduling callbacks, then let the native lane drain before
            // surfacing the failure. Never commit a stopped branch.
            do { try checkpoint() }
            catch { stopped = error; return false }
            generated.append(token)
            return onToken(token)
        }
        let ok = withExtendedLifetime((mapping, tensors, sink)) {
            osc_generate_project(handle.value, mapping?.value, scope, spec.authorized,
                                 UInt32(spec.width), UInt32(shared), prompt, prompt.count,
                                 buffers, buffers.count, UInt32(tail.capacity), first, UInt32(limit),
                                 { context, token in
                Unmanaged<TokenSink>.fromOpaque(context!).takeUnretainedValue().push(token)
            }, Unmanaged.passUnretained(sink).toOpaque())
        }
        guard ok else { throw EngineError() }
        if let stopped { throw stopped }
        try checkpoint()
        let branch = ProjectBranch(history: Array(prompt.dropFirst(shared)) + generated, prefixUsed: shared,
                                   capacity: tail.capacity, tensors: tensors)
        let digest = audit ? try branch.digest(mapping) : nil
        try checkpoint()
        if project == nil { project = mapping }
        branches[agent] = branch
        let active = prompt.count + generated.count - 1
        let publicRows = project?.ids.count ?? 0
        let allocated = branches.values.reduce(project?.allocated ?? 0) { $0 + $1.capacity * tokenBytes }
        let privateBytes = branches.values.reduce(0) { $0 + $1.privateRows * tokenBytes }
        return ProjectUsage(reused: matched, processed: prompt.count - matched, width: spec.width,
                            generated: generated.count, prefixUsed: shared, activeTokens: active,
                            activeBytes: active * tokenBytes, sharedTokens: publicRows,
                            sharedBytes: publicRows * tokenBytes, privateTokens: branch.privateRows,
                            agentPrivateBytes: branch.privateRows * tokenBytes, privateBytes: privateBytes,
                            allocatedBytes: allocated, cacheSHA256: digest)
    }
}

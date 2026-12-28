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

#if OS_PROJECT_COMBINED
// Lifetime is one synchronous invocation of the registered first agent.
// Ordinal zero requests layer polling during the first unresolved chunk.
struct CombinedOffer {
    let ordinal: Int
    let offer: (_ layer: Int, _ paused: UInt64) -> ProjectChat?
    let resume: () -> Void
}
private enum ProjectService {
    case chunk((Int) -> ProjectChat?)
    case combined(CombinedOffer)
    #if OS_PROJECT_LIVE
    case live(LivePass, LiveJob)
    #endif
}
#else
private typealias ProjectService = (Int) -> ProjectChat?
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
    private let removal = ProjectRemoval()
    private let lane = NSLock()
    private let prefill = PrefillParameters(stepSize: 2048, chunking: .balanced)
    private var project: ProjectMapping?
    private var branches: [Int: ProjectBranch] = [:]
    #if OS_PROJECT_LIVE
    private var liveInbox: LiveInbox?
    private var liveBudget: ((OscProjectBudgetInput, OscProjectBudget, Bool) -> Void)?
    #endif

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
        model = try await native.promptModel(directory)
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

    private func claimLane(_ scope: String) throws {
        guard owner.utf8.elementsEqual(scope.utf8) else { throw EngineError("Unauthorized project scope") }
        guard lane.try() else { throw EngineError("Project model is busy") }
    }

    private func enter(_ scope: String) throws {
        try claimLane(scope)
        if removal.revoked {
            lane.unlock()
            throw ProjectAccessError.revoked
        }
        #if OS_PROJECT_LIVE
        // Once bound, the old scope-only entry points cannot bypass the
        // per-slot gate. Only the trusted host retains the reader itself.
        if liveInbox != nil {
            lane.unlock()
            throw LiveError.unbound
        }
        #endif
    }

    /// An explicit forget permanently invalidates this reader, including when
    /// deleting the file or its key fails. Retry with the same authenticated
    /// owner and removal target while this scope is still reserved. A completed
    /// removal never touches a newer archive through an old reader.
    package func forget(scope: String, remove: () throws -> Void) throws {
        try claimLane(scope)
        defer { lane.unlock() }
        try removal.forget(revoke: {
            #if OS_PROJECT_LIVE
            liveInbox?.close()
            #endif
            authorization?.revoke()
            branches.removeAll()
            project = nil
        }, remove: remove)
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
        guard (0...2).contains(agent) else { throw EngineError("Invalid project slot") }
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
        let accepted = osc_project_budget(&input, &budget)
        #if OS_PROJECT_LIVE
        liveBudget?(input, budget, accepted)
        #endif
        guard accepted else {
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
        try restoreVerified(prompt, scope: scope, shareable: shareable, from: records, afterSeal: nil)
    }

    #if OS_PROJECT_PROBE
    // A cancellation can arrive while the last incomplete chunk is being
    // cleared or while the allocation is being protected. Test this point
    // deterministically in the standalone probe only.
    func restorePrefix(_ prompt: [UInt32], scope: String, shareable: Int,
                       from records: any ProjectRecords, afterSeal: @escaping () -> Void) throws -> Int {
        try restoreVerified(prompt, scope: scope, shareable: shareable, from: records, afterSeal: afterSeal)
    }
    #endif

    private func restoreVerified(_ prompt: [UInt32], scope: String, shareable: Int,
                                 from records: any ProjectRecords, afterSeal: (() -> Void)?) throws -> Int {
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
            afterSeal?()
            // Recheck the owner, model and cancellation after sealing. If this
            // throws, the unpublished mapping is discarded and retry is safe.
            try authorization.requireActive(owner: owner)
            project = p
        }
        return complete
    }

    /// A token callback returning false accepts the emitted prefix as a successful
    /// early stop. To roll back, cancel the task or latch the cancellation flag
    /// through the post-decode check. This applies to chat tickets as well.
    package func generate(_ prompt: [UInt32], scope: String, agent: Int, shareable: Int, limit: Int,
                          reuse: Bool = true, audit: Bool = false, cancelled: @escaping () -> Bool = { false },
                          serviceChat: ((Int) -> ProjectChat?)? = nil,
                          onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        try enter(scope)
        defer { lane.unlock() }
        guard serviceChat == nil || agent == 0 || agent == 1 else {
            throw EngineError("Only a background agent can offer a chat boundary")
        }
        #if OS_PROJECT_COMBINED
        let serviceChat = serviceChat.map(ProjectService.chunk)
        #endif
        return try generateLocked(prompt, scope: scope, agent: agent, shareable: shareable,
                                  limit: limit, reuse: reuse, audit: audit, cancelled: cancelled,
                                  serviceChat: serviceChat, onToken: onToken)
    }

    #if OS_PROJECT_COMBINED
    func generateCombined(_ prompt: [UInt32], scope: String, share: Bool, job: CombinedOffer,
                          cancelled: @escaping () -> Bool, onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        try enter(scope)
        defer { lane.unlock() }
        guard authorization != nil, project == nil, branches.isEmpty, cacheBudget == 2560 << 20,
              [8192, 32704].contains(prompt.count), [0, 8, 20].contains(job.ordinal) else {
            throw EngineError("Expected an authorized empty combined reader")
        }
        let cap = prompt.count == 8192 ? 6144 : 30660
        return try generateLocked(prompt, scope: scope, agent: 0, shareable: share ? cap : 0,
                                  limit: 64, reuse: share, audit: true, cancelled: cancelled,
                                  serviceChat: .combined(job), onToken: onToken)
    }
    #endif

    #if OS_PROJECT_LIVE
    // One-shot binding. The owner has independently authorized the exact
    // public data. An agent or chat sender never receives the reader.
    func connectLive(scope: String, principals: [String], publicIDs: [UInt32]) throws -> LiveInbox {
        try enter(scope)
        defer { lane.unlock() }
        guard let authorization, project == nil, branches.isEmpty,
              let inbox = LiveInbox(scope: owner, principals: principals, publicIDs: publicIDs,
                                    vocab: handle.config.vocab, context: Int(handle.config.context))
        else { throw LiveError.unbound }
        try authorization.requireActive(owner: owner)
        liveInbox = inbox
        return inbox
    }

    func auditLive(scope: String, inbox: LiveInbox) throws -> [Int: (Int, String)] {
        try claimLane(scope)
        defer { lane.unlock() }
        guard !removal.revoked, liveInbox === inbox, let authorization else { throw LiveError.unbound }
        try authorization.requireActive(owner: owner)
        let state = try branches.mapValues { ($0.prefixUsed + $0.privateRows, try $0.digest(project)) }
        try authorization.requireActive(owner: owner)
        return state
    }

    func runLive(scope: String, job: LiveJob, observe: @escaping LivePass.Observer = { _, _ in }) throws -> LivePass {
        try claimLane(scope)
        defer { lane.unlock() }
        guard !removal.revoked, let inbox = liveInbox, inbox.begin(job) else { throw LiveError.unbound }
        let pass = LivePass(inbox: inbox, observe: observe)
        try executeLive(pass, job: job, paused: 0)
        return pass
    }

    #if OS_PROJECT_DYNAMIC
    func runDynamic(scope: String, job: LiveJob, observe: @escaping LivePass.Observer = { _, _ in }) throws -> LivePass {
        try claimLane(scope)
        defer { lane.unlock() }
        guard !removal.revoked, let inbox = liveInbox, inbox.begin(job) else { throw LiveError.unbound }
        guard job.slot != 2, (1...256).contains(job.limit) else {
            inbox.release(job, fallback: .failed)
            throw LiveError.boundary
        }
        let pass = LivePass(inbox: inbox, observe: observe)
        pass.dynamicTrace = DynamicTrace()
        try executeLive(pass, job: job, paused: 0)
        return pass
    }
    #endif

    private func executeLive(_ pass: LivePass, job: LiveJob, paused: UInt64) throws {
        let prior = liveBudget
        var fallback = LiveStatus.failed
        defer {
            liveBudget = prior
            pass.inbox.release(job, fallback: fallback)
            pass.returns[job.slot] = DispatchTime.now().uptimeNanoseconds
        }
        liveBudget = { pass.record(job.slot, input: $0, budget: $1, accepted: $2) }
        do {
            let result = try generateLocked(job.prompt, scope: owner, agent: job.slot, shareable: job.shareable,
                                            limit: job.limit, reuse: job.shareable > 0, audit: true,
                                            cancelled: { !pass.inbox.running(job) },
                                            serviceChat: .live(pass, job), paused: paused) { id in
                guard let ordinal = pass.inbox.deliver(job, id) else { return false }
                // Receipt and callback are distinct. Never call client code
                // under the authorization mutex or while publishing state.
                do { try pass.observe(job, .token(ordinal)) }
                catch { pass.inbox.consumerFailed(job); return false }
                return pass.inbox.running(job) && !job.stops.contains(id)
            }
            pass.results[job.slot] = result
        } catch ProjectAccessError.deferForMemory {
            fallback = .deferred
        } catch is CancellationError where !Task.isCancelled && !pass.inbox.running(job) {
            // External cancellation, revoked grant or failed consumer. Only
            // this job lost its publication right. Real device/lease errors
            // still abort the lane rather than continuing with untrusted KV.
        }
    }
    #endif

    private func generateLocked(_ prompt: [UInt32], scope: String, agent: Int, shareable: Int, limit: Int,
                                reuse: Bool, audit: Bool, cancelled: @escaping () -> Bool,
                                serviceChat: ProjectService?, paused: UInt64 = 0,
                                onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        func checkpoint() throws {
            if Task.isCancelled || cancelled() { throw CancellationError() }
            try self.authorization?.requireActive(owner: self.owner)
        }
        try checkpoint()
        let spec = try plan(prompt, shareable: shareable)
        guard (0...2).contains(agent), limit > 0, limit <= Int(handle.config.context) - prompt.count
        else { throw EngineError("Invalid project slot or output allowance") }
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let matched = reuse && spec.authorized > 0
            ? osc_project_match(project?.value, scope, prompt, prompt.count, spec.authorized, UInt32(spec.width))
            : 0
        let creating = reuse && project == nil && spec.authorized > 0
        // A short, private foreground turn can spend its reserved space
        // whether it arrived directly or interrupted an agent. A long or
        // project-sharing request in the same slot still leaves that reserve.
        let foreground = agent == 2 && shareable == 0 && prompt.count <= 2048 && limit <= 256
        let work = foreground ? OSC_KV_CHAT : (creating ? OSC_KV_CREATE : OSC_KV_RUN)
        let reserved = try admit(work, count: prompt.count, limit: limit,
                                 shared: creating ? spec.authorized : matched,
                                 candidate: creating ? spec.authorized : 0, paused: paused)
        var mapping = matched > 0 ? project : nil
        var shared = matched
        var lastService = matched

        #if OS_PROJECT_LIVE
        if case .live(let pass, let job) = serviceChat, agent != 2 {
            guard spec.authorized == job.shareable, creating || matched == job.shareable,
                  pass.inbox.open(job, matched: matched, step: spec.width, reserved: reserved)
            else { throw CancellationError() }
            #if OS_PROJECT_DYNAMIC
            if pass.dynamicTrace != nil { try pass.inbox.requirePromptPoll(job) }
            #endif
        }
        func liveOpportunity(_ pass: LivePass, _ job: LiveJob, end: Int, layer: Int) throws {
            try checkpoint()
            let (event, ticket) = try pass.inbox.poll(job, rows: end, layer: layer)
            pass.polls.append(event)
            try pass.observe(job, .polled(event))
            if let ticket {
                guard ticket.slot == 2, ticket.shareable == 0, paused == 0 else { throw LiveError.boundary }
                try autoreleasepool { try executeLive(pass, job: ticket, paused: reserved) }
                MLX.Stream.gpu.synchronize()
                pass.resume = DispatchTime.now().uptimeNanoseconds
            }
            try checkpoint()
        }
        func liveLayers(_ part: ProjectTail, end: Int, pass: LivePass, job: LiveJob) throws {
            guard part.layers.count == 40 else { throw LiveError.boundary }
            for layer in 1...39 {
                if !pass.inbox.polling(job) { break }
                try checkpoint()
                var planes = [MLXArray]()
                for cache in part.layers[(layer == 1 ? 0 : layer)...layer] {
                    let state = cache.innerState()
                    guard state.count == 6, cache.offset == end else { throw LiveError.boundary }
                    planes.append(contentsOf: state)
                }
                eval(planes)
                MLX.Stream.gpu.synchronize()
                try liveOpportunity(pass, job, end: end, layer: layer)
            }
        }
        #endif

        // Hold the public lock throughout. Admission is possible only after
        // the preceding chunk is evaluated and its prepared cache finalized.
        // A chat has its own cache in slot 2 and cannot yield recursively.
        func boundary(_ completed: Int) throws {
            #if OS_PROJECT_COMBINED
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

        #if OS_PROJECT_COMBINED
        // Never reenter native decode from an active callback. At both safe
        // points the first agent's reservation is live but unpublished.
        func serve(_ chat: ProjectChat, job: CombinedOffer) throws {
            try checkpoint()
            guard agent == 0, paused == 0, reserved > 0, project == nil, branches.isEmpty,
                  owner.utf8.elementsEqual(chat.scope.utf8), chat.audit, chat.limit == 64,
                  chat.prompt.count == (prompt.count == 8192 ? 128 : 160) || chat.prompt.count == 1024,
                  chat.prompt.allSatisfy({ $0 < handle.config.vocab }) else {
                throw EngineError("Unauthorized combined ticket")
            }
            guard !chat.cancelled() else { throw CancellationError() }
            do {
                let result = try autoreleasepool {
                    try generateLocked(chat.prompt, scope: chat.scope, agent: 2, shareable: 0, limit: 64,
                                       reuse: false, audit: true, cancelled: chat.cancelled, serviceChat: nil,
                                       paused: reserved, onToken: chat.onToken)
                }
                MLX.Stream.gpu.synchronize()
                guard project == nil, branches.count == 1, branches[2] != nil,
                      result.prefixUsed == 0, result.reused == 0, result.sharedTokens == 0 else {
                    throw EngineError("Unexpected paused allocation")
                }
                chat.completion(.success(result))
            } catch {
                MLX.Stream.gpu.synchronize()
                chat.completion(.failure(error))
                throw error
            }
            try checkpoint()
            job.resume()
        }

        func pollLayers(_ part: ProjectTail, job: CombinedOffer) throws {
            guard job.ordinal == 0, shared == 0, part.layers.count == 40,
                  spec.width == (prompt.count == 8192 ? 2048 : 2044) else {
                throw EngineError("Unexpected layer layout")
            }
            // Incoming K/V at zero-based block L depend on L completed
            // blocks. Force each plane once, then synchronize before the poll.
            for layer in 1...39 {
                try checkpoint()
                var planes = [MLXArray]()
                for cache in part.layers[(layer == 1 ? 0 : layer)...layer] {
                    let state = cache.innerState()
                    guard state.count == 6, cache.offset == spec.width else {
                        throw EngineError("Unexpected combined row count")
                    }
                    planes.append(contentsOf: state)
                }
                eval(planes)
                MLX.Stream.gpu.synchronize()
                try checkpoint()
                if let chat = job.offer(layer, reserved) {
                    try serve(chat, job: job)
                    return
                }
            }
            throw EngineError("Arrival missed the first prefill chunk")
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
                    #if OS_PROJECT_COMBINED
                    if range.lowerBound == 0, case .combined(let job) = serviceChat, job.ordinal == 0 {
                        try pollLayers(part, job: job)
                    }
                    #endif
                    #if OS_PROJECT_LIVE
                    if case .live(let pass, let job) = serviceChat, pass.inbox.polling(job) {
                        try liveLayers(part, end: range.upperBound, pass: pass, job: job)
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
                #if OS_PROJECT_LIVE
                if case .live(let pass, let job) = serviceChat, pass.inbox.polling(job) {
                    try autoreleasepool {
                        withPreparedCache(tail.layers, lengths: input.text.sequenceLengths) {
                            _ = model(input.text[.newAxis, range], cache: tail.layers, state: nil)
                        }
                        try liveLayers(tail, end: range.upperBound, pass: pass, job: job)
                        eval(tail.layers)
                    }
                    Memory.clearCache()
                    continue
                }
                #endif
                #if OS_PROJECT_COMBINED
                if range.lowerBound == 0, case .combined(let job) = serviceChat, job.ordinal == 0 {
                    try autoreleasepool {
                        withPreparedCache(tail.layers, lengths: input.text.sequenceLengths) {
                            _ = model(input.text[.newAxis, range], cache: tail.layers, state: nil)
                        }
                        try pollLayers(tail, job: job)
                        eval(tail.layers)
                    }
                    Memory.clearCache()
                    continue
                }
                #endif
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
        #if OS_PROJECT_COMBINED
        var continuing = true
        #endif
        let sink = TokenSink { token in
            // Stop scheduling callbacks, then let the native lane drain before
            // surfacing a failed lease or cancellation. Intentional stops may commit.
            do { try checkpoint() }
            catch { stopped = error; return false }
            generated.append(token)
            #if OS_PROJECT_COMBINED
            continuing = onToken(token)
            return continuing
            #else
            return onToken(token)
            #endif
        }
        #if OS_PROJECT_COMBINED
        let nativeLimit: Int
        if case .combined(let job) = serviceChat, job.ordinal > 0 {
            nativeLimit = job.ordinal
        } else { nativeLimit = limit }
        #else
        let nativeLimit = limit
        #endif
        #if OS_PROJECT_DYNAMIC
        // Serve arrivals during the final block or logits calculation
        // before entering decode. Never issue the private foreground job
        // through this dynamic path, even if the parent is interrupted.
        let ok: Bool
        if case .live(let pass, let job) = serviceChat, let trace = pass.dynamicTrace, agent != 2 {
            if pass.inbox.polling(job) {
                MLX.Stream.gpu.synchronize()
                try liveOpportunity(pass, job, end: prompt.count, layer: 40)
            }
            try checkpoint()
            let bridge = DynamicBridge(sink, request: { ordinal in
                pass.inbox.pendingForDrain(job) && trace.request(ordinal)
            }, drain: { requested, delivered, resume in
                if let stopped { throw stopped }
                try checkpoint()
                try trace.drain(request: requested, delivered: delivered, resumable: resume,
                                count: generated.count, continuing: continuing, limit: limit)
                if pass.inbox.polling(job) {
                    try liveOpportunity(pass, job, end: prompt.count, layer: 0)
                }
                try checkpoint()
                if resume { trace.resumeTime = DispatchTime.now().uptimeNanoseconds }
            })
            #if OS_PROJECT_WARM
            let context = try trace.ring.begin(bridge, accepting: pass.inbox.polling(job))
            defer { trace.ring.finish(context) }
            #else
            let context = Unmanaged.passUnretained(bridge).toOpaque()
            #endif
            ok = withExtendedLifetime((mapping, tensors, bridge)) {
                osc_probe_dynamic_project(handle.value, mapping?.value, scope, spec.authorized,
                                          UInt32(spec.width), UInt32(shared), prompt, prompt.count,
                                          buffers, buffers.count, UInt32(tail.capacity), first, UInt32(limit),
                                          { context, token in
                    Unmanaged<DynamicBridge>.fromOpaque(context!).takeUnretainedValue().sink.push(token)
                }, context, { context, ordinal in
                    Unmanaged<DynamicBridge>.fromOpaque(context!).takeUnretainedValue().request(Int(ordinal))
                }, { context, requested, delivered, resume in
                    Unmanaged<DynamicBridge>.fromOpaque(context!).takeUnretainedValue().after(
                        Int(requested), Int(delivered), resume)
                })
            }
            trace.completed = DispatchTime.now().uptimeNanoseconds
            if let failure = bridge.error { throw failure }
        } else {
            ok = withExtendedLifetime((mapping, tensors, sink)) {
                osc_generate_project(handle.value, mapping?.value, scope, spec.authorized,
                                     UInt32(spec.width), UInt32(shared), prompt, prompt.count,
                                     buffers, buffers.count, UInt32(tail.capacity), first, UInt32(nativeLimit),
                                     { context, token in
                    Unmanaged<TokenSink>.fromOpaque(context!).takeUnretainedValue().push(token)
                }, Unmanaged.passUnretained(sink).toOpaque())
            }
        }
        #else
        let ok = withExtendedLifetime((mapping, tensors, sink)) {
            osc_generate_project(handle.value, mapping?.value, scope, spec.authorized,
                                 UInt32(spec.width), UInt32(shared), prompt, prompt.count,
                                 buffers, buffers.count, UInt32(tail.capacity), first, UInt32(nativeLimit),
                                 { context, token in
                Unmanaged<TokenSink>.fromOpaque(context!).takeUnretainedValue().push(token)
            }, Unmanaged.passUnretained(sink).toOpaque())
        }
        #endif
        guard ok else { throw EngineError() }
        if let stopped { throw stopped }
        try checkpoint()
        #if OS_PROJECT_COMBINED
        if case .combined(let job) = serviceChat, job.ordinal > 0 {
            // The first native call has drained *and* returned. No work past
            // the requested token has been issued, and no callback is active.
            guard continuing, generated.count == job.ordinal, let anchor = generated.last,
                  let chat = job.offer(0, reserved) else { throw EngineError("Missed decode arrival") }
            try serve(chat, job: job)
            let resumed = withExtendedLifetime((mapping, tensors, sink)) {
                osc_probe_resume_project(handle.value, mapping?.value, scope, spec.authorized,
                                         UInt32(spec.width), UInt32(shared), prompt, prompt.count,
                                         buffers, buffers.count, UInt32(tail.capacity), anchor, UInt32(limit),
                                         { context, token in
                    Unmanaged<TokenSink>.fromOpaque(context!).takeUnretainedValue().push(token)
                }, Unmanaged.passUnretained(sink).toOpaque(), UInt32(job.ordinal))
            }
            guard resumed else { throw EngineError() }
            if let stopped { throw stopped }
            try checkpoint()
            guard generated.count > job.ordinal else { throw EngineError("No decode continuation") }
        }
        #endif
        #if OS_PROJECT_LIVE
        if case .live(let pass, let job) = serviceChat, pass.inbox.polling(job) {
            // Covers a ticket submitted during native generation. The ring
            // has drained and returned. Later submissions defer immediately.
            try liveOpportunity(pass, job, end: prompt.count, layer: 0)
        }
        #endif
        let branch = ProjectBranch(history: Array(prompt.dropFirst(shared)) + generated, prefixUsed: shared,
                                   capacity: tail.capacity, tensors: tensors)
        let digest = audit ? try branch.digest(mapping) : nil
        try checkpoint()
        #if OS_PROJECT_LIVE
        if case .live(let pass, let job) = serviceChat {
            pass.gates[agent] = DispatchTime.now().uptimeNanoseconds
            try pass.observe(job, .beforePublication)
            try authorization?.requireActive(owner: owner)
            let displaced = branches[agent]
            try withExtendedLifetime(displaced) {
                try pass.inbox.publish(job) {
                    if project == nil { project = mapping }
                    branches[agent] = branch
                }
            }
        } else {
            if project == nil { project = mapping }
            branches[agent] = branch
        }
        #else
        if project == nil { project = mapping }
        branches[agent] = branch
        #endif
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

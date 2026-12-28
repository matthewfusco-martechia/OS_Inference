// Appended to the pinned combined contract. Synthetic, unbound, serial owner.
private let previousChat = /* FORCED CONTROL */

private final class ContinuationGrant: RetainedAuthorization {
    let lease: CheckpointLease
    let inputs: [Fixture]
    let ordinal: Int
    let prior, next: BackgroundBatch
    var completed = false, released = false, consent = false
    private(set) var approvals = 0
    init(_ lease: CheckpointLease, _ inputs: [Fixture], _ ordinal: Int) throws {
        self.lease = lease
        self.inputs = inputs
        self.ordinal = ordinal
        prior = try BackgroundBatch(grant: 1, batch: 1, a: 1, b: 2)
        next = try BackgroundBatch(grant: 1, batch: 2, a: 3, b: 4)
    }
    var scope: String { lease.scope }
    var directory: URL { lease.directory }
    var shards: [ProjectSource] { lease.shards }
    func validate() throws { try lease.validate() }
    func archiveBinding() throws -> Data { try lease.archiveBinding() }
    func revoke() { lease.revoke() }
    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool {
        try validate()
        approvals += 1
        return completed && !released && batch == prior && hasPrefix
    }
    func allowNext(_ prior: BackgroundBatch, next: BackgroundBatch, ordinal: Int,
                   prompt: [UInt32], oldDigest: String) throws -> Bool {
        try validate()
        return released && consent && self.prior == prior && self.next == next &&
            ordinal == self.ordinal && prompt == inputs[0].prompt && oldDigest == previousChat.cache
    }
    func allowReplacement(_ next: BackgroundBatch, prompt: [UInt32]) throws -> Bool {
        try validate()
        return consent && released && self.next == next && prompt == inputs[2].prompt
    }
}

private final class ContinuationTrial {
    let profile, foreign: String
    let reader: ProjectReader
    let grant: ContinuationGrant
    var scope: String { grant.scope }
    var inputs: [Fixture] { grant.inputs }
    var cancelChat: Bool { profile == "cancel-chat" }
    var cancelAgent: Bool { profile == "cancel-agent" }
    private var mapping: UInt64 = 0
    private var tails = [Int: UInt64]()
    private var live = [Int: ProjectUsage]()
    private var events = [CombinedRecord]()
    private var audits = [String: [String: [String: Any]]]()
    private var held = [String: UInt64]()
    private var clock: UInt64 = 0, end: UInt64 = 0
    private var denials = 0, offers = 0, completions = 0, resumes = 0
    private var dispatch: UInt64 = 0, resume: UInt64?
    private var paused: UInt64 = 0
    private var layer = -1
    private var privateBytes: UInt64 { tails.values.reduce(0,+) }
    init(_ profile: String, _ foreign: String, _ reader: ProjectReader, _ grant: ContinuationGrant) {
        self.profile = profile
        self.foreign = foreign
        self.reader = reader
        self.grant = grant
    }

    private func snapshot(_ name: String) throws {
        let state = try reader.retainedInventory(scope: scope)
        guard state.rows == (mapping == 0 ? 0 : 6144), state.held == privateBytes + mapping else {
            throw EngineError("Unexpected mapping or held KV")
        }
        held[name] = state.held
        audits[name] = try audit(reader, lease: grant.lease, committed: live)
    }

    // Record the child before its interrupted parent, then emit in start order.
    private func record(_ t: Turn, cancelledAt count: Int? = nil) throws -> CombinedRecord {
        let slot = t.fixture.slot
        let ref = t.forced ? previousChat : naturalReplies[slot]
        guard !t.invalid, let result = t.result, let first = t.first, let last = t.last,
              let visible = t.visible, t.tokenTimes.count == t.ids.count, t.fixture.pin == ref.prompt else {
            throw EngineError("Incomplete token record")
        }
        var row: CombinedRecord = [
            "case": ref.name, "slot": slot, "ids": t.ids, "prompt_sha256": t.fixture.pin,
            "forced": t.forced, "admission": t.plan.fields, "start_ns": t.start, "begin_ns": t.begin,
            "first_ns": first, "visible_ns": visible, "last_ns": last, "end_ns": t.end,
            "token_times_ns": t.tokenTimes, "peak_mlx_bytes": t.peak,
        ]
        if let count {
            guard case .failure(let error) = result, error is CancellationError,
                  t.ids == Array(ref.ids.prefix(count)) else { throw EngineError("Wrong partial stream") }
            row["status"] = "cancelled"
            for k in ["active_tokens","cache_sha256","reused","prefix_used","shared_tokens",
                      "processed","private_bytes","allocated_bytes"] { row[k] = NSNull() }
        } else {
            let u = try t.validate()
            mapping += t.plan.budget.candidate_bytes
            tails[slot] = t.plan.budget.tail_bytes
            live[slot] = u
            guard let hash = u.cacheSHA256, hash == ref.cache, u.activeTokens == ref.active,
                  t.ids == ref.ids, u.sharedTokens == (mapping == 0 ? 0 : 6144),
                  u.sharedBytes == u.sharedTokens * rowBytes, u.prefixUsed == t.fixture.cap,
                  u.reused == (slot == 1 ? 6144 : 0), UInt64(u.allocatedBytes) == mapping + privateBytes,
                  u.privateBytes == live.values.reduce(0, { $0 + $1.agentPrivateBytes }) else {
                throw EngineError("Changed original answer or retained state")
            }
            row["status"] = "committed"
            row["active_tokens"] = u.activeTokens
            row["cache_sha256"] = hash
            row["reused"] = u.reused
            row["prefix_used"] = u.prefixUsed
            row["shared_tokens"] = u.sharedTokens
            row["processed"] = u.processed
            row["private_bytes"] = u.privateBytes
            row["allocated_bytes"] = u.allocatedBytes
        }
        end = max(t.end, end)
        return row
    }

    private func ordinary(_ slot: Int) throws {
        let f = inputs[slot]
        let plan = try Reservation(f, share: slot != 2, prefix: mapping, tails: privateBytes)
        let t = Turn(f, plan, forced: slot == 2, reuse: slot != 2)
        try t.run(reader, scope)
        if events.isEmpty { clock = t.start }
        let row = try record(t)
        events.append(row)
    }

    private func deny(_ permit: RetainedPermit, _ batch: BackgroundBatch, other: Bool = false) throws {
        let job = CombinedOffer(ordinal: grant.ordinal, offer: { [self] _,_ in denials += 1; return nil },
                                resume: { [self] in denials += 1 })
        do {
            _ = try reader.generateRetained(inputs[0].prompt, scope: other ? foreign : scope,
                    permit: permit, next: batch, job: job, cancelled: { [self] in denials += 1; return true },
                    onToken: { [self] _ in denials += 1; return false })
            throw EngineError("Unexpected authorization")
        } catch ProjectAccessError.mismatched where !other {
        } catch let e as EngineError where other && e.description == "Unauthorized project scope" {}
        guard denials == 0 else { throw EngineError("Callback during denial") }
    }

    private func interrupted(_ permit: RetainedPermit) throws {
        let plan = try Reservation(inputs[0], share: true, tails: privateBytes)
        let nested = try Reservation(inputs[2], tails: privateBytes, paused: plan.budget.extra_bytes)
        let a = Turn(inputs[0], plan, reuse: true), chat = Turn(inputs[2], nested)
        a.ordinal = grant.ordinal
        chat.nested = true
        let job = CombinedOffer(ordinal: grant.ordinal, offer: { [self] block, reservation in
            offers += 1
            guard offers == 1, block == (grant.ordinal == 0 ? 1 : 0),
                  a.ids.count == grant.ordinal, reservation == plan.budget.extra_bytes else {
                a.invalid = true
                return nil
            }
            dispatch = now()
            paused = reservation
            layer = block
            chat.start = dispatch
            return ProjectChat(scope: scope, prompt: inputs[2].prompt, limit: 64, audit: true,
                cancelled: { [self] in chat.cancelled() || (cancelChat && chat.ids.count >= 4) },
                onToken: { [self] id in
                    let more = chat.token(id, reader: reader)
                    return more && !(cancelChat && chat.ids.count >= 4)
                }, completion: { [self] result in
                    completions += 1
                    chat.finish(result)
                })
        }, resume: { [self] in resumes += 1; resume = now() })
        a.start = now()
        do {
            let state = try reader.generateRetained(inputs[0].prompt, scope: scope, permit: permit,
                next: grant.next, job: job, cancelled: { [self] in
                    a.cancelled() || (cancelAgent && completions == 1)
                }, onToken: { [self] id in a.token(id, reader: reader) })
            a.finish(.success(state))
        } catch is CancellationError where cancelAgent {
            a.finish(.failure(CancellationError()))
        }
        guard offers == 1, completions == 1, resumes == (cancelAgent ? 0 : 1),
              chat.end <= a.end, dispatch > a.start else { throw EngineError("Incomplete interruption") }
        let child = try record(chat, cancelledAt: cancelChat ? 4 : nil)
        let parent = try record(a, cancelledAt: cancelAgent ? 8 : nil)
        if let resume {
            guard chat.end <= resume, resume < a.tokenTimes[grant.ordinal] else {
                throw EngineError("Overlapping continuation")
            }
        }
        if grant.ordinal > 0 {
            guard a.tokenTimes[grant.ordinal-1] <= dispatch else { throw EngineError("Premature offer") }
        }
        events.append(parent)
        events.append(child)
    }

    func execute() throws -> CombinedRecord {
        try ordinary(0)
        try ordinary(1)
        try ordinary(2)
        try snapshot("before")
        grant.completed = true
        let ticket = try reader.prepareRelease(scope: scope, batch: grant.prior)
        let release = now()
        try reader.releaseBackground(scope: scope, batch: grant.prior, ticket: ticket)
        grant.released = true
        mapping = 0
        for slot in 0...1 { tails[slot] = nil; live[slot] = nil }
        MLX.Stream.gpu.synchronize()
        Memory.clearCache()
        let released = now()
        try snapshot("retained")
        let permit = try reader.retainedPermit(scope: scope)
        grant.consent = true
        try deny(permit, grant.next, other: true)
        try deny(permit, grant.prior)
        grant.consent = false
        try deny(permit, grant.next)
        try snapshot("after_denials")
        grant.consent = true
        try interrupted(permit)
        try deny(permit, grant.next)
        try snapshot("after_interrupt")
        if !cancelAgent { try ordinary(1) }
        try snapshot("final")
        try grant.validate()
        guard grant.approvals == 1 else { throw EngineError("Extra approval") }
        let checks: CombinedRecord = [
            "foreign_denied": true, "stale_denied": true, "owner_refused": true, "replay_denied": true,
            "denial_callbacks": denials, "approvals": grant.approvals,
            "offers": offers, "completions": completions,
        ]
        let interrupt: CombinedRecord = [
            "layer": layer, "ordinal": grant.ordinal, "offer_ns": dispatch,
            "paused_bytes": paused, "resume_ns": resume as Any,
        ]
        return [
            "schema": 1, "mode": "retained-chat", "profile": profile, "n": 8192,
            "owner_denied": true, "clock_ns": clock, "release_ns": release, "released_ns": released,
            "end_ns": end, "audited_ns": now(), "turns": events, "checks": checks,
            "interrupt": interrupt, "audits": audits, "held": held,
        ]
    }
}

func retainedProbe(manifest: String, profile: String, emit: ([String: Any]) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    guard args.count == 5, args[2] == "8192", args[3] == "retained-chat",
          ["layer","decode","cancel-chat","cancel-agent"].contains(args[4]),
          env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
          env["OS_PROJECT_COMBINED_ACK"] == "1", env["OS_RESEARCH_ARCHIVE"] == nil,
          env["OS_PROBE_TIMING_ONLY"] == nil, env["HF_HUB_OFFLINE"] == "1",
          env["TRANSFORMERS_OFFLINE"] == "1", let model = env["OSCILLA_MODEL_DIR"] else {
        throw EngineError("Expected the registered retained 8K experiment")
    }
    let root = URL(fileURLWithPath: args[1]), directory = URL(fileURLWithPath: model)
    let inputs = try Fixture.load(root, manifest: manifest, size: 8192)
    guard inputs.count == 3, naturalReplies.count == 3, previousChat.prompt == inputs[2].pin,
          zip(inputs, naturalReplies).allSatisfy({ $0.0.pin == $0.1.prompt }) else {
        throw EngineError("Unknown controls")
    }
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    guard hex(fingerprint) == modelPin else { throw EngineError("Unexpected checkpoint") }
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let grant = try ContinuationGrant(lease, inputs, args[4] == "layer" ? 0 : 8)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: grant)
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: inputs[2])
    let trial = ContinuationTrial(args[4], foreign.scope, reader, grant)
    let event = try trial.execute()
    try emit(event)
    try withExtendedLifetime(trial) { try acknowledge() }
}

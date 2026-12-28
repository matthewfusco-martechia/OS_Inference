// The stager appends this host to the combined contract to use its exact ACK.
#if OS_PROJECT_COMBINED && OS_PROJECT_BACKGROUND_RELEASE
private struct ExpectedReply {
    let name, prompt, cache: String
    let ids: [UInt32]
    let active: Int
}

private let naturalReplies: [ExpectedReply] = [
    // PINNED STOP CONTROLS
]

// One synthetic host, one serialized transaction. The original lease remains
// authoritative for every file, fingerprint, cancellation and revocation check.
private final class ReleaseGrant: BackgroundReleaseAuthority {
    let lease: CheckpointLease
    init(_ lease: CheckpointLease) { self.lease = lease }
    var scope: String { lease.scope }
    var directory: URL { lease.directory }
    var shards: [ProjectSource] { lease.shards }
    func validate() throws { try lease.validate() }
    func archiveBinding() throws -> Data { try lease.archiveBinding() }
    func revoke() { lease.revoke() }

    private var current: BackgroundBatch?
    private var retired = false
    private(set) var approvals = 0
    var consent = false
    func bind(_ batch: BackgroundBatch) throws {
        try validate()
        guard current == nil, !retired else { throw ProjectAccessError.mismatched }
        current = batch
    }
    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool {
        try validate()
        approvals += 1
        return !retired && consent && hasPrefix && batch == current
    }
    func retire() {
        retired = true
        current = nil
        consent = false
    }
}

private final class ReleaseTrial {
    let reader: ProjectReader
    let grant: ReleaseGrant
    let fixtures: [Fixture]
    var scope: String { grant.scope }
    private var mapping: UInt64 = 0
    private var tails = [Int: UInt64]()
    private var live = [Int: ProjectUsage]()
    private var events = [CombinedRecord]()
    private var audits = [String: [String: [String: Any]]]()
    private var clock: UInt64 = 0
    private var end: UInt64 = 0

    init(_ reader: ProjectReader, _ grant: ReleaseGrant, _ fixtures: [Fixture]) {
        self.reader = reader
        self.grant = grant
        self.fixtures = fixtures
    }

    private func run(_ slot: Int) throws {
        let fixture = fixtures[slot], ref = naturalReplies[slot]
        guard fixture.slot == slot, fixture.pin == ref.prompt,
              slot == 2 || live[slot] == nil,
              slot != 0 || mapping == 0, slot != 1 || mapping != 0 else {
            throw EngineError("Unexpected launch or grant")
        }
        // The old private chat stays charged during its deliberate replacement.
        let plan = try Reservation(fixture, share: slot != 2, prefix: mapping,
                                   tails: tails.values.reduce(0, +))
        let turn = Turn(fixture, plan, forced: false, reuse: slot != 2)
        try turn.run(reader, scope)
        let u = try turn.validate()
        guard let first = turn.first, let visible = turn.visible, let last = turn.last,
              let cache = u.cacheSHA256, turn.ids == ref.ids, cache == ref.cache, u.activeTokens == ref.active,
              u.prefixUsed == fixture.cap, u.reused == (slot == 1 ? 6144 : 0),
              u.sharedTokens == 6144, u.sharedBytes == 6144 * rowBytes else {
            throw EngineError("Natural reply or mapping changed")
        }
        mapping += plan.budget.candidate_bytes
        tails[slot] = plan.budget.tail_bytes
        live[slot] = u
        guard UInt64(u.allocatedBytes) == mapping + tails.values.reduce(0, +),
              u.privateBytes == live.values.reduce(0, { $0 + $1.agentPrivateBytes }) else {
            throw EngineError("Unexpected current KV charges")
        }
        if events.isEmpty { clock = turn.start }
        end = turn.end
        let row: CombinedRecord = [
            "case": ref.name, "slot": slot, "ids": turn.ids, "prompt_sha256": fixture.pin,
            "active_tokens": u.activeTokens, "cache_sha256": cache, "admission": plan.fields,
            "reused": u.reused, "prefix_used": u.prefixUsed, "shared_tokens": u.sharedTokens,
            "processed": u.processed, "private_bytes": u.privateBytes, "allocated_bytes": u.allocatedBytes,
            "start_ns": turn.start, "begin_ns": turn.begin, "first_ns": first, "visible_ns": visible,
            "last_ns": last, "end_ns": turn.end, "token_times_ns": turn.tokenTimes,
            "peak_mlx_bytes": turn.peak,
        ]
        events.append(row)
    }

    private func snapshot(_ name: String) throws {
        audits[name] = try audit(reader, lease: grant.lease, committed: live)
    }

    private func reject(_ ticket: BackgroundRelease, _ batch: BackgroundBatch,
                        approvals: Int) throws {
        do {
            try reader.releaseBackground(scope: scope, batch: batch, ticket: ticket)
            throw EngineError("Unexpected background release")
        } catch ProjectAccessError.mismatched {}
        guard grant.approvals == approvals else { throw EngineError("Wrong rejection stage") }
    }

    // The specialized combined interruption route requires an empty reader.
    // Keep the guard intact. Abort immediately if the route ever enters work.
    private func challenge() throws -> Int {
        var calls = 0
        let job = CombinedOffer(ordinal: 0, offer: { _,_ in calls += 1; return nil },
                                resume: { calls += 1 })
        do {
            _ = try reader.generateCombined(fixtures[0].prompt, scope: scope, share: true, job: job,
                    cancelled: { calls += 1; return true }, onToken: { _ in calls += 1; return false })
            throw EngineError("Expected retained chat to block the empty-reader route")
        } catch let e as EngineError where e.description == "Expected an authorized empty combined reader" {}
        guard calls == 0 else { throw EngineError("Unexpected challenge callback") }
        return calls
    }

    func execute() throws -> CombinedRecord {
        try run(0)
        try run(1)
        try run(2)
        try snapshot("before")
        // The two completed grants are issued once in this process. From this
        // point until release, neither background branch can be overwritten.
        let batch = try BackgroundBatch(grant: 1, batch: 1, a: 1, b: 2)
        try grant.bind(batch)
        let old = try reader.prepareRelease(scope: scope, batch: batch)
        try run(2)
        // A byte-identical private replacement changes only the reader epoch.
        grant.consent = true
        try reject(old, batch, approvals: 0)
        try snapshot("after_stale")
        grant.consent = false
        let ticket = try reader.prepareRelease(scope: scope, batch: batch)
        try reject(ticket, batch, approvals: 1)
        try snapshot("after_refusal")
        grant.consent = true
        let release = now()
        try reader.releaseBackground(scope: scope, batch: batch, ticket: ticket)
        grant.retire()
        live[0] = nil
        live[1] = nil
        tails[0] = nil
        tails[1] = nil
        mapping = 0
        MLX.Stream.gpu.synchronize()
        Memory.clearCache()
        let released = now()
        // ProjectUsage aggregates describe the instant of that commit. The
        // surviving charge comes from the private slot reservation alone.
        guard let charge = tails[2], charge == 512 * UInt64(rowBytes),
              live[2]?.prefixUsed == 0, live[2]?.reused == 0 else {
            throw EngineError("Unexpected retained chat")
        }
        try snapshot("retained")
        try reject(ticket, batch, approvals: 2)
        let callbacks = try challenge()
        try snapshot("after_challenge")
        // Re-reading the same A must actually recreate the original mapping.
        // Its held and final allocations also independently test the ledger.
        try run(0)
        try snapshot("final")
        try grant.validate()
        let checks: CombinedRecord = [
            "stale_denied": true, "owner_refused": true, "replay_denied": true,
            "retained_denied": true, "retained_callbacks": callbacks, "approvals": grant.approvals,
        ]
        return [
            "schema": 1, "mode": "background-release", "n": 8192, "owner_denied": true,
            "clock_ns": clock, "release_ns": release, "released_ns": released, "end_ns": end,
            "audited_ns": now(), "turns": events, "checks": checks, "audits": audits,
            "retained_charge_bytes": charge,
        ]
    }
}

func backgroundProbe(manifest: String, profile: String, emit: ([String: Any]) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    guard args.count == 4, args[2] == "8192", args[3] == "background-release",
          env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
          env["OS_PROJECT_COMBINED_ACK"] == "1", env["OS_RESEARCH_ARCHIVE"] == nil,
          env["OS_PROBE_TIMING_ONLY"] == nil, env["HF_HUB_OFFLINE"] == "1",
          env["TRANSFORMERS_OFFLINE"] == "1", let model = env["OSCILLA_MODEL_DIR"] else {
        throw EngineError("Expected the registered 8K release experiment")
    }
    let root = URL(fileURLWithPath: args[1]), directory = URL(fileURLWithPath: model)
    let inputs = try Fixture.load(root, manifest: manifest, size: 8192)
    guard zip(inputs, naturalReplies).allSatisfy({ $0.0.pin == $0.1.prompt }),
          inputs.count == 3, naturalReplies.count == inputs.count else {
        throw EngineError("Unknown original controls")
    }
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    guard hex(fingerprint) == modelPin else { throw EngineError("Unexpected checkpoint") }
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let grant = ReleaseGrant(lease)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: grant)
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: inputs[2])
    let trial = ReleaseTrial(reader, grant, inputs)
    let event = try trial.execute()
    try emit(event)
    try withExtendedLifetime(trial) { try acknowledge() }
}
#endif

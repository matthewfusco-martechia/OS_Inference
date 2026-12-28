#if OS_PROJECT_COMBINED
import CryptoKit
import Darwin
import Foundation
import MLX

private typealias CombinedRecord = [String: Any]

private func inputs(_ plan: CombinedPlan, root: URL, registry: Fixture.Manifest,
                    standard: [Fixture]) throws -> [Fixture] {
    return try plan.names.map { name in
        switch name {
        case "agent_a": return standard[0]
        case "agent_b": return standard[1]
        case "chat_short": return standard[2]
        case "chat_long":
            guard let ids = CombinedPlan.longer(standard[2].prompt), ids.count == 1024 else {
                throw EngineError("Invalid private chat expansion")
            }
            var bytes = try JSONSerialization.data(withJSONObject: ids)
            bytes.append(10)
            return Fixture(slot: 2, cap: 0, width: 0, prompt: ids, pin: hex(Data(SHA256.hash(data: bytes))))
        default:
            // These frozen inputs are individually granted private slot 1
            // by the synthetic host. No prefix is consulted on a fallback.
            let a = standard[0], other = name == "unrelated", changed = name == "changed_width"
            let path = "\(plan.n)/\(name).json"
            guard CombinedPlan.candidates.contains(name),
                  let item = registry.cases.first(where: { $0.size == plan.n && $0.name == name }),
                  item.path == path, item.length == plan.n + (changed ? 32 : 0),
                  item.project == (other ? "willow" : "orchard"), item.session == (other ? "visitor" : "owner"),
                  item.project_tokens == (other ? 0 : a.cap),
                  item.width == (changed ? (plan.n == 8192 ? 1645 : 2046) : a.width)
            else { throw EngineError("Wrong fallback grant") }
            let content = try pinned(root.appendingPathComponent(path), item.sha256)
            let ids = try JSONDecoder().decode([UInt32].self, from: content)
            guard ids.count == item.length, ids.allSatisfy({ $0 < 151936 }),
                  (ids.prefix(a.cap) == a.prompt.prefix(a.cap)) == changed else {
                throw EngineError("Fallback eligibility changed")
            }
            return Fixture(slot: 1, cap: 0, width: item.width, prompt: ids, pin: item.sha256)
        }
    }
}

// All events are absolute monotonic nanoseconds except final_audit_ns.
// No timing window excludes the unsuccessful attempt, release or retry.
private final class CombinedRun {
    let plan: CombinedPlan
    let turns: [Turn]
    let reader: ProjectReader
    let lease: CheckpointLease
    let overage: Reservation?
    var scope: String { lease.scope }
    var polls = [UInt64]()
    var resume: UInt64?
    var deferral: CombinedRecord?
    var contract: CombinedRecord?
    var committed = [Int: ProjectUsage]()
    var allocated: UInt64 = 0
    var published = 0

    init(_ p: CombinedPlan, _ cases: [Fixture], _ reader: ProjectReader, _ lease: CheckpointLease) throws {
        self.plan = p
        self.reader = reader
        self.lease = lease
        if p.alone {
            let f = cases[0]
            turns = [Turn(f, try Reservation(f), forced: p.forced)]
            overage = nil
            return
        }
        let a = try Reservation(cases[0], share: p.applied)
        let prefix = a.budget.candidate_bytes
        // In priority mode the private ticket commits while A's entire KV
        // reservation is still charged and its candidate is unpublished.
        let early = try p.priority ? Reservation(cases[2], paused: a.budget.extra_bytes) : nil
        let ticket = early?.budget.tail_bytes ?? 0
        let attempt = try Reservation(cases[1], share: p.applied, prefix: prefix,
                                      tails: a.budget.tail_bytes + ticket, requireDeferral: p.deferB)
        overage = p.deferB ? attempt : nil
        let b = try p.deferB ? Reservation(cases[1], tails: ticket) : attempt
        let remaining = p.deferB ? 0 : a.budget.tail_bytes
        let chat = try early ?? Reservation(cases[2], prefix: prefix, tails: remaining + b.budget.tail_bytes)
        turns = [Turn(cases[0], a, forced: p.forced, reuse: p.applied),
                 Turn(cases[1], b, forced: p.forced, reuse: p.applied),
                 Turn(cases[2], chat, forced: p.forced)]
    }

    private func commit(_ turn: Turn) throws {
        let state = try turn.validate(), ledger = turn.plan.budget
        allocated += ledger.candidate_bytes + ledger.tail_bytes
        if ledger.candidate_bytes != 0 { published = turn.fixture.cap }
        let privateBytes = committed.values.reduce(state.agentPrivateBytes) { $0 + $1.agentPrivateBytes }
        guard UInt64(state.allocatedBytes) == allocated, state.privateBytes == privateBytes,
              state.sharedTokens == published, state.sharedBytes == published * rowBytes,
              committed[turn.fixture.slot] == nil else { throw EngineError("Unaccounted resident branch") }
        committed[turn.fixture.slot] = state
    }

    private func first(_ a: Turn, chat: Turn) throws {
        a.ordinal = plan.ordinal
        if !plan.priority {
            try a.run(reader, scope)
            return
        }
        chat.nested = true
        let job = CombinedOffer(ordinal: plan.ordinal, offer: { [self] layer, paused in
            let dispatch = now()
            guard chat.start == 0, paused == a.plan.budget.extra_bytes else {
                a.invalid = true
                return nil
            }
            if plan.ordinal == 0 {
                guard layer == polls.count + 1 else { a.invalid = true; return nil }
                polls.append(dispatch)
                guard dispatch >= a.start + UInt64(plan.arrivalMS) * 1_000_000 else { return nil }
            } else {
                guard layer == 0, a.ids.count == plan.ordinal, a.arrival != nil else {
                    a.invalid = true
                    return nil
                }
            }
            chat.start = dispatch
            return ProjectChat(scope: scope, prompt: chat.fixture.prompt, limit: limit, audit: true,
                               cancelled: chat.cancelled, onToken: { [reader = self.reader] in chat.token($0, reader: reader) },
                               completion: chat.finish)
        }, resume: { [self] in resume = now() })
        a.start = now()
        let usage = try reader.generateCombined(a.fixture.prompt, scope: scope, share: plan.applied, job: job,
                                                cancelled: a.cancelled) { [reader = self.reader] in a.token($0, reader: reader) }
        a.finish(.success(usage))
        guard let resume, chat.end > 0, chat.end <= resume,
              resume <= ((plan.ordinal == 0 ? a.first : a.last) ?? 0) else {
            throw EngineError("Agent did not resume after chat")
        }
        try commit(chat)
    }

    // An explicit test-owner policy retires only A after delivery. Preserve
    // all other committed state. Never release on an unexpected error.
    private func deferAndRelease(_ b: Turn, denied: Reservation) throws {
        guard let prior = committed[0], committed[1] == nil, published == 0, !b.reuse else {
            throw EngineError("Unsafe release policy")
        }
        let before = try audit(reader, lease: lease, committed: committed)
        var callbacks = 0
        let start = now()
        do {
            _ = try reader.generate(b.fixture.prompt, scope: scope, agent: 1, shareable: 0,
                                    limit: limit, reuse: false, audit: true) { _ in callbacks += 1; return false }
            throw EngineError("Admitted an over-budget request")
        } catch ProjectAccessError.deferForMemory {}
        let end = now()
        let after = try audit(reader, lease: lease, committed: committed)
        guard callbacks == 0, prior.allocatedBytes == Int(allocated) else { throw EngineError("Unsafe deferral") }
        let release = now()
        try reader.reset(scope: scope, agent: 0)
        MLX.Stream.gpu.synchronize()
        Memory.clearCache()
        let released = now()
        committed[0] = nil
        allocated -= turns[0].plan.budget.tail_bytes
        let retained = try audit(reader, lease: lease, committed: committed)
        deferral = ["start_ns": start, "end_ns": end, "release_ns": release, "released_ns": released,
                    "admission": denied.fields, "callbacks": callbacks, "before": before, "after": after,
                    "retained": retained]
    }

    private func cancelB(_ b: Turn) throws {
        let before = try audit(reader, lease: lease, committed: committed)
        var ids = [UInt32]()
        var tokenTimes = [UInt64]()
        let start = now()
        do {
            _ = try reader.generate(b.fixture.prompt, scope: scope, agent: 1,
                                    shareable: b.reuse ? b.fixture.cap : 0, limit: limit, reuse: b.reuse,
                                    audit: true, cancelled: { ids.count >= 4 }) { id in
                tokenTimes.append(now())
                ids.append(id)
                return ids.count < 4
            }
            throw EngineError("Cancelled agent committed")
        } catch is CancellationError {
            try Task.checkCancellation()
            guard ids.count == 4 else { throw EngineError("Unexpected cancellation ordinal") }
        }
        let end = now()
        let after = try audit(reader, lease: lease, committed: committed)
        contract = ["start_ns": start, "end_ns": end, "ids": ids, "token_times_ns": tokenTimes,
                    "admission": b.plan.fields,
                    "before": before, "after": after]
    }

    private func revoke(_ b: Turn) throws {
        guard let first = contract?["ids"] as? [UInt32], b.ids.starts(with: first) else {
            throw EngineError("Retry diverged")
        }
        var calls = 0, removals = 0, delivered = 0
        let start = now()
        try reader.forget(scope: scope) { removals += 1 }
        func reject(_ attempt: () throws -> Void) throws {
            do { try attempt(); throw EngineError("Revoked reader was usable") }
            catch ProjectAccessError.revoked { calls += 1 }
        }
        try reject {
            _ = try reader.generate(b.fixture.prompt, scope: scope, agent: 1, shareable: 0, limit: limit,
                                    reuse: false, cancelled: { delivered += 1; return true }) { _ in
                delivered += 1
                return false
            }
        }
        try reject { _ = try reader.auditBranch(scope: scope, agent: 0) }
        try reject { try reader.reset(scope: scope) }
        guard !lease.active, delivered == 0, calls == 3, removals == 1 else { throw EngineError("Revocation failed") }
        contract?["revoke_ns"] = start
        contract?["revoked_ns"] = now()
        contract?["revoked_calls"] = calls
        contract?["removals"] = removals
    }

    func execute() throws {
        let a = turns[0]
        if plan.alone {
            try a.run(reader, scope)
            try commit(a)
            return
        }
        let b = turns[1], chat = turns[2]
        try first(a, chat: chat)
        try commit(a)
        if plan.ordinal > 0 {
            guard let ordinal = a.arrival, a.tokenTimes.count > plan.ordinal,
                  a.tokenTimes[plan.ordinal - 1] == ordinal else { throw EngineError("Decode arrival after stop") }
            if plan.priority {
                guard let resume, ordinal <= chat.start, resume < a.tokenTimes[plan.ordinal] else {
                    throw EngineError("Overlapping decode service")
                }
            }
            chat.arrival = ordinal
        } else {
            chat.arrival = a.start + UInt64(plan.arrivalMS) * 1_000_000
        }
        if let overage { try deferAndRelease(b, denied: overage) }
        if plan.contract { try cancelB(b) }
        try b.run(reader, scope)
        try commit(b)
        if !plan.priority {
            try chat.run(reader, scope)
            try commit(chat)
        }
    }

    func report(_ emit: (CombinedRecord) throws -> Void) throws {
        let auditStart = now()
        let final = try audit(reader, lease: lease, committed: committed)
        let auditTime = now() - auditStart
        if plan.contract { try revoke(turns[1]) }
        let clock = turns[0].start
        let agents = turns.filter { $0.fixture.slot != 2 }
        let agentsLast = agents.compactMap(\.last).max(), agentsEnd = agents.map(\.end).max()
        let done = turns.map(\.end).max()!
        for (sequence, turn) in turns.enumerated() {
            let f = turn.fixture
            let arrival = !plan.alone && f.slot == 2 ? turn.arrival : clock
            guard let arrival, arrival <= turn.start, let u = try turn.result?.get(),
                  let hash = u.cacheSHA256 else { throw EngineError("Incomplete combined event") }
            let row: CombinedRecord = [
                "schema": 1, "route": "combined", "run": plan.run, "size": plan.n, "sequence": sequence,
                "case": plan.names[sequence], "slot": f.slot, "length": f.prompt.count, "prompt_sha256": f.pin,
                "forced": turn.forced, "ids": turn.ids, "reuse_enabled": turn.reuse, "reused": u.reused,
                "active_tokens": u.activeTokens, "cache_sha256": hash, "allocated_bytes": u.allocatedBytes,
                "admission": turn.plan.fields, "peak_mlx_bytes": turn.peak, "owner_denied": true, "final": final,
                "boundary_rows": 0, "clock_ns": clock, "arrival_ns": arrival,
                "token_times_ns": turn.tokenTimes,
                "start_ns": turn.start, "begin_ns": turn.begin, "first_ns": turn.first as Any,
                "visible_ns": turn.visible as Any, "last_ns": turn.last as Any, "end_ns": turn.end,
                "agents_last_ns": agentsLast as Any, "agents_end_ns": agentsEnd as Any,
                "done_ns": done, "final_audit_ns": auditTime,
                "share": plan.share, "priority": plan.priority, "trigger": plan.trigger,
                "eligible": plan.eligible, "sharing": plan.sharing, "service": plan.service,
                "layer_events_ns": polls, "resume_ns": resume as Any, "deferral": deferral as Any,
                "contract": contract as Any,
            ]
            try emit(row)
        }
    }
}

// FileHandle writes directly to the descriptor. Keep this optional receipt
// outside all reported intervals, with the reader retained through the poll.
private func acknowledge() throws {
    try FileHandle.standardOutput.write(contentsOf: Data("ready\n".utf8))
    guard fflush(nil) == 0 else { throw EngineError("Receipt flush failed") }
    let deadline = now() + 5_000_000_000
    var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
    while true {
        let current = now()
        guard current < deadline else { throw EngineError("Receipt timed out") }
        let remaining = Int32((deadline - current + 999_999) / 1_000_000)
        let status = Darwin.poll(&fd, 1, remaining)
        if status < 0 && errno == EINTR { continue }
        guard status > 0, fd.revents & Int16(POLLIN | POLLHUP) != 0 else {
            throw EngineError("Missing receipt")
        }
        var byte: UInt8 = 0
        let n = Darwin.read(STDIN_FILENO, &byte, 1)
        if n < 0 && errno == EINTR { continue }
        guard n == 0 || (n == 1 && byte == 120) else { throw EngineError("Invalid receipt") }
        return
    }
}

func combinedContract(manifest: String, profile: String, emit: ([String: Any]) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    let receipt = env["OS_PROJECT_COMBINED_ACK"]
    guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
          env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] == nil,
          receipt == nil || receipt == "1", let model = env["OSCILLA_MODEL_DIR"],
          let p = CombinedPlan(args) else { throw EngineError("Expected a registered combined trial") }
    let root = URL(fileURLWithPath: args[1]), directory = URL(fileURLWithPath: model)
    let raw = try pinned(root.appendingPathComponent("manifest.json"), manifest)
    let registry = try JSONDecoder().decode(Fixture.Manifest.self, from: raw)
    let standard = try Fixture.load(root, registry: registry, size: p.n)
    let cases = try inputs(p, root: root, registry: registry, standard: standard)
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    guard hex(fingerprint) == modelPin else { throw EngineError("Unexpected checkpoint") }
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: lease)
    let trial = try CombinedRun(p, cases, reader, lease)
    // The exact Willow chat fixture is always authorized only as private.
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: standard[2])
    try trial.execute()
    try trial.report(emit)
    if receipt == "1" { try withExtendedLifetime(trial) { try acknowledge() } }
}
#endif

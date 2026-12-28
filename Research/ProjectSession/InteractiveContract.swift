#if OS_PROJECT_INTERACTIVE
import Foundation
import MLX

// Unmodified dynamic ring, two independently authorized background turns
// and one private foreground request. No benchmark observer blocks an ID,
// layer or publication callback while waiting for the producer.
private final class InteractiveRun {
    let reader: ProjectReader
    let scope: String
    let inbox: LiveInbox
    let grants: [LiveGrant]
    let cases: [Fixture]
    let windows: [InteractiveWindow]
    private var jobs = [Int: LiveJob]()
    private var passes = [Int: LivePass]()
    private var enqueued = [Int: UInt64]()
    private var callbacks = [[UInt64]](repeating: [], count: 3)
    private var visible = [Int: UInt64]()
    #if OS_PROJECT_SENDER_DEVICE
    private var diagnostic: SenderTrial?
    #endif

    init(_ reader: ProjectReader, _ scope: String, _ inbox: LiveInbox, _ grants: [LiveGrant],
         _ fixtures: [Fixture], _ mode: InteractiveMode, _ value: Int) {
        self.reader = reader
        self.scope = scope
        self.inbox = inbox
        self.grants = grants
        cases = fixtures
        windows = [InteractiveWindow(mode, value), InteractiveWindow(.alone, 0)]
    }

    private func observe(_ job: LiveJob, _ event: LivePass.Event) throws {
        guard case .token(let ordinal) = event else { return }
        let at = now(), slot = job.slot
        if slot == 0 { windows[0].token(ordinal) }
        guard callbacks[slot].count + 1 == ordinal else { throw LiveError.boundary }
        callbacks[slot].append(at)
        if visible[slot] == nil {
            guard let snap = inbox.snapshot(job), snap.ids.count == ordinal,
                  let last = snap.ids.last else { throw LiveError.boundary }
            if !InteractiveProducer.stops.contains(last) {
                let text = reader.decode(snap.ids)
                if !text.hasSuffix("\u{FFFD}") && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    visible[slot] = now()
                }
            }
        }
        #if OS_PROJECT_SENDER_DEVICE
        if slot == 2 { try diagnostic?.delivered(inbox, job, ordinal) }
        #endif
    }

    private func agent(_ slot: Int) throws {
        #if OS_PROJECT_SENDER_DEVICE
        diagnostic?.agents.append(slot)
        #endif
        let job = inbox.prepare(grants[slot], cases[slot].prompt, limit: 64, share: true,
                                stops: InteractiveProducer.stops)
        guard inbox.attach(windows[slot], to: job) else { throw LiveError.boundary }
        jobs[slot] = job
        let pass = try reader.runDynamic(scope: scope, job: job) { [unowned self] job, event in
            try self.observe(job, event)
        }
        guard pass.results[slot] != nil, windows[slot].opened != nil else { throw LiveError.boundary }
        windows[slot].end()
        passes[slot] = pass
        if pass.results[2] != nil {
            guard passes[2] == nil else { throw LiveError.boundary }
            passes[2] = pass
        }
    }

    // An authorized direct dispatch is permitted once after a definitive
    // off-window response. Never retry an accepted, revoked or failed turn.
    @discardableResult
    private func direct() throws -> InteractiveReply {
        #if OS_PROJECT_SENDER_DEVICE
        diagnostic?.direct += 1
        #endif
        guard passes[2] == nil else { throw LiveError.boundary }
        let grant = grants[2], ids = cases[2].prompt, stops = InteractiveProducer.stops
        let submitted = now()
        let job = inbox.prepare(grant, ids, limit: 64, share: false, stops: stops)
        let replied = now()
        guard let receipt = inbox.receipt(job) else { throw LiveError.boundary }
        jobs[2] = job
        do {
            passes[2] = try reader.runLive(scope: scope, job: job) { [unowned self] job, event in
                try self.observe(job, event)
            }
        } catch LiveError.unbound where receipt.status == .denied && inbox.snapshot(job)?.begin == nil {
            // The original private grant was revoked before direct admission.
            // Preserve the denial. Never issue a new grant or try again.
        }
        return InteractiveReply(receipt: receipt, submitted: submitted, replied: replied, separate: false)
    }

    private enum Disposition {
        case served(LiveJob)
        case direct
        case stopped(LiveStatus)
    }

    private struct ForegroundFailure: Error, CustomStringConvertible {
        let status: LiveStatus
        var description: String { "private chat \(status.rawValue), both agent states verified" }
    }

    // Only an unclaimed off-window reply permits a direct dispatch. All
    // other terminal outcomes are final, including a claimed KV refusal.
    private func resolve(_ answer: InteractiveReply) throws -> Disposition {
        guard answer.separate, let original = inbox.identify(answer.receipt),
              original.slot == 2, original.shareable == 0, original.prompt == cases[2].prompt,
              original.limit == 64, original.stops == InteractiveProducer.stops,
              let state = inbox.snapshot(original), state.status.terminal, state.finished != nil
        else { throw LiveError.unbound }
        if state.status == .served {
            guard passes[2]?.results[2] != nil else { throw LiveError.boundary }
            return .served(original)
        }
        guard passes[2] == nil, jobs[2] == nil else { throw LiveError.boundary }
        if state.status == .deferred {
            guard state.ids.isEmpty else { throw LiveError.boundary }
            if state.begin == nil {
                let fallback = try direct()
                guard !fallback.separate, let job = inbox.identify(fallback.receipt),
                      job !== original, job === jobs[2], fallback.receipt.status.terminal
                else { throw LiveError.boundary }
                if fallback.receipt.status == .served { return .direct }
                return .stopped(fallback.receipt.status)
            }
        }
        return .stopped(state.status)
    }

    private func rejectForeground(_ status: LiveStatus) throws -> Never {
        // The fresh interactive trial has no earlier private publication.
        // A failed turn cannot produce a success record or include any IDs.
        guard status.terminal, status != .served, passes[2]?.results[2] == nil
        else { throw LiveError.boundary }
        let final = try reader.auditLive(scope: scope, inbox: inbox)
        guard final.count == 2, final[2] == nil else { throw LiveError.boundary }
        _ = try jobEvidence(0, final: final)
        _ = try jobEvidence(1, final: final)
        throw ForegroundFailure(status: status)
    }

    private func loaded(_ sender: LiveSender) throws -> (InteractiveReply, String) {
        let initial = windows[0]
        // Only the host queue owns B until the serial lane is free.
        enqueued[0] = now()
        enqueued[1] = now()
        #if OS_PROJECT_SENDER_DEVICE
        diagnostic?.producers += 1
        #endif
        let producer = InteractiveProducer(sender, ids: cases[2].prompt, window: initial)
        do {
            return try serve(producer)
        } catch {
            producer.abortAndJoin()
            throw error
        }
    }

    private func serve(_ producer: InteractiveProducer) throws -> (InteractiveReply, String) {
        try agent(0)
        let early = producer.take(wait: false)
        #if OS_PROJECT_SENDER_DEVICE
        diagnostic?.early = early
        diagnostic?.taken = now()
        #endif
        let prior = try early.map(resolve)
        try agent(1)
        guard let answer = early ?? producer.take(wait: true) else { throw LiveError.boundary }
        switch try prior ?? resolve(answer) {
        case .stopped(let status):
            try rejectForeground(status)
        case .direct:
            return (answer, early == nil ? "after_b" : "before_b")
        case .served(let original):
            guard let host = passes[2] else { throw LiveError.boundary }
            jobs[2] = original
            if host === passes[0] { return (answer, "agent_a") }
            guard host === passes[1] else { throw LiveError.boundary }
            return (answer, "agent_b")
        }
    }

    private func jobEvidence(_ slot: Int, final: [Int: (Int, String)]) throws -> Evidence {
        guard let job = jobs[slot], let pass = passes[slot], let queued = enqueued[slot],
              let snapshot = inbox.snapshot(job), let first = snapshot.times.first,
              let last = snapshot.times.last, let callback = callbacks[slot].first,
              let stop = snapshot.ids.last, callbacks[slot].count == snapshot.ids.count,
              snapshot.ids.count == 64 || InteractiveProducer.stops.contains(stop),
              !snapshot.ids.dropLast().contains(where: InteractiveProducer.stops.contains),
              let usage = pass.results[slot], let saved = final[slot],
              saved.0 == usage.activeTokens, saved.1 == usage.cacheSHA256 else { throw LiveError.boundary }
        var result = try evidence(pass, job, cases[slot], expected: .served, count: snapshot.ids.count)
        result["enqueued_ns"] = queued
        result["first_ns"] = first
        result["last_ns"] = last
        result["first_callback_ns"] = callback
        result["callback_times_ns"] = callbacks[slot]
        result["visible_ns"] = visible[slot] as Any
        if slot < 2 {
            guard let opened = windows[slot].opened, let d = pass.dynamicTrace,
                  let drained = d.drained, let drainTime = d.drainTime,
                  let end = d.completed else { throw LiveError.boundary }
            result["opened_ns"] = opened
            result["polls"] = pass.polls.map {
                ["rows": UInt64($0.rows), "layer": UInt64($0.layer), "at_ns": $0.time]
            }
            result["requested_ordinal"] = d.requested as Any
            result["requested_ns"] = d.requestTime as Any
            result["drained_ordinal"] = drained
            result["drained_ns"] = drainTime
            result["resume_ns"] = pass.resume as Any
            result["native_resume_ns"] = d.resumeTime as Any
            result["native_end_ns"] = end
        }
        return result
    }

    #if OS_PROJECT_WARM
    func telemetry(_ warm: WarmControl, before: Evidence?, n: Int, run: String) throws -> Data {
        let window = windows[0]
        var decoders = [Evidence]()
        if window.mode != .alone {
            for slot in 0...1 {
                guard let trace = passes[slot]?.dynamicTrace else { throw LiveError.boundary }
                decoders.append(try trace.ring.evidence(slot: slot))
            }
        }
        return try warm.finish(before: before, n: n, run: run, request: window.mode, value: window.value,
                               first: passes[window.mode == .alone ? 2 : 0], decoders: decoders)
    }
    #endif

    #if OS_PROJECT_SENDER_DEVICE
    func diagnose(_ test: SenderTrial, label: String, n: Int) throws -> Evidence {
        diagnostic = test
        let start = now()
        var row: Evidence
        do {
            row = try run(label: label, n: n)
            guard test.expected == .served, let host = passes[0], host === passes[2],
                  jobs[2] === test.job else { throw LiveError.boundary }
        } catch let loss as ForegroundFailure {
            // Only the deliberately injected, independently confirmed
            // terminal condition may produce a failed-chat evidence row.
            let end = now()
            guard test.expected == loss.status, let ticket = test.early, let chat = test.job,
                  let snapshot = inbox.snapshot(chat), let outcome = snapshot.finished,
                  let a = passes[0], a.results[2] == nil, a.gates[2] == nil,
                  a.returns[2] != nil, passes[1]?.returns[2] == nil, passes[2] == nil,
                  callbacks[2].count == 4, let first = snapshot.times.first,
                  let last = snapshot.times.last, let visibleAt = visible[2] else { throw loss }
            let final = try reader.auditLive(scope: scope, inbox: inbox)
            guard final.count == 2, final[2] == nil else { throw LiveError.boundary }
            let firstAgent = try jobEvidence(0, final: final)
            let secondAgent = try jobEvidence(1, final: final)
            var partial = try evidence(a, chat, cases[2], expected: loss.status, count: 4)
            partial["enqueued_ns"] = ticket.submitted
            partial["first_ns"] = first
            partial["last_ns"] = last
            partial["first_callback_ns"] = callbacks[2][0]
            partial["callback_times_ns"] = callbacks[2]
            partial["visible_ns"] = visibleAt
            let w = windows[0]
            row = [
                "schema": 1, "run": label, "n": n, "width": cases[0].width,
                "mode": w.mode.rawValue, "value": w.value, "owner_denied": true,
                "clock_ns": start, "opened_ns": w.opened as Any, "signal_ns": w.signal as Any,
                "due_ns": w.due as Any, "trigger": w.trigger,
                "submit_ns": ticket.submitted, "received_ns": snapshot.received,
                "reply_ns": ticket.replied, "outcome_ns": outcome,
                "disposition": loss.status.rawValue, "route": "agent_a",
                "end_ns": end, "audited_ns": now(), "agent_a": firstAgent, "agent_b": secondAgent,
                "chat": partial, "final": liveState(final), "peak_mlx_bytes": Memory.peakMemory,
            ]
        }
        row["sender"] = try test.proof(inbox, published: passes[2]?.results[2] != nil)
        return row
    }
    #endif

    func run(label: String, n: Int) throws -> Evidence {
        let initial = windows[0], single = initial.mode == .alone
        guard let sender = inbox.sender(grants[2]) else { throw LiveError.unbound }
        let start = now()
        let (answer, route) = try single ? (direct(), "alone") : loaded(sender)
        let end = now()
        enqueued[2] = answer.submitted
        guard let original = inbox.identify(answer.receipt), let state = inbox.snapshot(original),
              let outcome = state.finished, let served = jobs[2],
              (original === served) == (state.status == .served) else { throw LiveError.boundary }
        let final = try reader.auditLive(scope: scope, inbox: inbox)
        guard final.count == (single ? 1 : 3) else { throw LiveError.boundary }
        let chat = try jobEvidence(2, final: final)
        let a = single ? nil : try jobEvidence(0, final: final)
        let b = single ? nil : try jobEvidence(1, final: final)
        return [
            "schema": 1, "run": label, "n": n, "width": cases[0].width,
            "mode": initial.mode.rawValue, "value": initial.value, "owner_denied": true,
            "clock_ns": start, "opened_ns": initial.opened as Any, "signal_ns": initial.signal as Any,
            "due_ns": initial.due as Any, "trigger": initial.trigger,
            "submit_ns": answer.submitted, "received_ns": state.received,
            "reply_ns": answer.replied, "outcome_ns": outcome,
            "disposition": single ? "direct" : state.status.rawValue, "route": route,
            "end_ns": end, "audited_ns": now(), "agent_a": a as Any, "agent_b": b as Any,
            "chat": chat, "final": liveState(final), "peak_mlx_bytes": Memory.peakMemory,
        ]
    }
}

func interactiveContract(manifest: String, profile: String, emit: (Evidence) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    let ack = env["OS_PROJECT_COMBINED_ACK"]
    guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1", let model = env["OSCILLA_MODEL_DIR"],
          env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] == nil, ack == nil || ack == "1",
          args.count == 7, ["8192", "32704"].contains(args[2]), let n = Int(args[2]), args[3] == "interactive",
          args[4].range(of: "^[A-Za-z0-9_-]{1,64}\\z", options: .regularExpression) != nil,
          let mode = InteractiveMode(rawValue: args[5]), let value = Int(args[6]),
          String(value) == args[6], mode.accepts(value)
    else { throw EngineError("Expected isolated interactive pilot") }
    #if OS_PROJECT_SENDER_DEVICE
    let diagnostic = try SenderTrial.select(env, args)
    #endif
    let cases = try Fixture.load(URL(fileURLWithPath: args[1]), manifest: manifest, size: n)
    let directory = URL(fileURLWithPath: model)
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    try demand(hex(fingerprint) == modelPin, "Unexpected checkpoint")
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: lease)
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: cases[2])
    let scope = lease.scope
    #if OS_PROJECT_WARM
    let warm = try WarmMode.selection.get().map {
        try WarmControl($0, reader: reader, lease: lease, chat: cases[2], n: n)
    }
    #endif
    let inbox = try reader.connectLive(scope: scope, principals: subjects,
                                       publicIDs: Array(cases[0].prompt.prefix(cases[0].cap)))
    try demand(inbox.issue(scope: foreign.scope, principal: subjects[0], slot: 0) == nil &&
               inbox.issue(scope: scope, principal: subjects[0], slot: 1) == nil, "Foreign authorization")
    let grants = try (0...2).map { slot -> LiveGrant in
        guard let grant = inbox.issue(scope: scope, principal: subjects[slot], slot: slot) else {
            throw LiveError.unbound
        }
        return grant
    }
    let trial = InteractiveRun(reader, scope, inbox, grants, cases, mode, value)
    #if OS_PROJECT_WARM
    let before = try warm?.before()
    #endif
    let result: Evidence
    do {
        #if OS_PROJECT_SENDER_DEVICE
        if let diagnostic {
            result = try trial.diagnose(diagnostic, label: args[4], n: n)
        } else {
            result = try trial.run(label: args[4], n: n)
        }
        #else
        result = try trial.run(label: args[4], n: n)
        #endif
    } catch {
        try reader.forget(scope: scope) {}
        throw error
    }
    #if OS_PROJECT_WARM
    let telemetry = try warm.map { try trial.telemetry($0, before: before, n: n, run: args[4]) }
    #endif
    try emit(result)
    if ack == "1" { try withExtendedLifetime((reader, trial)) { try acknowledge() } }
    var removals = 0
    try reader.forget(scope: scope) { removals += 1 }
    try demand(removals == 1 && !lease.active, "Interactive reader not revoked")
    #if OS_PROJECT_WARM
    if let telemetry { try FileHandle.standardError.write(contentsOf: telemetry) }
    #endif
}
#endif

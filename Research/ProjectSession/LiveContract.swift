#if OS_PROJECT_LIVE
import Foundation
import MLX

private typealias Evidence = [String: Any]
private let phases = ["seed", "cancel_foreground", "consumer_error", "cancel_paused",
                      "revoke_background", "revoke_before_publish", "revoke_foreground", "retry", "close"]
private let subjects = ["synthetic-agent-a", "synthetic-agent-b", "synthetic-support"]
private enum WitnessError: Error { case callback }
private func demand(_ ok: Bool, _ why: String) throws {
    guard ok else { throw EngineError(why) }
}

// Test-only rendezvous. A separate OS thread receives only capabilities,
// token arrays or a cancellation receipt. It never owns the model. No sleep
// is used to fake an arrival and all handshake costs appear in the trace.
private final class Transfer<T: Sendable>: @unchecked Sendable {
    let done = DispatchSemaphore(value: 0)
    var response: (T, UInt64, UInt64, Bool)?

    func run(_ op: @escaping @Sendable () -> T) throws -> (T, UInt64, UInt64) {
        let original = ObjectIdentifier(Thread.current)
        Thread.detachNewThread { [self] in
            let start = now()
            let answer = op()
            response = (answer, start, now(), ObjectIdentifier(Thread.current) != original)
            done.signal()
        }
        guard done.wait(timeout: .now() + 5) == .success, let (answer, start, end, separate) = response,
              separate else { throw EngineError("External handoff failed") }
        return (answer, start, end)
    }
}

private final class Attempt {
    let phase: String
    let inbox: LiveInbox
    let agent: LiveJob
    let agentGrant, chatGrant: LiveGrant
    let sender: LiveSender
    let chatPrompt: [UInt32]
    let receipt: LiveReceipt
    var ticket: LiveReceipt?
    var actions = [Evidence]()
    var callbackFailure: UInt64?

    init(_ phase: String, inbox: LiveInbox, agent: LiveJob, grants: [LiveGrant], prompt: [UInt32]) throws {
        self.phase = phase
        self.inbox = inbox
        self.agent = agent
        agentGrant = grants[agent.slot]
        chatGrant = grants[2]
        chatPrompt = prompt
        guard let sender = inbox.sender(grants[2]), let handle = inbox.receipt(agent) else {
            throw LiveError.unbound
        }
        self.sender = sender
        receipt = handle
    }

    private func external<T: Sendable>(_ label: String, _ work: @escaping @Sendable () -> T) throws -> T {
        let (reply, start, end) = try Transfer<T>().run(work)
        actions.append(["event": label, "start_ns": start, "end_ns": end, "external": true])
        return reply
    }

    private func enqueue() throws {
        let sender = sender, ids = chatPrompt
        let answer = try external("submit") { sender.submit(ids, limit: 64) }
        try demand(answer.status == .queued, "Lost request")
        ticket = answer
        let extra = try external("full") { sender.submit(ids, limit: 64).status }
        try demand(extra == .deferred, "Queue limit bypass")
    }

    func observe(_ job: LiveJob, event: LivePass.Event) throws {
        switch event {
        case .polled(let poll):
            if poll.layer == 1 && phase != "retry" {
                try enqueue() // Deliberately just AFTER an empty layer poll.
            } else if poll.layer == 2 && phase != "retry" || poll.layer == 0 {
                let sender = sender, ids = chatPrompt
                let late = try external("closed") { sender.submit(ids, limit: 64).status }
                try demand(late == .deferred, "Second interrupt bypassed the limit")
            }
        case .token(let ordinal):
            guard ordinal == 4 else { return }
            if job === agent {
                if phase == "retry" { try enqueue() }
                if phase == "revoke_background" {
                    let inbox = inbox, grant = agentGrant
                    try demand(try external("revoke_agent") { inbox.revoke(grant) }, "Agent revoke lost")
                }
                return
            }
            guard let ticket, inbox.identify(ticket) === job else { throw LiveError.unbound }
            switch phase {
            case "cancel_foreground":
                try demand(try external("cancel_chat") { ticket.cancel() }, "Chat cancel lost")
            case "consumer_error":
                callbackFailure = now()
                throw WitnessError.callback
            case "cancel_paused":
                let owner = receipt
                try demand(try external("cancel_agent") { owner.cancel() }, "Agent cancel lost")
            case "revoke_foreground":
                let inbox = inbox, grant = chatGrant
                try demand(try external("revoke_chat") { inbox.revoke(grant) }, "Chat revoke lost")
            case "close":
                let inbox = inbox
                try external("close") { inbox.close() }
            default: break
            }
        case .beforePublication:
            if phase == "revoke_before_publish" && job === agent {
                let inbox = inbox, grant = agentGrant
                try demand(try external("revoke_at_gate") { inbox.revoke(grant) }, "Gate revoke lost")
            }
        }
    }
}

private func liveState(_ state: [Int: (Int, String)]) -> [String: Evidence] {
    Dictionary(uniqueKeysWithValues: state.map {
        (String($0.key), ["active_tokens": $0.value.0, "cache_sha256": $0.value.1] as Evidence)
    })
}

private func evidence(_ pass: LivePass, _ job: LiveJob, _ fixture: Fixture,
                      expected: LiveStatus, count: Int) throws -> Evidence {
    guard let snapshot = pass.inbox.snapshot(job), snapshot.status == expected,
          let begin = snapshot.begin, let finish = snapshot.finished,
          let drained = pass.returns[job.slot], let budget = pass.admissions[job.slot],
          budget["accepted"] == 1, snapshot.ids.count == count, snapshot.times.count == count,
          finish <= drained, !pass.inbox.cancel(job) else { throw EngineError("Unexpected live disposition") }
    let usage = pass.results[job.slot]
    try demand((usage != nil) == (expected == .served), "Unexpected publication")
    if let usage {
        try demand(usage.generated == count && usage.activeTokens == fixture.prompt.count + count - 1 &&
                   usage.prefixUsed == job.shareable && usage.cacheSHA256 != nil, "Invalid active cache")
    }
    return ["slot": job.slot, "prompt_sha256": fixture.pin, "limit": job.limit, "status": expected.rawValue,
            "received_ns": snapshot.received, "begin_ns": begin, "end_ns": finish,
            "gate_ns": pass.gates[job.slot] as Any, "return_ns": drained,
            "ids": snapshot.ids, "token_times_ns": snapshot.times, "admission": budget,
            "reused": usage?.reused as Any, "active_tokens": usage?.activeTokens as Any,
            "allocated_bytes": usage?.allocatedBytes as Any, "cache_sha256": usage?.cacheSHA256 as Any]
}

func liveContract(manifest: String, profile: String, emit: ([String: Any]) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    let ack = env["OS_PROJECT_COMBINED_ACK"]
    guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1", let model = env["OSCILLA_MODEL_DIR"],
          env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] == nil, ack == nil || ack == "1",
          args.count == 6, args[2] == "8192", args[3] == "live", args[5] == "contract",
          args[4].range(of: "^[A-Za-z0-9_-]{1,64}$", options: .regularExpression) != nil
    else { throw EngineError("Expected an isolated 8K live contract") }
    let cases = try Fixture.load(URL(fileURLWithPath: args[1]), manifest: manifest, size: 8192)
    let directory = URL(fileURLWithPath: model)
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    try demand(hex(fingerprint) == modelPin, "Unexpected checkpoint")
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: lease)
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: cases[2])
    let scope = lease.scope
    let inbox = try reader.connectLive(scope: scope, principals: subjects, publicIDs: Array(cases[0].prompt.prefix(6144)))
    try demand(inbox.issue(scope: foreign.scope, principal: subjects[0], slot: 0) == nil &&
               inbox.issue(scope: scope, principal: subjects[0], slot: 1) == nil, "Foreign authorization")
    func issue(_ slot: Int) throws -> LiveGrant {
        guard let grant = inbox.issue(scope: scope, principal: subjects[slot], slot: slot) else {
            throw LiveError.unbound
        }
        return grant
    }
    var grants = try (0...2).map(issue)
    let wrong = inbox.submit(grants[0], cases[2].prompt, limit: 64)
    try demand(inbox.snapshot(wrong)?.status == .denied, "Agent occupied the foreground lane")
    do {
        _ = try reader.generate(cases[2].prompt, scope: scope, agent: 2, shareable: 0,
                                limit: 64, cancelled: { true }) { _ in false }
        throw EngineError("Scope-only bypass")
    } catch LiveError.unbound {}

    let targets = [0, 1, 0, 1, 0, 1, 0, 1, 0]
    let outcomes: [(LiveStatus, Int, LiveStatus, Int)] = [
        (.served, 64, .served, 64), (.served, 64, .cancelled, 4), (.served, 64, .failed, 4),
        (.cancelled, 0, .served, 64), (.denied, 4, .served, 64), (.denied, 8, .served, 64),
        (.served, 64, .denied, 4), (.served, 64, .served, 64), (.denied, 0, .denied, 4),
    ]
    var rows = [Evidence]()
    var committed = [Int: (Int, String)]()
    for (i, phase) in phases.enumerated() {
        let slot = targets[i], f = cases[slot]
        let before = try reader.auditLive(scope: scope, inbox: inbox)
        let start = now()
        let agent = inbox.prepare(grants[slot], f.prompt, limit: i == 5 ? 8 : 64, share: true)
        let step = try Attempt(phase, inbox: inbox, agent: agent, grants: grants, prompt: cases[2].prompt)
        let pass = try reader.runLive(scope: scope, job: agent, observe: step.observe)
        let end = now()
        guard let receipt = step.ticket, let chat = inbox.identify(receipt), let resume = pass.resume else {
            throw EngineError("Foreground did not drain")
        }
        let (agentStatus, agentCount, chatStatus, chatCount) = outcomes[i]
        let agentRow = try evidence(pass, agent, f, expected: agentStatus, count: agentCount)
        let chatRow = try evidence(pass, chat, cases[2], expected: chatStatus, count: chatCount)
        for (index, u) in pass.results {
            guard let sha = u.cacheSHA256 else { throw LiveError.boundary }
            committed[index] = (u.activeTokens, sha)
        }
        let after = try reader.auditLive(scope: scope, inbox: inbox)
        try demand(after.count == committed.count && committed.allSatisfy {
            after[$0.key]?.0 == $0.value.0 && after[$0.key]?.1 == $0.value.1
        }, "Unexpected branch mutation")
        var denied = [Int]()
        for index in 0...2 where (i == 4 && index == 0) || (i == 5 && index == 1) || (i == 6 && index == 2) || i == 8 {
            let stale = inbox.prepare(grants[index], cases[index].prompt, limit: 64, share: index != 2)
            try demand(inbox.snapshot(stale)?.status == .denied, "Revoked grant was reusable")
            do {
                _ = try reader.runLive(scope: scope, job: stale)
                throw EngineError("Stale request bypassed admission")
            } catch LiveError.unbound {}
            denied.append(index)
            if i != 8 { grants[index] = try issue(index) }
        }
        let polls = pass.polls.map { ["rows": UInt64($0.rows), "layer": UInt64($0.layer), "at_ns": $0.time] }
        let row: Evidence = [
            "schema": 1, "run": args[4], "sequence": i, "phase": phase, "owner_denied": true,
            "clock_ns": start, "end_ns": end, "audited_ns": now(), "resume_ns": resume,
            "before": liveState(before), "after": liveState(after), "agent": agentRow, "chat": chatRow,
            "polls": polls, "actions": step.actions, "callback_failure_ns": step.callbackFailure as Any,
            "denied_slots": denied, "peak_mlx_bytes": Memory.peakMemory,
        ]
        rows.append(row)
    }
    var removals = 0
    try reader.forget(scope: scope) { removals += 1 }
    try demand(removals == 1 && !lease.active, "Live reader was not revoked")
    for row in rows { try emit(row) }
    if ack == "1" { try withExtendedLifetime(reader) { try acknowledge() } }
}
#endif

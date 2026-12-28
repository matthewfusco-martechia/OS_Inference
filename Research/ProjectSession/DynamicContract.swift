#if OS_PROJECT_DYNAMIC
import Foundation
import MLX

// Injection points belong only to this synthetic observer. The scheduler
// and ring have no fixture-specific ordinals, token IDs or stop criteria.
private enum DynamicCase: String, CaseIterable {
    case seed, first, reference, pending_stop, natural_resume, cancel_chat,
         cancel_paused, revoke_paused, revoke_chat, at_limit, prompt_ready

    var slot: Int {
        switch self {
        case .first, .cancel_chat, .revoke_paused, .revoke_chat, .at_limit: return 1
        default: return 0
        }
    }
    var arrival: Int {
        switch self {
        case .first: return 1
        case .pending_stop: return 27
        case .at_limit: return 63
        case .prompt_ready: return 0
        default: return 4
        }
    }
    var natural: Bool { self == .reference || self == .pending_stop || self == .natural_resume }
    var denied: Int? { self == .revoke_chat ? 2 : self == .revoke_paused ? slot : nil }
    var agentStatus: LiveStatus {
        self == .cancel_paused ? .cancelled : self == .revoke_paused ? .denied : .served
    }
    var chatStatus: LiveStatus {
        self == .cancel_chat ? .cancelled : self == .revoke_chat ? .denied : .served
    }
}

private final class Submission {
    let scenario: DynamicCase
    let agent: LiveJob
    let inbox: LiveInbox
    let grants: [LiveGrant]
    let prompt: [UInt32]
    let sender: LiveSender
    let owner: LiveReceipt
    var ticket: LiveReceipt?
    var actions = [Evidence]()

    init(_ test: DynamicCase, _ job: LiveJob, _ inbox: LiveInbox, _ grants: [LiveGrant], _ ids: [UInt32]) throws {
        guard let chat = inbox.sender(grants[2]), let owner = inbox.receipt(job) else { throw LiveError.unbound }
        scenario = test
        agent = job
        self.inbox = inbox
        self.grants = grants
        prompt = ids
        self.owner = owner
        sender = chat
    }

    private func external<T: Sendable>(_ name: String, _ operation: @escaping @Sendable () -> T) throws -> T {
        let (reply, start, end) = try Transfer<T>().run(operation)
        actions.append(["event": name, "external": true, "start_ns": start, "end_ns": end])
        return reply
    }

    private func submit() throws {
        let sender = sender, ids = prompt
        guard ticket == nil else { throw LiveError.boundary }
        let result = try external("submit") { sender.submit(ids, limit: 64) }
        try demand(result.status == .queued, "Dynamic submission failed")
        ticket = result
        let duplicate = try external("full") { sender.submit(ids, limit: 64).status }
        try demand(duplicate == .deferred, "Dynamic double admission")
    }

    func observe(_ job: LiveJob, event: LivePass.Event) throws {
        switch event {
        case .polled(let poll):
            guard job === agent else { throw LiveError.boundary }
            if scenario == .prompt_ready && poll.layer == 39 && poll.rows == agent.prompt.count - 1 {
                try submit()
            }
            if poll.layer == (scenario == .prompt_ready ? 40 : 0) {
                let sender = sender, ids = prompt
                let late = try external("closed") { sender.submit(ids, limit: 64).status }
                try demand(late == .deferred, "Second dynamic pickup")
            }
        case .token(let ordinal):
            if job === agent {
                if ordinal == scenario.arrival { try submit() }
                return
            }
            guard ordinal == 4 else { return }
            guard let ticket, inbox.identify(ticket) === job else { throw LiveError.unbound }
            let name = scenario.rawValue
            switch scenario {
            case .cancel_paused, .cancel_chat:
                let target = scenario == .cancel_chat ? ticket : owner
                try demand(try external(name) { target.cancel() }, "Dynamic cancellation failed")
            case .revoke_paused, .revoke_chat:
                guard let slot = scenario.denied else { throw LiveError.unbound }
                let inbox = inbox, grant = grants[slot]
                try demand(try external(name) { inbox.revoke(grant) }, "Dynamic revocation failed")
            default: break
            }
        case .beforePublication: break
        }
    }
}

func dynamicContract(manifest: String, profile: String, emit: (Evidence) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    let ack = env["OS_PROJECT_COMBINED_ACK"]
    guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1", let model = env["OSCILLA_MODEL_DIR"],
          env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] == nil, ack == nil || ack == "1",
          args.count == 6, args[2] == "8192", args[3] == "dynamic", args[5] == "contract",
          args[4].range(of: "^[A-Za-z0-9_-]{1,64}\\z", options: .regularExpression) != nil
    else { throw EngineError("Expected isolated dynamic contract") }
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
    var committed = [Int: (Int, String)]()
    var reports = [Evidence]()
    var ordinaryDigest: String?
    for (i, test) in DynamicCase.allCases.enumerated() {
        let slot = test.slot, fixture = cases[slot]
        let before = try reader.auditLive(scope: scope, inbox: inbox)
        let start = now()
        let agent = inbox.prepare(grants[slot], fixture.prompt, limit: test == .natural_resume ? 256 : 64,
                                  share: true, stops: test.natural ? [151643, 151645] : [])
        let step = try Submission(test, agent, inbox, grants, cases[2].prompt)
        let pass: LivePass
        if test == .reference {
            // The original single native call, servicing chat at terminal drain.
            pass = try reader.runLive(scope: scope, job: agent, observe: step.observe)
        } else {
            pass = try reader.runDynamic(scope: scope, job: agent, observe: step.observe)
        }
        let end = now()
        guard let receipt = step.ticket, let chat = inbox.identify(receipt), let resume = pass.resume else {
            throw LiveError.boundary
        }
        let agentRow = try evidence(pass, agent, fixture, expected: test.agentStatus,
                                    count: test.agentStatus != .served ? 5 : test.natural ? 28 : 64)
        let chatRow = try evidence(pass, chat, cases[2], expected: test.chatStatus,
                                   count: test.chatStatus == .served ? 64 : 4)
        if test.natural {
            guard let digest = pass.results[slot]?.cacheSHA256 else { throw LiveError.boundary }
            if test == .reference { ordinaryDigest = digest }
            try demand(ordinaryDigest == digest, "Natural stop history differs")
        }
        for (index, usage) in pass.results {
            guard let sha = usage.cacheSHA256 else { throw LiveError.boundary }
            committed[index] = (usage.activeTokens, sha)
        }
        let after = try reader.auditLive(scope: scope, inbox: inbox)
        try demand(after.count == committed.count && committed.allSatisfy {
            after[$0.key]?.0 == $0.value.0 && after[$0.key]?.1 == $0.value.1
        }, "Unauthorized branch mutation")
        var denied = [Int]()
        if let index = test.denied {
            let stale = inbox.prepare(grants[index], cases[index].prompt, limit: 64, share: index != 2)
            try demand(inbox.snapshot(stale)?.status == .denied, "Stale grant remained active")
            do {
                _ = try reader.runLive(scope: scope, job: stale)
                throw EngineError("Stale request bypassed admission")
            } catch LiveError.unbound {}
            denied.append(index)
            grants[index] = try issue(index)
        }
        let polls = pass.polls.map { ["rows": UInt64($0.rows), "layer": UInt64($0.layer), "at_ns": $0.time] }
        let d = pass.dynamicTrace
        let row: Evidence = [
            "schema": 1, "run": args[4], "sequence": i, "phase": test.rawValue, "owner_denied": true,
            "clock_ns": start, "end_ns": end, "audited_ns": now(), "resume_ns": resume,
            "arrival_ordinal": test.arrival, "requested_ordinal": d?.requested as Any,
            "requested_ns": d?.requestTime as Any, "drained_ordinal": d?.drained as Any,
            "drained_ns": d?.drainTime as Any, "native_resume_ns": d?.resumeTime as Any,
            "native_end_ns": d?.completed as Any, "before": liveState(before), "after": liveState(after),
            "agent": agentRow, "chat": chatRow, "polls": polls, "actions": step.actions,
            "denied_slots": denied, "peak_mlx_bytes": Memory.peakMemory,
        ]
        reports.append(row)
    }
    var removals = 0
    try reader.forget(scope: scope) { removals += 1 }
    try demand(removals == 1 && !lease.active, "Reader still active")
    for row in reports { try emit(row) }
    if ack == "1" { try withExtendedLifetime(reader) { try acknowledge() } }
}
#endif

#if OS_PROJECT_RELIABLE
import Foundation
import MLX

// Failure-only standalone experiment. The lower ceiling admits A plus
// shared B, but forces B's independent replay to fail real KV admission.
private let faultCeiling: UInt64 = 640 << 20
private enum Failure: String, CaseIterable {
    case observer, cancel_parent, cancel_both, revoke_chat
}
private enum Injected: Error { case afterClaim }

private final class Recovery {
    let reader: ProjectReader
    let inbox: LiveInbox
    let scope: String
    let cases: [Fixture]
    private var grants = [LiveGrant]()

    init(_ reader: ProjectReader, _ scope: String, _ cases: [Fixture]) throws {
        self.reader = reader
        self.scope = scope
        self.cases = cases
        inbox = try reader.connectLive(scope: scope, principals: subjects,
                                       publicIDs: Array(cases[0].prompt.prefix(cases[0].cap)))
        for slot in 0...2 { grants.append(try issue(slot)) }
    }

    private func issue(_ slot: Int) throws -> LiveGrant {
        guard let grant = inbox.issue(scope: scope, principal: subjects[slot], slot: slot) else {
            throw LiveError.unbound
        }
        return grant
    }
    private func prepare(_ slot: Int, shared: Bool) -> LiveJob {
        inbox.prepare(grants[slot], cases[slot].prompt, limit: 64, share: shared, stops: InteractiveProducer.stops)
    }

    func control(_ slot: Int) throws -> Evidence {
        let job = prepare(slot, shared: slot != 2)
        let pass = try slot == 2 ? reader.runLive(scope: scope, job: job) : reader.runDynamic(scope: scope, job: job)
        guard inbox.idle, pass.results.count == 1, pass.results[slot] != nil else { throw LiveError.boundary }
        return try evidence(pass, job, cases[slot], expected: .served, count: slot == 2 ? 7 : 28)
    }

    private func checkA() throws -> [String: Evidence] {
        let state = try reader.auditLive(scope: scope, inbox: inbox)
        guard state.count == 1, state[0] != nil, inbox.idle else { throw LiveError.boundary }
        return liveState(state)
    }

    func denied(_ mode: InteractiveMode) throws -> Evidence {
        let start = now(), job = prepare(1, shared: false)
        let window = InteractiveWindow(mode, mode == .deadline ? 120000 : 4)
        guard inbox.attach(window, to: job), let sender = inbox.sender(grants[2]) else { throw LiveError.unbound }
        let producer = InteractiveProducer(sender, ids: cases[2].prompt, window: window)
        defer { producer.abortAndJoin() }
        var callbacks = 0
        let pass = try reader.runDynamic(scope: scope, job: job) { _, _ in callbacks += 1 }
        // Verify that release itself terminated the worker, before either
        // the defensive end() call or the final unwind can intervene.
        guard producer.finished(by: .now() + 5), producer.take(wait: false) == nil else {
            throw EngineError("Unresolved producer after denial")
        }
        let joined = now()
        window.end()
        guard let state = inbox.snapshot(job), state.status == .deferred, state.ids.isEmpty,
              let end = state.finished, let returned = pass.returns[1], let plan = pass.admissions[1],
              plan["accepted"] == 0, plan["required"] == 1755 << 19, callbacks == 0, pass.results.isEmpty,
              window.opened == nil, window.signal == nil, !inbox.cancel(job) else { throw LiveError.boundary }
        return ["mode": mode.rawValue, "start_ns": start, "end_ns": end, "return_ns": returned,
                "joined_ns": joined, "status": state.status.rawValue, "admission": plan, "callbacks": callbacks,
                "opened": false, "submitted": false, "idle": inbox.idle, "after": try checkA()]
    }

    func interrupt(_ fault: Failure) throws -> Evidence {
        let start = now(), job = prepare(1, shared: true)
        guard let sender = inbox.sender(grants[2]), let parent = inbox.receipt(job) else { throw LiveError.unbound }
        let ids = cases[2].prompt
        var ticket: LiveReceipt?
        var layers = [Int]()
        var claimed: UInt64?
        do {
            _ = try reader.runDynamic(scope: scope, job: job) { [self] seen, event in
                guard seen === job, case .polled(let poll) = event, poll.rows == 8191 else {
                    throw LiveError.boundary
                }
                layers.append(poll.layer)
                if poll.layer == 1 {
                    let child = sender.submit(ids, limit: 64, stops: InteractiveProducer.stops)
                    guard child.status == .queued else { throw LiveError.boundary }
                    ticket = child
                    return
                }
                guard poll.layer == 2, let ticket, ticket.status == .running else { throw LiveError.boundary }
                claimed = poll.time
                if fault == .cancel_both || fault == .cancel_parent {
                    try demand(parent.cancel(), "Lost parent cancellation")
                }
                if fault == .cancel_both { try demand(ticket.cancel(), "Lost child cancellation") }
                if fault == .revoke_chat { try demand(inbox.revoke(grants[2]), "Lost grant revocation") }
                throw Injected.afterClaim
            }
            throw EngineError("Missing poll fault")
        } catch Injected.afterClaim {}
        let returned = now()
        let parentState: LiveStatus = fault == .cancel_both || fault == .cancel_parent ? .cancelled : .failed
        let childState: LiveStatus = fault == .cancel_both ? .cancelled : fault == .revoke_chat ? .denied : .failed
        guard let ticket, let child = inbox.identify(ticket), let claimed,
              let a = inbox.snapshot(job), let c = inbox.snapshot(child), c.begin == claimed,
              let parentEnd = a.finished, let childEnd = c.finished, layers == [1, 2],
              a.status == parentState, c.status == childState, a.ids.isEmpty, c.ids.isEmpty,
              inbox.idle, !parent.cancel(), !ticket.cancel() else { throw LiveError.boundary }
        if fault == .revoke_chat {
            try demand(sender.submit(ids, limit: 64).status == .denied, "Stale sender remained authorized")
            grants[2] = try issue(2)
        }
        return ["case": fault.rawValue, "start_ns": start, "claimed_ns": claimed, "return_ns": returned,
                "parent_end_ns": parentEnd, "child_end_ns": childEnd, "layers": layers,
                "parent": a.status.rawValue, "child": c.status.rawValue, "delivered": a.ids.count + c.ids.count,
                "stale_denied": fault == .revoke_chat, "idle": inbox.idle, "after": try checkA()]
    }
}

func reliableContract(manifest: String, profile: String, emit: (Evidence) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    let ack = env["OS_PROJECT_COMBINED_ACK"]
    guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1", let model = env["OSCILLA_MODEL_DIR"],
          env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] == nil, ack == nil || ack == "1",
          args.count == 6, args[2] == "8192", args[3] == "reliable", args[5] == "contract",
          args[4].range(of: "^[A-Za-z0-9_-]{1,64}\\z", options: .regularExpression) != nil
    else { throw EngineError("Expected isolated failure contract") }
    let cases = try Fixture.load(URL(fileURLWithPath: args[1]), manifest: manifest, size: 8192)
    let directory = URL(fileURLWithPath: model)
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let pin = try lease.fingerprint()
    try demand(hex(pin) == modelPin, "Unexpected checkpoint")
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: pin, execution: profile)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: lease,
                                         cacheBudget: faultCeiling)
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: cases[2])
    let trial = try Recovery(reader, lease.scope, cases)
    let start = now()
    let a = try trial.control(0)
    let denied = try [InteractiveMode.deadline, .decode].map(trial.denied)
    let faults = try Failure.allCases.map(trial.interrupt)
    // No child is submitted on retry. This exposes a stale claimed ticket
    // rather than allowing a second pickup to overwrite its reference.
    let b = try trial.control(1)
    let chat = try trial.control(2)
    let end = now()
    let final = try reader.auditLive(scope: lease.scope, inbox: trial.inbox)
    try demand(final.count == 3 && trial.inbox.idle, "Incomplete recovery")
    try emit(["schema": 1, "run": args[4], "n": 8192, "ceiling_bytes": faultCeiling, "owner_denied": true,
              "clock_ns": start, "end_ns": end, "audited_ns": now(), "controls": [a, b, chat],
              "denials": denied, "interruptions": faults, "final": liveState(final), "peak_mlx_bytes": Memory.peakMemory])
    if ack == "1" { try withExtendedLifetime((reader, trial)) { try acknowledge() } }
    var removals = 0
    try reader.forget(scope: lease.scope) { removals += 1 }
    try demand(removals == 1 && !lease.active, "Recovery reader not revoked")
}
#endif

// Interpret with LiveInbox.swift and InteractiveProducer.swift, without
// importing any engine package. No model, tokenizer or external process.
private struct Simulation {
    let gate: LiveInbox, grant: LiveGrant, sender: LiveSender
    init() {
        let inbox = LiveInbox(scope: "s", principals: ["a", "b", "t"], publicIDs: [],
                              vocab: 151936, context: 131072)!
        gate = inbox
        grant = inbox.issue(scope: "s", principal: "a", slot: 0)!
        sender = inbox.sender(inbox.issue(scope: "s", principal: "t", slot: 2)!)!
    }
    func begin(_ window: InteractiveWindow) throws -> LiveJob {
        let m = gate.prepare(grant, [2], limit: 2, share: false)
        precondition(gate.attach(window, to: m) && !gate.attach(window, to: m))
        precondition(gate.begin(m) && gate.open(m, matched: 0, step: 0, reserved: 2048))
        try gate.requirePromptPoll(m)
        return m
    }
    func commit(_ m: LiveJob) throws {
        precondition(gate.deliver(m, 151645) == 1)
        try gate.publish(m) {}
        gate.release(m, fallback: .failed)
    }
}

private func timing(_ mode: InteractiveMode, _ value: Int) throws {
    let run = Simulation(), window = InteractiveWindow(mode, value)
    let producer = InteractiveProducer(run.sender, ids: [22], window: window)
    precondition(producer.take(wait: false) == nil)
    let m = try run.begin(window)
    if mode == .decode {
        window.token(1)
        precondition(producer.take(wait: false) == nil)
        if value == 2 { window.token(2) }
        window.end()
        precondition(window.trigger == (value == 2 ? "token" : "missed"))
    }
    let receipt = producer.take(wait: true)!
    precondition(receipt.separate && producer.take(wait: false) == nil)
    precondition(window.opened! <= window.signal! && window.signal! <= receipt.submitted)
    if mode == .deadline {
        precondition(window.due! == window.opened! + UInt64(value) * 1_000_000)
        precondition(window.due! <= receipt.submitted)
    }
    let job = run.gate.identify(receipt.receipt)!
    let state = run.gate.snapshot(job)!
    precondition(state.status == .queued && receipt.submitted <= state.received && state.received <= receipt.replied)
    let (_, picked) = try run.gate.poll(m, rows: 1, layer: 40)
    precondition(picked === job)
    try run.commit(job)
    precondition(receipt.receipt.status == .served)
    run.gate.release(m, fallback: .failed)
}

private func late() throws {
    let run = Simulation(), window = InteractiveWindow(.decode, 64)
    let producer = InteractiveProducer(run.sender, ids: [81], window: window)
    let m = try run.begin(window)
    _ = try run.gate.poll(m, rows: 1, layer: 40)
    // A genuine late trigger follows a successful, shorter completion.
    // Failure and cancellation have their own no-submission checks.
    precondition(run.gate.deliver(m, 10) == 1 && run.gate.deliver(m, 11) == 2)
    _ = try run.gate.poll(m, rows: 1, layer: 0)
    try run.gate.publish(m) {}
    run.gate.release(m, fallback: .failed)
    precondition(run.gate.snapshot(m)?.status == .served)
    window.end()
    let result = producer.take(wait: true)!
    precondition(result.receipt.status == .deferred && result.receipt.delivered.isEmpty)
    precondition(window.trigger == "missed" && !result.receipt.cancel())
}

private func race() throws {
    let run = Simulation(), window = InteractiveWindow(.decode, 1)
    let producer = InteractiveProducer(run.sender, ids: [3], window: window)
    let m = try run.begin(window)
    _ = try run.gate.poll(m, rows: 1, layer: 40)
    window.token(1)
    let (at, claimed) = try run.gate.poll(m, rows: 1, layer: 0)
    let reply = producer.take(wait: true)!
    let original = run.gate.identify(reply.receipt)!
    let state = run.gate.snapshot(original)!
    if let ticket = claimed {
        precondition(original === ticket && state.status == .running && state.received <= at.time)
        try run.commit(ticket)
        precondition(reply.receipt.status == .served)
    } else {
        precondition(state.received >= at.time && state.status == .deferred && state.begin == nil)
    }
    run.gate.release(m, fallback: .failed)
}

precondition(InteractiveMode.deadline.accepts(120000) && !InteractiveMode.deadline.accepts(120001))
precondition(!InteractiveMode.deadline.accepts(-1) && !InteractiveMode.decode.accepts(0))
precondition(!InteractiveMode.decode.accepts(65) && !InteractiveMode.alone.accepts(1))
try timing(.deadline, 0)
try timing(.deadline, 3)
try timing(.decode, 2)
try timing(.decode, 64)
try late()
for _ in 0..<100 { try race() }
print("PASS one-way signals, actual deadlines, missed ordinal, deferred request and 100 final-poll races")

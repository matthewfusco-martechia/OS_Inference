// Interpret after InteractiveProducerTests.swift. All inputs are synthetic.
private enum Lost: CaseIterable { case admission, cancelled, revoked, afterOpen, droppedCall }
private enum Interrupted: CaseIterable {
    case observer, cancelParent, cancelChild, cancelBoth, revokeParent, close, race
}

private func beforeOpen(_ mode: InteractiveMode, _ reason: Lost) throws {
    let sim = Simulation(), g = sim.gate
    let w = InteractiveWindow(mode, mode == .decode ? 4 : 120000)
    let sender = InteractiveProducer(sim.sender, ids: [23], window: w)
    let job = g.prepare(sim.grant, [6], limit: 1, share: false)
    precondition(g.attach(w, to: job))
    switch reason {
    case .admission:
        precondition(g.begin(job))
        precondition(!g.open(job, matched: 0, step: 0, reserved: 0))
        g.release(job, fallback: .deferred)
        precondition(g.snapshot(job)?.status == .deferred)
    case .cancelled:
        precondition(g.cancel(job) && !g.begin(job) && g.snapshot(job)?.status == .cancelled)
    case .revoked:
        precondition(g.revoke(sim.grant) && !g.begin(job) && g.snapshot(job)?.status == .denied)
    case .afterOpen:
        precondition(g.begin(job) && g.open(job, matched: 0, step: 0, reserved: 1))
        precondition(!sender.finished(by: .now() + .milliseconds(5)))
        g.release(job, fallback: .failed)
        precondition(g.snapshot(job)?.status == .failed)
    case .droppedCall:
        // No attached execution path can signal the producer.
        sender.abortAndJoin()
        precondition(g.cancel(job))
    }
    precondition(g.idle && sender.finished(by: .now() + 2))
    w.end()
    precondition(w.trigger != "missed" && sender.take(wait: false) == nil)
    sender.abortAndJoin()
    sender.abortAndJoin()
}

private func afterClaim(_ reason: Interrupted) throws {
    let sim = Simulation(), g = sim.gate
    let job = try sim.begin(InteractiveWindow(.alone, 0))
    let receipt = sim.sender.submit([4], limit: 2)
    let (_, claimed) = try g.poll(job, rows: 1, layer: 40)
    guard let child = claimed else { preconditionFailure("pickup failed") }
    precondition(receipt.status == .running && g.running(job) && g.running(child))
    // Simulate the reader throwing before it enters child execution.
    switch reason {
    case .observer: break
    case .cancelParent: precondition(g.cancel(job))
    case .cancelChild: precondition(receipt.cancel())
    case .cancelBoth: precondition(g.cancel(job) && receipt.cancel())
    case .revokeParent: precondition(g.revoke(sim.grant))
    case .close: g.close()
    case .race:
        DispatchQueue.concurrentPerform(iterations: 3) { which in
            switch which {
            case 0: g.release(job, fallback: .failed)
            case 1: _ = g.cancel(job)
            default: _ = receipt.cancel()
            }
        }
    }
    g.release(job, fallback: .failed)
    let parent = g.snapshot(job)!.status
    let ticket = receipt.status
    precondition(g.idle && parent.terminal && ticket.terminal)
    precondition(!g.cancel(job) && !receipt.cancel() && !g.running(child))
    precondition(g.deliver(job, 33) == nil && g.deliver(child, 33) == nil)
    precondition(receipt.delivered.isEmpty)
    if reason == .race {
        precondition([LiveStatus.failed, .cancelled].contains(parent))
        precondition([LiveStatus.failed, .cancelled].contains(ticket))
    } else {
        let revoked = reason == .revokeParent || reason == .close
        let manual = reason == .cancelParent || reason == .cancelBoth
        precondition(parent == (revoked ? .denied : manual ? .cancelled : .failed))
        let stop = reason == .cancelChild || reason == .cancelBoth
        precondition(ticket == (reason == .close ? .denied : stop ? .cancelled : .failed))
    }
    if reason != .close && reason != .revokeParent {
        let retry = try sim.begin(InteractiveWindow(.alone, 0))
        _ = try g.poll(retry, rows: 1, layer: 40)
        precondition(g.deliver(retry, 12) == 1 && g.deliver(retry, 17) == 2)
        _ = try g.poll(retry, rows: 1, layer: 0)
        try g.publish(retry) {}
        g.release(retry, fallback: .failed)
        precondition(g.idle && g.snapshot(retry)?.status == .served)
    }
}

private func sentBeforeAbort() throws {
    let sim = Simulation(), w = InteractiveWindow(.deadline, 0)
    let producer = InteractiveProducer(sim.sender, ids: [58], window: w)
    let parent = try sim.begin(w)
    precondition(producer.finished(by: .now() + 2))
    let answer = producer.take(wait: true)!
    precondition(answer.receipt.status == .queued)
    producer.abortAndJoin()
    precondition(answer.receipt.status == .cancelled && producer.take(wait: false) == nil)
    let (_, child) = try sim.gate.poll(parent, rows: 1, layer: 40)
    precondition(child == nil)
    sim.gate.release(parent, fallback: .failed)
    precondition(sim.gate.idle)
}

for cause in Lost.allCases {
    try beforeOpen(.deadline, cause)
    try beforeOpen(.decode, cause)
}
for cause in Interrupted.allCases where cause != .race { try afterClaim(cause) }
for _ in 0..<100 { try afterClaim(.race) }
try sentBeforeAbort()
print("PASS 10 producer shutdown cases, 6 claimed-ticket faults, 100 cleanup races, abort after take")

// The independent producer, queue, grants, receipt, direct fallback and
// scheduling decisions come from the pinned sources. No model, KV or IO.
private final class Pass { var results = [Int:Int]() }
private struct Input { let prompt: [UInt32] }
private func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
private enum Scenario: CaseIterable {
    case served, cancelled, denied, failed, claimedRefusal, staleSender, failedDuringB
    case directOK, directDenied, badAudit, laneFailure
    var offWindow: Bool { self == .directOK || self == .directDenied }
    var status: LiveStatus {
        switch self {
        case .served, .directOK: return .served
        case .denied, .staleSender, .directDenied: return .denied
        case .claimedRefusal: return .deferred
        case .cancelled: return .cancelled
        default: return .failed
        }
    }
}
private enum HarnessError: Error { case lane }

private final class Fixture {
    let inbox: LiveInbox
    let grants: [LiveGrant]
    let producer: InteractiveProducer
    let window: InteractiveWindow
    let scenario: Scenario
    let cases = [Input(prompt:[1]), Input(prompt:[2]), Input(prompt:[13,14])]
    let scope = "scope"
    var reader: Fixture { self }
    var jobs = [Int: LiveJob]()
    var passes = [Int: Pass]()
    var published = [Int: [UInt32]]()
    var called = [Int](), audited = [Int](), directCalls = 0
    var ticket: LiveReceipt?

    init(_ scenario: Scenario) {
        self.scenario = scenario
        window = InteractiveWindow(.decode,scenario.offWindow || scenario == .failedDuringB ? 64 : 8)
        let principals = ["first","second","user"]
        let box = LiveInbox(scope: "scope", principals: principals, publicIDs: [UInt32](repeating: 1, count: 6144),
                            vocab: 151936, context: 131072)!
        inbox = box
        grants = principals.enumerated().map { box.issue(scope: "scope", principal: $1, slot: $0)! }
        producer = InteractiveProducer(box.sender(grants[2])!, ids: cases[2].prompt, window: window)
    }

    private func commit(_ job: LiveJob) throws {
        let ids = inbox.snapshot(job)!.ids
        try inbox.publish(job) { published[job.slot] = ids }
        inbox.release(job, fallback: .failed)
    }

    private func foreground(_ child: LiveJob, slot: Int) throws {
        let reply = inbox.receipt(child)!
        ticket = reply
        precondition(reply.status == .running && child.slot == 2 && child.shareable == 0)
        if scenario == .claimedRefusal {
            inbox.release(child, fallback: .deferred)
            return
        }
        for i in 1...4 { precondition(inbox.deliver(child, UInt32(i)) == i) }
        if scenario == .served {
            precondition(inbox.deliver(child, 151645) == 5)
            try commit(child)
            passes[2] = passes[slot]
            passes[2]!.results[2] = 5
            return
        }
        let done = DispatchSemaphore(value: 0)
        let box = inbox, grant = grants[2], expected = scenario.status
        Thread.detachNewThread {
            defer { done.signal() }
            switch expected {
            case .cancelled: precondition(reply.cancel())
            case .denied: precondition(box.revoke(grant))
            case .failed: precondition(reply.failConsumer())
            default: fatalError("unexpected scenario")
            }
        }
        precondition(done.wait(timeout: .now()+2) == .success)
        precondition(reply.status == expected && inbox.deliver(child, 151645) == nil)
        precondition(reply.delivered == (expected == .denied ? [] : [1,2,3,4]))
        do {
            try inbox.publish(child) { fatalError("invalid publication") }
            fatalError("inactive ticket published")
        } catch is CancellationError {}
        inbox.release(child, fallback: .failed)
    }

    private func agent(_ slot: Int) throws {
        called.append(slot)
        if scenario == .laneFailure && slot == 0 { throw HarnessError.lane }
        let prompt = [UInt32](repeating: 1,count: 6144) + [UInt32](repeating: UInt32(2+slot),count: 2048)
        let job = inbox.prepare(grants[slot], prompt, limit: 9, share: true)
        let w = slot == 0 ? window : InteractiveWindow(.alone, 0)
        let matched = slot == 0 ? 0 : 6144
        precondition(inbox.attach(w,to: job) && inbox.begin(job))
        precondition(inbox.open(job,matched: matched,step: 2048,reserved: 4096))
        try inbox.requirePromptPoll(job)
        for start in stride(from: matched,to: 8191,by: 2048) {
            for layer in 1...39 { _ = try inbox.poll(job,rows: min(start+2048,8191),layer: layer) }
        }
        _ = try inbox.poll(job,rows: 8192,layer: 40)
        if slot == 0 && scenario == .staleSender { precondition(inbox.revoke(grants[2])) }
        for id in 1...8 {
            precondition(inbox.deliver(job,UInt32(10+slot)) == id)
            w.token(id)
        }
        // Force the completed-send ordering only in this model-free fixture.
        // Keep take(wait:false) exclusively in the actual host method.
        if scenario == .failedDuringB && slot == 1 { window.end() }
        let host = scenario == .failedDuringB ? 1 : 0
        if slot == host && !scenario.offWindow {
            precondition(producer.finished(by: .now()+2))
            precondition(inbox.pendingForDrain(job) == (scenario != .staleSender))
        }
        passes[slot] = Pass()
        let (_,child) = try inbox.poll(job,rows: 8192,layer: 0)
        if slot == host && !scenario.offWindow && scenario != .staleSender {
            try foreground(child!,slot: slot)
        } else { precondition(child == nil) }
        precondition(inbox.deliver(job,UInt32(10+slot)) == 9)
        try commit(job)
        passes[slot]!.results[slot] = 9
        if scenario != .failedDuringB || slot != 0 { w.end() }
        if slot == 0 && scenario.offWindow {
            precondition(producer.finished(by: .now()+2))
            if scenario == .directDenied { precondition(inbox.revoke(grants[2])) }
        }
    }

    private func observe(_ job: LiveJob, _ event: Int) throws {}
    private func runLive(scope: String, job: LiveJob,
                         observe: (LiveJob, Int) throws -> Void) throws -> Pass {
        precondition(scenario.offWindow && directCalls == 0 && scope == self.scope)
        directCalls += 1
        guard inbox.begin(job) else { throw LiveError.unbound }
        precondition(inbox.deliver(job,151645) == 1)
        try commit(job)
        let pass = Pass()
        pass.results[2] = 1
        return pass
    }

    private func auditLive(scope: String, inbox: LiveInbox) throws -> [Int:(Int,String)] {
        precondition(self.scope == scope && inbox === self.inbox && inbox.idle)
        var snapshot = published.mapValues { ($0.count,String($0.first!)) }
        if scenario == .badAudit { snapshot[2] = (1,"unexpected") }
        return snapshot
    }
    private func jobEvidence(_ slot: Int, final: [Int:(Int,String)]) throws -> Int {
        guard let saved = final[slot], saved.0 == passes[slot]?.results[slot],
              saved.1 == String(10+slot) else { throw LiveError.boundary }
        audited.append(slot)
        return saved.0
    }

    func run() throws {
        var disposition = "success"
        do {
            let (answer,route) = try serve(producer)
            precondition(answer.separate && scenario.status == .served)
            if scenario.offWindow {
                precondition(answer.receipt.status == .deferred && route == "before_b")
            } else { precondition(answer.receipt.status == .served && route == "agent_a") }
        } catch {
            producer.abortAndJoin()
            #if FIXED
            if let local = error as? ForegroundFailure {
                precondition(scenario.status != .served && scenario != .badAudit)
                precondition(local.status == scenario.status && audited == [0,1])
                disposition = local.status.rawValue
            } else if scenario == .badAudit && error is LiveError {
                disposition = "audit refused"
            } else if scenario == .laneFailure && error is HarnessError {
                precondition(called == [0] && published.isEmpty && inbox.idle)
                print("laneFailure refused before B")
                return
            } else { throw error }
            #else
            guard case LiveError.boundary = error else { throw error }
            disposition = "boundary"
            #endif
        }
        precondition(inbox.idle && directCalls == (scenario.offWindow ? 1 : 0))
        if let ticket { precondition(ticket.status == scenario.status && !ticket.cancel()) }
        precondition(published[0] == [UInt32](repeating: 10,count: 9))
        let skipped = !called.contains(1)
        if scenario.status == .served {
            precondition(disposition == "success")
            precondition(published[2] == (scenario.offWindow ? [151645] : [1,2,3,4,151645]))
        } else {
            precondition(disposition != "success" && published[2] == nil)
        }
        #if FIXED
        precondition(called == [0,1])
        #else
        precondition(skipped == (scenario.status != .served && scenario != .failedDuringB))
        if skipped {
            precondition(published[1] == nil)
            try agent(1) // control only, after recording the old host's actual exit
        }
        #endif
        precondition(published[1] == [UInt32](repeating: 11,count: 9) && inbox.idle)
        print("\(scenario) result=\(disposition) skipped_B=\(skipped) direct=\(directCalls)")
    }
}

for scenario in Scenario.allCases {
    #if !FIXED
    if [.badAudit, .laneFailure, .directDenied].contains(scenario) { continue }
    #endif
    try Fixture(scenario).run()
}

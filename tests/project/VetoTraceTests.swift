// Interpreted with the actual inbox, bridge and private C header.
typealias Evidence = [String: Any]

private func profile() throws {
    let env = ["OS_PROJECT_COMBINED_ACK": "1", "OS_PROJECT_WARM": "1",
               "OS_PROJECT_WARM_RING": "one", "OS_PROJECT_VETO": "recheck"]
    let args = ["probe","fixtures","8192","interactive","test","decode","8"]
    let valid = try VetoArm.parse(env, args)
    precondition(valid == .recheck)
    for field in env.keys {
        var bad = env
        bad[field] = nil
        boundaryFailure { _ = try VetoArm.parse(bad, args) }
        bad[field] = field == "OS_PROJECT_WARM_RING" ? "two" : "x"
        boundaryFailure { _ = try VetoArm.parse(bad, args) }
    }
    for (index, value) in [(2,"4096"),(3,"live"),(5,"deadline"),(6,"20")] {
        var bad = args
        bad[index] = value
        boundaryFailure { _ = try VetoArm.parse(env, bad) }
    }
}

private func trace() throws {
    let arm = try VetoArm.selected.get()
    for open in [true,false] {
        let bridge = DynamicBridge(TokenSink { _ in true }, request: { _ in false }, drain: { _,_,_ in })
        let t = DynamicTrace()
        let p = try t.ring.begin(bridge, accepting: open)
        let checked = open && arm == .recheck
        precondition(p.pointee.recheck == (checked ? 1 : 0))
        precondition(p.pointee.depth == (open ? 1 : 2))
        let clock = p.pointee.uptime_ns!
        var record = OscVetoStep()
        record.attempted_ns = clock()
        record.encoded_ns = clock()
        record.resolved_ns = clock()
        record.ordinal = 1
        record.rechecked = checked ? 1 : 0
        record.discarded = record.rechecked
        p.pointee.attempts[0] = record
        p.pointee.attempted = 1
        p.pointee.discarded = record.discarded
        p.pointee.committed = 1 - record.discarded
        p.pointee.initial.submitted = p.pointee.committed
        t.ring.finish(p)
        let data = try t.ring.evidence(slot: 0)
        let log = data["veto"] as! Evidence
        let step = (log["steps"] as! [Evidence])[0]
        precondition(step[checked ? "discarded_ns" : "committed_ns"] as? UInt64 == record.resolved_ns)
        precondition(JSONSerialization.isValidJSONObject(data))
    }
    let invalid = VetoLog()
    var context = OscDynamicContext()
    invalid.bind(&context, arm: arm)
    context.attempted = UInt32.max
    invalid.finish(&context)
    boundaryFailure { _ = try invalid.evidence() }
}

private func withdrawal() throws {
    for action in 0...6 {
        let e = Example(), inbox = e.inbox, outer = e.start()
        try inbox.requirePromptPoll(outer)
        _ = try inbox.poll(outer, rows: 128, layer: 40)
        precondition(inbox.deliver(outer, 4) == 1 && !inbox.pendingForDrain(outer))
        let receipt = e.sender.submit([2], limit: 2)
        // A positive hint still leaves the ticket unclaimed.
        precondition(inbox.pendingForDrain(outer) && receipt.status == .queued)
        switch action {
        case 0: precondition(receipt.cancel())
        case 1: precondition(inbox.revoke(e.user))
        case 2: precondition(inbox.cancel(outer))
        case 3: precondition(inbox.revoke(e.agent))
        default: break
        }
        if action == 2 || action == 3 {
            precondition(receipt.status == .deferred && !inbox.pendingForDrain(outer))
            precondition(inbox.deliver(outer, 5) == nil)
            noPublication(inbox, outer)
            inbox.release(outer, fallback: .failed)
            continue
        }
        let (_, claim) = try inbox.poll(outer, rows: 128, layer: 0)
        if action < 2 {
            precondition(claim == nil && receipt.status == (action == 0 ? .cancelled : .denied))
        } else {
            let chat = claim!
            precondition(chat === inbox.identify(receipt) && !inbox.pendingForDrain(outer))
            if action == 6 {
                try e.complete(chat)
            } else {
                if action == 4 { precondition(receipt.cancel()) }
                if action == 5 { precondition(inbox.revoke(e.user)) }
                precondition(inbox.deliver(chat, 7) == nil)
                noPublication(inbox, chat)
                inbox.release(chat, fallback: .failed)
            }
        }
        precondition(inbox.deliver(outer, 5) == 2)
        try inbox.publish(outer) {}
        inbox.release(outer, fallback: .failed)
        precondition(inbox.snapshot(outer)?.ids == [4,5])
    }
}

try profile()
try trace()
try withdrawal()
print("PASS arm, private C layout, active grant, queued and claimed withdrawal and resume")

import Foundation

// All IDs, principals and branch references are synthetic. No filesystem input.
private let common = Array(repeating: UInt32(77), count: 30660)
private let prompt = common + Array(repeating: UInt32(88), count: 2044)
private let privateIDs = Array(repeating: UInt32(99), count: 160)
private let answers = (151637...151643).map(UInt32.init)
private let names = ["agent0", "agent1", "foreground"]
private func inbox() -> LiveInbox {
    LiveInbox(scope: "synthetic", principals: names, publicIDs: common, vocab: 151936, context: 131072)!
}
private func issue(_ owner: LiveInbox, _ slot: Int) -> LiveGrant {
    owner.issue(scope: "synthetic", principal: names[slot], slot: slot)!
}

// Synchronization below fixes a before/after ordering, without a timing claim.
// No client operation is issued while the publication mutex is held.
private func external(_ expected: Bool = true, _ action: @escaping @Sendable () -> Bool) {
    let caller = ObjectIdentifier(Thread.current)
    let finished = DispatchSemaphore(value: 0)
    Thread.detachNewThread {
        must(ObjectIdentifier(Thread.current) != caller)
        must(action() == expected)
        finished.signal()
    }
    must(finished.wait(timeout:.now() + 3) == .success)
}
private func cancel(_ receipt: LiveReceipt, accepted: Bool = true) {
    external(accepted) { receipt.cancel() }
}
private func revoke(_ owner: LiveInbox, _ grant: LiveGrant) {
    external { owner.revoke(grant) }
}

private enum Fault: CaseIterable {
    case normal, withdrew, cancelFour, failFour, revokeFour, cancelReady, revokeReady
    case cancelAfter, revokeAfter, parentQueued, parentDuringChild, parentRevoked
    case parentBefore, parentAfter, alias, orphan, replaceSame, replaceNew

    var parentStatus: LiveStatus {
        switch self {
        case .parentQueued,.parentDuringChild,.parentBefore: return .cancelled
        case .parentRevoked: return .denied
        case .alias,.orphan,.replaceSame,.replaceNew: return .failed
        default: return .served
        }
    }
    var childStatus: LiveStatus {
        switch self {
        case .withdrew,.cancelFour,.cancelReady,.replaceSame: return .cancelled
        case .failFour,.alias,.orphan: return .failed
        case .revokeFour,.revokeReady,.replaceNew: return .denied
        case .parentQueued: return .deferred
        default: return .served
        }
    }
    var produced: Int {
        switch self {
        case .withdrew,.parentQueued,.alias,.orphan,.replaceSame,.replaceNew: return 0
        case .cancelFour,.failFour,.revokeFour: return 4
        default: return 7
        }
    }
}

private final class Leaf {
    let grant: LiveGrant?
    let ids: [UInt32]
    init(_ grant: LiveGrant? = nil, _ ids: [UInt32] = []) {
        self.grant = grant
        self.ids = ids
    }
}

private final class Trial {
    let host: OpaquePointer
    let at,cut: Int
    let fault: Fault
    let box = inbox()
    let trace = DynamicTrace()
    let window: InteractiveWindow
    let original = [Leaf(),Leaf(),Leaf()]
    var slots: [Leaf]
    var grantA, grantB, grantT: LiveGrant!
    var outer: LiveJob!
    var sender: LiveSender!
    var producer: InteractiveProducer!
    var sent: LiveReceipt!
    var replacement: LiveReceipt?
    var newGrant: LiveGrant?
    var attempts = 0, pickups = 0, children = 0

    init(_ host: OpaquePointer, _ at: Int, _ cut: Int, _ fault: Fault) {
        self.host = host
        self.at = at
        self.cut = cut
        self.fault = fault
        slots = original
        window = InteractiveWindow(.decode, at)
        grantA = issue(box,0)
        grantB = issue(box,1)
        grantT = issue(box,2)
        sender = box.sender(grantT)!
    }

    func prepare() throws {
        must(box.sender(grantA) == nil && box.sender(grantB) == nil)
        must(box.issue(scope: "synthetic", principal: names[2],slot:2) == nil)
        outer = box.prepare(grantA,prompt,limit:64,share:true)
        must(box.attach(window,to:outer))
        producer = InteractiveProducer(sender,ids:privateIDs,window:window)
        must(box.begin(outer))
        // An actual planner is external. Check exactly the full public-prefix case.
        must(!box.open(outer,matched:30659,step:2044,reserved:117964800))
        must(!box.open(outer,matched:30660,step:2044,reserved:0))
        must(box.open(outer,matched:30660,step:2044,reserved:117964800))
        try box.requirePromptPoll(outer)
        for layer in 1...39 { must(try box.poll(outer,rows:32703,layer:layer).1 == nil) }
        must(try box.poll(outer,rows:32704,layer:40).1 == nil)
    }

    func request(_ ordinal: Int) -> Bool {
        if ordinal == at {
            attempts += 1
            if attempts == 1 + 2 * (cut/10) {
                // Synthetic handoff point only. No production callback waits.
                window.token(ordinal)
                must(producer.finished(by: .now() + 3))
                let reply = producer.take(wait:false)!
                must(reply.separate && reply.receipt.status == .queued)
                must(producer.take(wait:false) == nil)
                sent = reply.receipt
            }
        }
        return box.pendingForDrain(outer) && trace.request(ordinal)
    }

    func commit(_ job: LiveJob, _ g: LiveGrant) throws {
        let old = slots[job.slot]
        let candidate = Leaf(g,box.snapshot(job)!.ids)
        try withExtendedLifetime(old) {
            try box.publish(job) { slots[job.slot] = candidate }
        }
    }

    func blocked(_ job: LiveJob) {
        let old = slots[job.slot]
        do {
            try box.publish(job) { slots[job.slot] = Leaf() }
            must(false)
        } catch is CancellationError {} catch { must(false) }
        must(old === slots[job.slot])
    }

    func child(_ ticket: LiveJob) throws {
        children += 1
        defer { box.release(ticket,fallback:.failed) }
        must(ticket.slot == 2 && ticket.shareable == 0 && ticket.prompt == privateIDs)
        let sink = TokenSink { [self] id in
            guard let n = box.deliver(ticket,id) else { return false }
            if n == 4 {
                switch fault {
                case .cancelFour: cancel(sent)
                case .failFour: let client = sent!; external { client.failConsumer() }
                case .revokeFour: revoke(box,grantT)
                case .parentDuringChild: cancel(box.receipt(outer)!)
                default: break
                }
            }
            return box.running(ticket) && !ticket.stops.contains(id)
        }
        let ok = withExtendedLifetime(sink) {
            child_cpu(host,ticket.prompt,ticket.prompt.count,fault == .alias,
                      { p,id in Unmanaged<TokenSink>.fromOpaque(p!).takeUnretainedValue().push(id) },
                      Unmanaged.passUnretained(sink).toOpaque())
        }
        if !ok {
            must(fault == .alias && sent.delivered.isEmpty)
            throw LiveError.boundary
        }
        if fault == .cancelReady { cancel(sent) }
        if fault == .revokeReady { revoke(box,grantT) }
        if !box.running(ticket) { blocked(ticket); return }
        try commit(ticket,grantT)
        if fault == .cancelAfter { cancel(sent,accepted:false) }
        if fault == .revokeAfter { revoke(box,grantT) }
    }

    func after(_ n: Int,_ count: Int,_ resume: Bool) throws {
        must(n == at && n == count && resume && sent.status == .queued)
        if fault == .parentQueued {
            cancel(box.receipt(outer)!)
            throw CancellationError()
        }
        try trace.drain(request:n,delivered:count,resumable:resume,
                        count:box.snapshot(outer)!.ids.count,continuing:true,limit:64)
        if fault == .withdrew || fault == .replaceSame { cancel(sent) }
        if fault == .replaceNew {
            revoke(box,grantT)
            newGrant = issue(box,2)
        }
        if fault == .replaceSame || fault == .replaceNew {
            let next = box.sender(newGrant ?? grantT!)!
            replacement = next.submit(privateIDs,limit:64,stops:InteractiveProducer.stops)
            must(replacement?.status == .queued)
        }
        if let t = try box.poll(outer,rows:32704,layer:0).1 {
            pickups += 1
            // Extra CPU-only policy. The actual reader treats the earlier
            // notification as a hint, not a commitment to any particular sender.
            guard box.identify(sent) === t else {
                must(replacement.map { box.identify($0) === t } == true)
                throw LiveError.boundary
            }
            if fault == .orphan { throw LiveError.boundary }
            try child(t)
        }
        if fault == .parentRevoked { revoke(box,grantA) }
        guard box.running(outer) else { throw CancellationError() }
        trace.resumeTime = DispatchTime.now().uptimeNanoseconds
    }

    func drive() throws -> Bool {
        let bridge = DynamicBridge(TokenSink { [self] id in
            guard box.deliver(outer,id) != nil else { return false }
            return box.running(outer)
        }, request: request, drain: after)
        let ptr = try trace.ring.begin(bridge,accepting:box.polling(outer))
        defer { trace.ring.finish(ptr) }
        must(ptr.pointee.retain_cut == 1 && ptr.pointee.split == 1 && ptr.pointee.depth == 1)
        must(ptr.pointee.receiver == Unmanaged.passUnretained(bridge).toOpaque())
        let ok = withExtendedLifetime(bridge) {
            drive_cpu(host,prompt,prompt.count,UInt32(cut),UInt32(at),ptr,
                      { p,id in Unmanaged<DynamicBridge>.fromOpaque(p!).takeUnretainedValue().sink.push(id) },
                      { p,k in Unmanaged<DynamicBridge>.fromOpaque(p!).takeUnretainedValue().request(Int(k)) },
                      { p,k,n,r in Unmanaged<DynamicBridge>.fromOpaque(p!).takeUnretainedValue().after(Int(k),Int(n),r) })
        }
        must((bridge.error == nil) == ok)
        let out = box.snapshot(outer)!.ids
        must(verify_cpu(host,out,out.count,ok))
        return ok
    }

    func evidence(_ resumed: Bool) throws {
        let log = try trace.ring.evidence(slot:0)
        let veto = log["veto"] as! Evidence
        let rows = veto["steps"] as! [Evidence]
        must(rows.count == (resumed ? 64 : at))
        let carries = rows.compactMap { $0["carry"] as? Evidence }
        must(carries.count == (resumed ? 2 : 1))
        let saved = carries[0]
        must(saved["saved_layers"] as? UInt32 == UInt32(cut))
        must(saved["saved_bytes"] as? UInt32 == UInt32(20480+cut*1152))
        must((saved["carry_ns"] as! UInt64) >= trace.requestTime!)
        must(rows[at-1]["discarded_ns"] as! UInt64 >= (saved["carry_ns"] as! UInt64))
        if resumed {
            let take = carries[1]
            must(take["restored_layers"] as? UInt32 == UInt32(cut))
            must(take["checked_bytes"] as? UInt32 == UInt32(cut*1152))
            must(take["private_entry"] as? UInt32 == UInt32(children))
            must(take["carry_ns"] as! UInt64 >= trace.resumeTime!)
            must(rows[at]["ordinal"] as? UInt32 == UInt32(at))
        }
        must(JSONSerialization.isValidJSONObject(log))
    }

    func nextWindow() throws {
        let old = box.identify(sent)!
        let oldStatus = sent.status
        if newGrant == nil {
            _ = box.revoke(grantT)
            newGrant = issue(box,2)
        }
        must(newGrant! !== grantT && sent.delivered.isEmpty && box.sender(grantT) == nil)
        let b = box.prepare(grantB,prompt,limit:64,share:true)
        must(box.begin(b) && box.open(b,matched:30660,step:2044,reserved:117964800))
        // This is an open window, so denial cannot be explained by a closed window.
        must(sender.submit(privateIDs,limit:64).status == .denied)
        let fresh = box.sender(newGrant!)!.submit(privateIDs,limit:64)
        must(fresh.status == .queued && fresh.delivered.isEmpty)
        must(!sent.cancel() && !sent.failConsumer() && !box.revoke(grantT))
        must(sent.status == oldStatus && box.deliver(old,27) == nil)
        blocked(old)
        box.release(old,fallback:.failed)
        must(fresh.status == .queued)
        let t = try box.poll(b,rows:32703,layer:1).1!
        must(t === box.identify(fresh) && t !== old)
        must(box.deliver(t,41) == 1 && fresh.delivered == [41] && sent.delivered.isEmpty)
        must(fresh.cancel())
        blocked(t)
        box.release(t,fallback:.failed)
        must(box.cancel(b))
        box.release(b,fallback:.failed)
        must(box.idle && original[1] === slots[1])
        box.close()
        must(fresh.delivered.isEmpty && box.sender(newGrant!) == nil)
    }

    func run() throws {
        try prepare()
        let ok = try drive()
        try evidence(ok)
        if ok {
            if fault == .parentBefore { cancel(box.receipt(outer)!) }
            if box.running(outer) { try commit(outer,grantA) }
            else { blocked(outer) }
            if fault == .parentAfter { cancel(box.receipt(outer)!,accepted:false) }
        }
        box.release(outer,fallback:.failed)
        producer.abortAndJoin()
        let parent = box.snapshot(outer)!
        let child = box.snapshot(box.identify(sent)!)!
        must(box.idle && parent.status == fault.parentStatus && child.status == fault.childStatus)
        must(child.ids == Array(answers.prefix(fault.produced)) && child.times.count == child.ids.count)
        must(parent.ids.count == (ok ? 64 : at))
        must(sent.delivered == (child.status == .denied || fault == .revokeAfter ? [] : child.ids))
        if fault == .replaceSame || fault == .replaceNew {
            must(replacement?.status == .failed && replacement?.delivered.isEmpty == true && children == 0)
        }
        must(pickups == (fault == .parentQueued || fault == .withdrew ? 0 : 1))
        must(children == (fault.produced > 0 || fault == .alias ? 1 : 0))
        must(!sent.cancel() && !box.cancel(outer) && box.deliver(outer,1) == nil)
        let preserved = slots
        must(slots[1] === original[1])
        if parent.status == .served {
            must(slots[0].grant === grantA && slots[0].ids == parent.ids)
        } else { must(slots[0] === original[0]) }
        if child.status == .served {
            must(slots[2].grant === grantT && slots[2].ids == answers)
        } else { must(slots[2] === original[2]) }
        try nextWindow()
        must(zip(preserved,slots).allSatisfy { $0 === $1 })
    }
}

private func negative() {
    let a=inbox(),b=inbox()
    let g=issue(a,2)
    must(a.issue(scope:"other",principal:names[1],slot:1) == nil)
    must(a.issue(scope:"synthetic",principal:names[2],slot:1) == nil)
    must(b.sender(g) == nil && !b.revoke(g))
    let wrong=b.prepare(g,privateIDs,limit:64,share:false)
    must(b.snapshot(wrong)?.status == .denied && a.snapshot(wrong) == nil)
    must(a.snapshot(a.prepare(g,privateIDs,limit:64,share:true))?.status == .denied)
    let revoked = a.sender(g)!.submit(privateIDs,limit:64)
    must(revoked.status == .deferred && b.identify(revoked) == nil)
    let badOwner = issue(a,0)
    var edited = prompt
    edited[30659] += 1
    must(a.snapshot(a.prepare(badOwner,edited,limit:64,share:true))?.status == .denied)
    let current = a.prepare(badOwner,prompt,limit:64,share:true)
    must(a.begin(current) && a.open(current,matched:30660,step:2044,reserved:117964800))
    for ids in [[],[151936],Array(repeating:1,count:2049)] as [[UInt32]] {
        must(a.sender(g)!.submit(ids,limit:64).status == .denied)
    }
    must(a.sender(g)!.submit(privateIDs,limit:257).status == .denied)
    let live = a.sender(g)!.submit(privateIDs,limit:64)
    must(live.status == .queued)
    must(a.sender(g)!.submit(privateIDs,limit:64).status == .deferred)
    a.close()
    must(live.status == .denied && a.snapshot(current)?.status == .denied)
    a.release(current,fallback:.failed)
    must(a.idle && a.issue(scope:"synthetic",principal:names[2],slot:2) == nil)
}

private func invalidTrace() throws {
    let bridge = DynamicBridge(TokenSink { _ in false },request:{ _ in false },drain:{ _,_,_ in })
    let trace = WarmTrace()
    let input = try trace.begin(bridge,accepting:true)
    input.pointee.attempted = input.pointee.capacity + 1
    trace.finish(input)
    do { _ = try trace.evidence(slot:0); must(false) }
    catch LiveError.boundary {}
    do { _ = try trace.begin(bridge,accepting:true); must(false) }
    catch LiveError.boundary {}
    let quiet = WarmTrace()
    let noWindow = try quiet.begin(bridge,accepting:false)
    must(noWindow.pointee.depth == 2 && noWindow.pointee.retain_cut == 0 &&
         noWindow.pointee.split == 0 && noWindow.pointee.recheck == 0)
    quiet.finish(noWindow)
    _ = try quiet.evidence(slot:0)
}

@main
enum Probe {
    static func main() throws {
        layout()
        negative()
        try invalidTrace()
        let host=make_cpu()!
        defer { drop_cpu(host) }
        let at=Int(CommandLine.arguments[6])!
        var n=0,served=0,commits=0,swaps=0
        for cut in [10,20,30] {
            for f in Fault.allCases {
                try Trial(host,at,cut,f).run()
                n+=1
                if f.parentStatus == .served { commits+=1 }
                if f.childStatus == .served { served+=1 }
                if f == .replaceSame || f == .replaceNew { swaps+=1 }
            }
        }
        let counts=["ordinal":at,"cases":n,"outer_commits":commits,
                    "chat_commits":served,"substitutions_blocked_by_test":swaps]
        print(String(decoding:try JSONSerialization.data(withJSONObject:counts,options:[.sortedKeys]),as:UTF8.self))
    }
}

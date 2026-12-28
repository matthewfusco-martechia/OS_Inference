// Feed after LiveInbox.swift to the Swift interpreter. No device, model,
// credentials, framework checkout, files containing user IDs or test doubles
// for the synchronization primitive.
import Foundation

private final class Bag<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var contents: [T] = []
    func add(_ value: T) { lock.withLock { contents.append(value) } }
    var all: [T] { lock.withLock { contents } }
}

private struct Example: Sendable {
    let inbox: LiveInbox
    let agent, user: LiveGrant
    let sender: LiveSender
    let scope = "owner-é"
    init(cap: Int = 0) {
        let gate = LiveInbox(scope: scope, principals: ["first", "second", "user"],
                             publicIDs: Array(repeating: 1, count: cap), vocab: 128, context: 131072)!
        inbox = gate
        agent = gate.issue(scope: scope, principal: "first", slot: 0)!
        user = gate.issue(scope: scope, principal: "user", slot: 2)!
        sender = gate.sender(user)!
    }
    func start(_ n: Int = 128, width: Int = 0, matched: Int = 0) -> LiveJob {
        let m = inbox.prepare(agent, Array(repeating: 1, count: n), limit: 2, share: matched != 0)
        precondition(inbox.begin(m) && !inbox.begin(m))
        precondition(!inbox.open(m, matched: matched, step: width, reserved: 0))
        precondition(!inbox.open(m, matched: matched, step: width + 1, reserved: 4096))
        precondition(inbox.open(m, matched: matched, step: width, reserved: 4096))
        precondition(!inbox.open(m, matched: matched, step: width, reserved: 4096))
        return m
    }
    func complete(_ m: LiveJob) throws {
        precondition(inbox.deliver(m, 4) == 1 && inbox.deliver(m, 5) == 2)
        try inbox.publish(m) {}
        precondition(inbox.snapshot(m)?.status == .served && !inbox.cancel(m))
        inbox.release(m, fallback: .failed)
    }
}

private func boundaryFailure(_ op: () throws -> Void) {
    do { try op(); preconditionFailure("invalid boundary accepted") }
    catch LiveError.boundary {}
    catch { preconditionFailure("unexpected error") }
}
private func noPublication(_ inbox: LiveInbox, _ m: LiveJob) {
    do { try inbox.publish(m) { preconditionFailure("late write") }; preconditionFailure("late commit") }
    catch is CancellationError {}
    catch { preconditionFailure("unexpected error") }
}

private func permissions() throws {
    let e = Example(cap: 6144), other = Example()
    let g = e.inbox
    precondition(!g.revoke(other.agent) && g.sender(e.agent) == nil)
    precondition(g.issue(scope: "owner-e\u{301}", principal: "second", slot: 1) == nil)
    precondition(g.issue(scope: e.scope, principal: "first", slot: 1) == nil)
    precondition(g.issue(scope: e.scope, principal: "first", slot: 0) == nil)
    precondition(g.issue(scope: e.scope, principal: "second", slot: 1) != nil)
    precondition(g.snapshot(g.submit(other.user, [2], limit: 1))?.status == .denied)
    precondition(g.snapshot(g.submit(e.agent, [2], limit: 1))?.status == .denied)
    precondition(e.sender.submit([1], limit: 1).status == .deferred)
    for ids: [UInt32] in [[], [128], Array(repeating: 5, count: 2049)] {
        precondition(e.sender.submit(ids, limit: 1).status == .denied)
    }
    for n in [Int.min, -1, 0, 257, Int.max] {
        precondition(e.sender.submit([1], limit: n).status == .denied)
    }
    var prompt = [UInt32](repeating: 1, count: 8192)
    for index in [0, 2047, 6143] {
        prompt[index] = 2
        precondition(g.snapshot(g.prepare(e.agent, prompt, limit: 1, share: true))?.status == .denied)
        prompt[index] = 1
    }
    let changedWidth = prompt + [UInt32](repeating: 3, count: 32)
    precondition(g.snapshot(g.prepare(e.agent, changedWidth, limit: 1, share: true))?.status == .denied)
    let m = g.prepare(e.agent, prompt, limit: 1, share: true)
    precondition(!other.inbox.begin(m) && other.inbox.snapshot(m) == nil)
    precondition(!other.inbox.cancel(m) && g.begin(m))
    g.release(m, fallback: .deferred)
    precondition(g.snapshot(m)?.status == .deferred && !g.begin(m))
    let stopped = g.prepare(e.user, [3], limit: 64, share: false, stops: [31])
    precondition(g.begin(stopped) && g.deliver(stopped, 8) == 1)
    boundaryFailure { try g.publish(stopped) {} }
    precondition(g.deliver(stopped, 31) == 2 && g.deliver(stopped, 1) == nil)
    try g.publish(stopped) {}
    let receipt = g.receipt(stopped)!
    precondition(receipt.delivered == [8,31] && g.revoke(e.user) && receipt.delivered.isEmpty)
    precondition(g.issue(scope: e.scope, principal: "user", slot: 2) != nil)
    precondition(e.sender.submit([2], limit: 4).status == .denied)
}

private func boundaries() throws {
    for (n, cap, w) in [(8192,6144,2048), (32704,30660,2044)] {
        for start in [0, cap] {
            let e = Example(cap: cap), g = e.inbox
            let m = e.start(n, width: w, matched: start)
            boundaryFailure { _ = try g.poll(m, rows: n, layer: 0) }
            boundaryFailure { _ = try g.poll(m, rows: start + w, layer: 2) }
            for base in stride(from: start, to: n - 1, by: w) {
                let end = min(n - 1, base + w)
                boundaryFailure { _ = try g.poll(m, rows: end - 1, layer: 1) }
                for i in 1...39 {
                    let (_, job) = try g.poll(m, rows: end, layer: i)
                    precondition(job == nil)
                    boundaryFailure { _ = try g.poll(m, rows: end, layer: i) }
                }
            }
            let c = e.sender.submit([1], limit: 8)
            let (_, claimed) = try g.poll(m, rows: n, layer: 0)
            precondition(claimed === g.identify(c) && c.status == .running)
            precondition(e.sender.submit([3], limit: 2).status == .deferred)
            for i in 1...4 { precondition(g.deliver(claimed!, 3) == i) }
            precondition(c.failConsumer() && !c.cancel())
            precondition(g.deliver(claimed!, 1) == nil)
            noPublication(g, claimed!)
            g.release(claimed!, fallback: .failed)
            try e.complete(m)
        }
    }
}

private func boundedQueue() throws {
    let e = Example(), g = e.inbox
    let m = e.start(8192, width: 2048)
    let (first, empty) = try g.poll(m, rows: 2048, layer: 1)
    precondition(empty == nil)
    let receipts = Bag<LiveReceipt>()
    DispatchQueue.concurrentPerform(iterations: 64) { _ in receipts.add(e.sender.submit([3], limit: 2)) }
    let all = receipts.all
    precondition(all.filter { $0.status == .deferred }.count == 63)
    precondition(all.first { $0.status == .queued }!.cancel())
    let chat = e.sender.submit([5], limit: 2)
    let (second, accepted) = try g.poll(m, rows: 2048, layer: 2)
    let request = accepted!
    let snapshot = g.snapshot(request)!
    precondition(snapshot.received >= first.time && snapshot.received <= second.time && snapshot.begin == second.time)
    precondition(g.cancel(m) && g.running(request))
    try e.complete(request)
    precondition(chat.status == .served && chat.delivered == [4,5] && !chat.cancel())
    noPublication(g, m)
    g.release(m, fallback: .failed)
    let next = e.start()
    let waiting = e.sender.submit([2], limit: 2)
    g.close()
    precondition(waiting.status == .denied && chat.delivered.isEmpty)
    noPublication(g, next)
    precondition(g.issue(scope: e.scope, principal: "first", slot: 0) == nil)
}

private func races() throws {
    for i in 0..<200 {
        let e = Example(), g = e.inbox
        let m = g.prepare(e.user, [2], limit: 1, share: false)
        precondition(g.begin(m) && g.deliver(m, 5) == 1)
        let writes = Bag<Int>()
        DispatchQueue.concurrentPerform(iterations: 2) { k in
            if k == 0 { try? g.publish(m) { writes.add(1) } }
            else if i.isMultiple(of: 2) { g.cancel(m) }
            else { g.revoke(e.user) }
        }
        let state = g.snapshot(m)!
        precondition(state.status.terminal && writes.all.count == (state.status == .served ? 1 : 0))
        noPublication(g, m)
        g.release(m, fallback: .failed)
        let second = Example(), inbox = second.inbox
        let outer = second.start(), requests = Bag<LiveJob>(), answers = Bag<LiveReceipt>()
        DispatchQueue.concurrentPerform(iterations: 2) { k in
            if k == 0 {
                if let ticket = try! inbox.poll(outer, rows: 128, layer: 0).1 { requests.add(ticket) }
            } else { answers.add(second.sender.submit([1], limit: 1)) }
        }
        let answer = answers.all[0]
        if let ticket = requests.all.first {
            precondition(answer.status == .running && inbox.identify(answer) === ticket && answer.cancel())
            inbox.release(ticket, fallback: .failed)
        } else { precondition(answer.status == .deferred) }
        try second.complete(outer)
    }
}

try permissions()
try boundaries()
try boundedQueue()
try races()
print("PASS grant binding, four physical schedules, 64 competing senders, 400 publication and drain races")

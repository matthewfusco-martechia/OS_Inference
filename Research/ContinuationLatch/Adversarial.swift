// Supplemental CPU checks compiled alongside the temporary Trial source.
import Foundation

private struct Window {
    let box: LiveInbox
    let a,chat: LiveGrant
    let outer: LiveJob
    let sender: LiveSender
    init(waitForPrompt: Bool = false) throws {
        box = inbox()
        a = issue(box,0)
        chat = issue(box,2)
        sender = box.sender(chat)!
        outer = try openActor(box,a,promptDone:!waitForPrompt)
    }
    func request() -> LiveReceipt {
        let first = sender.submit(privateIDs,limit:64)
        must(first.status == .queued)
        return first
    }
    func hint() {
        for _ in 0..<4 { must(box.pendingForDrain(outer)) }
    }
    func finish(_ item: LiveJob?) {
        if let item { box.release(item,fallback:.failed) }
        box.release(outer,fallback:.failed)
        must(box.idle)
    }
}

private func openActor(_ box: LiveInbox,_ owner: LiveGrant,promptDone: Bool = true) throws -> LiveJob {
    let job=box.prepare(owner,prompt,limit:64,share:true)
    must(box.begin(job) && box.open(job,matched:30660,step:2044,reserved:117964800))
    try box.requirePromptPoll(job)
    if promptDone {
        for k in 1...39 { must(try box.poll(job,rows:32703,layer:k).1 == nil) }
        must(try box.poll(job,rows:32704,layer:40).1 == nil)
        must(box.deliver(job,123) == 1)
    }
    return job
}

private func endTicket(_ index: Int, _ w: Window, _ receipt: LiveReceipt) -> LiveSender {
    switch index {
    case 0:
        must(receipt.cancel() && receipt.status == .cancelled)
    case 1:
        must(receipt.failConsumer() && receipt.status == .failed)
    default:
        must(w.box.revoke(w.chat) && receipt.status == .denied)
        let fresh = issue(w.box,2)
        must(w.sender.submit(privateIDs,limit:64).status == .denied)
        return w.box.sender(fresh)!
    }
    return w.sender
}

private func preHintAndLate() throws {
    // Neither an empty hint nor an early cancellation commits the opportunity.
    for reason in 0..<3 {
        let w=try Window()
        let first=w.request()
        let next=endTicket(reason,w,first)
        must(!w.box.pendingForDrain(w.outer))
        let second=next.submit(privateIDs,limit:64)
        must(second.status == .queued)
        if reason != 0 { w.hint() } // reason zero first arrives at the terminal poll
        let picked=try w.box.poll(w.outer,rows:32704,layer:0).1!
        must(w.box.identify(second) === picked && w.box.identify(first) !== picked)
        must(w.box.deliver(picked,119)==1 && second.delivered == [119])
        must(!first.cancel() && !first.failConsumer() && second.cancel())
        w.finish(picked)
    }
    for end in [1,40] {
        let w=try Window(waitForPrompt:true)
        if end==40 { for i in 1...39 { must(try w.box.poll(w.outer,rows:32703,layer:i).1 == nil) } }
        let before=w.request()
        must(!w.box.pendingForDrain(w.outer))
        let picked=try w.box.poll(w.outer,rows:end==1 ? 32703:32704,layer:end).1!
        must(w.box.identify(before) === picked && before.cancel())
        w.finish(picked)
    }
}

private func withdrawn() throws {
    for reason in 0..<3 {
        let w=try Window()
        let r=w.request()
        w.hint()
        let next=endTicket(reason,w,r)
        must(!w.box.pendingForDrain(w.outer) && w.box.polling(w.outer))
        // Malformed poll must not reopen this grant or lose the withdrawn state.
        do { _=try w.box.poll(w.outer,rows:32703,layer:0); must(false) }
        catch LiveError.boundary {}
        must(next.submit([],limit:64).status == .denied)
        DispatchQueue.concurrentPerform(iterations:32) { i in
            let ids=i%2==0 ? privateIDs : Array(repeating:UInt32(i),count:160)
            let retry=next.submit(ids,limit:64)
            must(retry.status == .deferred && retry.delivered.isEmpty && !retry.cancel())
            let attempt=w.box.identify(retry)!
            must(w.box.snapshot(attempt)!.begin == nil && w.box.deliver(attempt,42) == nil)
        }
        must(w.box.snapshot(w.outer)!.ids == [123])
        must(try w.box.poll(w.outer,rows:32704,layer:0).1 == nil)
        must(!w.box.polling(w.outer) && next.submit(privateIDs,limit:64).status == .deferred)
        w.finish(nil)
    }
}

private func newEpoch() throws {
    for keep in [true,false] {
        for action in 0..<3 {
            let w=try Window()
            let r=w.request()
            w.hint()
            if !keep { must(r.cancel()) }
            if action==0 { must(w.box.cancel(w.outer)) }
            if action==1 { must(w.box.revoke(w.a)) }
            w.finish(nil)
            must(r.status == (keep ? .deferred : .cancelled))
            let owner=action==1 ? issue(w.box,0) : w.a
            // Reopen even the same slot, owner, token IDs and signal ordinal.
            let current=try openActor(w.box,owner)
            let live=w.request()
            must(w.box.pendingForDrain(current))
            must(!w.box.pendingForDrain(w.outer) && !w.box.cancel(w.outer) && !r.cancel())
            w.box.release(w.outer,fallback:.failed)
            do { _=try w.box.poll(w.outer,rows:32704,layer:0); must(false) }
            catch is CancellationError {}
            must(live.status == .queued && w.box.pendingForDrain(current))
            let claim=try w.box.poll(current,rows:32704,layer:0).1!
            must(claim === w.box.identify(live) && claim !== w.box.identify(r))
            must(live.cancel())
            w.box.release(claim,fallback:.failed)
            w.box.release(current,fallback:.failed)
            must(w.box.idle)
        }
    }
}

private func race(_ reason: Int) throws {
    let w=try Window()
    let original=w.request()
    w.hint()
    let join=DispatchSemaphore(value:0)
    Thread.detachNewThread {
        let after=endTicket(reason,w,original)
        must(after.submit(privateIDs,limit:64).status == .deferred)
        join.signal()
    }
    let picked=try w.box.poll(w.outer,rows:32704,layer:0).1
    must(join.wait(timeout:.now()+3) == .success)
    // Either cancellation or pickup may linearize first.
    if let picked {
        must(picked === w.box.identify(original))
        must(w.box.deliver(picked,88) == nil)
    }
    must(original.status.terminal && original.delivered.isEmpty)
    w.finish(picked)
}

private func releaseAndClose() throws {
    let w=try Window()
    weak var held: LiveJob?
    autoreleasepool {
        let original=w.request()
        held=w.box.identify(original)
        w.hint()
        must(original.cancel())
    }
    // Only the payload-free withdrawn case should remain here.
    must(held == nil && w.sender.submit(privateIDs,limit:64).status == .deferred)
    must(try w.box.poll(w.outer,rows:32704,layer:0).1 == nil)
    w.finish(nil)
    let locked=try Window()
    let ticket=locked.request()
    locked.hint()
    locked.box.close()
    must(ticket.status == .denied && locked.sender.submit(privateIDs,limit:64).status == .denied)
    must(!locked.box.pendingForDrain(locked.outer))
    locked.finish(nil)
}

private func adversarial() throws -> [String:Int] {
    try preHintAndLate()
    try withdrawn()
    try newEpoch()
    try releaseAndClose()
    for i in 0..<24 { try race(i%3) }
    return ["early_or_late":5,"withdrawal_windows":3,"retries_deferred":96,
            "reopenings":6,"lifetime_or_close":2,"drain_races":24,
            "state_stride":LiveInbox.cpuHintStride]
}

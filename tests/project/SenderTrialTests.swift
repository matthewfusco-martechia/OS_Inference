// Invoked by check_sender_trial.sh with the actual sender, inbox and transfer.
typealias Evidence = [String: Any]
struct EngineError: Error { init(_ message: String) {} }
func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

private func reject(_ f: () throws -> Void) {
    do { try f(); preconditionFailure("accepted invalid diagnostic") }
    catch LiveError.boundary {}
    catch { preconditionFailure("unexpected error") }
}

private func exercise(_ status: LiveStatus) throws {
    let mode = status.rawValue
    let args = ["probe","fixtures","8192","interactive","sender-8192-\(mode)","decode","8"]
    let env = ["OS_PROJECT_WARM": "1", "OS_PROJECT_COMBINED_ACK": "1", "OS_PROJECT_WARM_RING": "one",
               "OS_PROJECT_VETO": "recheck", "OS_PROJECT_SENDER_DEVICE": mode]
    let disabled = try SenderTrial.select([:],args)
    precondition(disabled == nil)
    for field in env.keys {
        var bad = env
        bad[field] = "unknown"
        reject { _ = try SenderTrial.select(bad,args) }
    }
    for field in 2...6 {
        var bad = args
        bad[field] = "unexpected"
        reject { _ = try SenderTrial.select(env,bad) }
    }
    let trial = try SenderTrial.select(env,args)!
    let box = LiveInbox(scope:"s",principals:["a","b","t"],publicIDs:[],vocab:151936,context:131072)!
    let a = box.issue(scope:"s",principal:"a",slot:0)!
    let t = box.issue(scope:"s",principal:"t",slot:2)!
    let window = InteractiveWindow(.decode,8)
    let producer = InteractiveProducer(box.sender(t)!,ids:[13,14],window:window)
    let parent = box.prepare(a,[1],limit:9,share:false)
    precondition(box.attach(window,to:parent) && box.begin(parent))
    precondition(box.open(parent,matched:0,step:0,reserved:4096))
    try box.requirePromptPoll(parent)
    _ = try box.poll(parent,rows:1,layer:40)
    for i in 1...8 {
        precondition(box.deliver(parent,7)==i)
        window.token(i)
    }
    precondition(producer.finished(by: .now()+2))
    let (_,claim) = try box.poll(parent,rows:1,layer:0)
    let job = claim!
    for i in 1...(status == .served ? 7 : 4) {
        precondition(box.deliver(job,i == 7 ? 151645 : 3) == i)
        try trial.delivered(box,job,i)
    }
    if status == .served {
        try box.publish(job) {}
    } else {
        precondition(box.deliver(job,9) == nil)
        reject { try trial.delivered(box,job,5) }
        do { try box.publish(job) { fatalError("published a lost chat") }; fatalError() }
        catch is CancellationError {}
    }
    box.release(job,fallback:.failed)
    precondition(box.deliver(parent,7) == 9)
    try box.publish(parent) {}
    box.release(parent,fallback:.failed)
    trial.early = producer.take(wait:false)
    trial.taken = now()
    trial.producers = 1
    trial.agents = [0,1]
    let published = status == .served
    let row = try trial.proof(box,published:published)
    precondition(row["status"] as? String == mode && JSONSerialization.isValidJSONObject(row))
    reject { _ = try trial.proof(box,published:!published) }
    trial.direct = 1
    reject { _ = try trial.proof(box,published:published) }
    trial.direct = 0
    trial.agents = [0]
    reject { _ = try trial.proof(box,published:published) }
    print("PASS \(mode) proof, disabled mode, live sender and terminal publication")
}

for status in [LiveStatus.served,.cancelled,.failed] { try exercise(status) }

// Model-free Swift interpreter. Use the actual private C layout.
typealias Evidence = [String: Any]

private func mustReject(_ f: () throws -> Void) {
    do { try f(); fatalError("Accepted an invalid warm plan") }
    catch LiveError.boundary {}
    catch { fatalError("Unexpected error") }
}

private func settings() throws {
    var env = ["OS_PROJECT_COMBINED_ACK": "1"]
    let none = try WarmMode.parse(env, command: "interactive")
    precondition(none == nil)
    env["OS_PROJECT_WARM_RING"] = "one"
    mustReject { _ = try WarmMode.parse(env, command: "interactive") }
    env["OS_PROJECT_WARM"] = "1"
    for mode in ["one", "two"] {
        env["OS_PROJECT_WARM_RING"] = mode
        let chosen = try WarmMode.parse(env, command: "interactive")
        precondition(chosen?.rawValue == mode)
        mustReject { _ = try WarmMode.parse(env, command: "dynamic") }
    }
    for key in env.keys {
        var bad = env
        bad[key] = "0"
        mustReject { _ = try WarmMode.parse(bad, command: "interactive") }
        bad[key] = nil
        mustReject { _ = try WarmMode.parse(bad, command: "interactive") }
    }
}

private func depths() throws {
    let bridge = DynamicBridge(TokenSink { $0 == 77 }, request: { _ in true }, drain: { _, _, _ in })
    let expected = ProcessInfo.processInfo.environment["OS_PROJECT_WARM_RING"] == "one" ? 1 : 2
    for open in [true, false] {
        let trace = DynamicTrace(), target = open ? expected : 2
        let ptr = try trace.ring.begin(bridge, accepting: open)
        mustReject { _ = try trace.ring.evidence(slot: 0) }
        mustReject { _ = try trace.ring.begin(bridge, accepting: open) }
        precondition(ptr.pointee.depth == target && trace.ring.depth == target)
        let sink = Unmanaged<DynamicBridge>.fromOpaque(ptr.pointee.receiver).takeUnretainedValue()
        precondition(sink === bridge && sink.sink.push(77))
        precondition(trace.request(8))
        let k = target == 1 ? 8 : 9
        let wrong = target == 1 ? 9 : 8
        mustReject {
            try trace.drain(request: 8, delivered: wrong, resumable: true,
                            count: wrong, continuing: true, limit: 64)
        }
        try trace.drain(request: 8, delivered: k, resumable: true, count: k, continuing: true, limit: 64)
        ptr.pointee.initial.waited = UInt32(k - 1)
        ptr.pointee.resumed.max_inflight = 2
        trace.ring.finish(ptr)
        let row = try trace.ring.evidence(slot: 0)
        precondition((row["initial"] as? [String: UInt32])?["waited"] == UInt32(k - 1))
        precondition((row["resumed"] as? [String: UInt32])?["max_inflight"] == 2)
    }
}

try settings()
try depths()
print("PASS warm mode, C bridge ownership, drain checks and counter transfer")

// Interpret after LiveInboxTests.swift and DynamicDecode.swift. Use the
// actual lightweight TokenSink declaration without the tokenizer module.
private func promptReady() throws {
    for (n, width, shared) in [(8192, 2048, 6144), (32704, 2044, 30660)] {
        for early in [true, false] {
            let e = Example(cap: shared), g = e.inbox
            let m = e.start(n, width: width, matched: shared)
            try g.requirePromptPoll(m)
            boundaryFailure { try g.requirePromptPoll(m) }
            boundaryFailure { _ = try g.poll(m, rows: n, layer: 40) }
            for layer in 1...39 { _ = try g.poll(m, rows: n - 1, layer: layer) }
            boundaryFailure { _ = try g.poll(m, rows: n, layer: 0) }
            boundaryFailure { _ = try g.poll(m, rows: n - 1, layer: 40) }
            var ticket = early ? e.sender.submit([7], limit: 2) : nil
            precondition(!g.pendingForDrain(m))
            var (_, claimed) = try g.poll(m, rows: n, layer: 40)
            if !early {
                precondition(claimed == nil)
                boundaryFailure { _ = try g.poll(m, rows: n, layer: 40) }
                let withdrawn = e.sender.submit([3], limit: 1)
                precondition(g.pendingForDrain(m) && withdrawn.cancel() && !g.pendingForDrain(m))
                ticket = e.sender.submit([5], limit: 2)
                precondition(g.pendingForDrain(m) && ticket?.status == .queued)
                (_, claimed) = try g.poll(m, rows: n, layer: 0)
            }
            precondition(claimed === g.identify(ticket!) && !g.pendingForDrain(m))
            precondition(ticket?.status == .running && !g.polling(m))
            try e.complete(claimed!)
            try e.complete(m)
        }
    }
}

private func reports() throws {
    let d = DynamicTrace()
    precondition(d.request(4))
    boundaryFailure { try d.drain(request: 3, delivered: 4, resumable: true, count: 4, continuing: true, limit: 8) }
    boundaryFailure { try d.drain(request: 4, delivered: 4, resumable: true, count: 4, continuing: true, limit: 8) }
    boundaryFailure { try d.drain(request: 4, delivered: 5, resumable: true, count: 5, continuing: false, limit: 8) }
    boundaryFailure { try d.drain(request: 4, delivered: 5, resumable: true, count: 5, continuing: true, limit: 5) }
    boundaryFailure { try d.drain(request: 4, delivered: 5, resumable: true, count: 6, continuing: true, limit: 8) }
    try d.drain(request: 4, delivered: 5, resumable: true, count: 5, continuing: true, limit: 8)
    boundaryFailure { try d.drain(request: 4, delivered: 5, resumable: true, count: 5, continuing: true, limit: 8) }
    let bridge = DynamicBridge(TokenSink { _ in true }, request: { _ in true },
                               drain: { _, _, _ in throw CancellationError() })
    precondition(!bridge.after(1, 1, true) && bridge.error is CancellationError)
}

try promptReady()
try reports()
print("PASS ready and final polls at both lengths, withdrawal, malformed drains and abort")

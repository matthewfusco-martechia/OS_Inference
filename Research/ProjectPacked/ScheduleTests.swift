// Concatenate ProjectPlan.swift and PackedSchedule.swift before this driver.
// No MLX, Metal, Swift package or checkpoint is required.
func rejects(_ work: () throws -> Void) {
    do {
        try work()
        fatalError("accepted invalid route")
    } catch {}
}

enum Interrupted: Error { case cancelled }

func oneStudy(_ n: Int, _ usePacked: Bool) throws {
    let width = n == 8192 ? 2048 : 2044
    let chunks = n == 8192 ? 4 : 16
    let cap = n - width
    let schedule = ProjectPlan(total: n, shareable: cap, balancedWidth: width)
    let window: PackedWindow? = usePacked ? PackedWindow() : nil
    let short = n == 8192 ? 128 : 160
    let chatPlan = ProjectPlan(total: short, shareable: 0, balancedWidth: nil)

    func agent(_ slot: Int, match: Int, limit: Int = 64) throws -> PackedTurn {
        try PackedTurn(slot: slot, n: n, count: n, plan: schedule, cap: cap, creating: slot == 0,
                       match: match, limit: limit, reuse: true, window: window)
    }
    rejects { _ = try agent(0, match: cap) }
    rejects { _ = try agent(1, match: cap-1) }
    rejects { _ = try agent(1, match: cap, limit: 63) }
    rejects { _ = try agent(2, match: cap) }
    for slot in 0...1 {
        let turn = try agent(slot, match: slot == 0 ? 0 : cap)
        let ranges = slot == 0 ? schedule.ranges : Array(schedule.ranges.suffix(1))
        rejects { try turn.predicted(1) }
        rejects { try turn.forward(1..<width) {} }
        for range in ranges {
            try turn.forward(range) {
                if let window {
                    precondition(window.rows == range.count)
                    for i in (0..<273).reversed() {
                        precondition(window.visit(i, valid: true))
                    }
                }
            }
            precondition((window?.rows ?? 0) == 0)
            // Foreground arrivals after any completed chunk cannot see an armed gate.
            let chat = try PackedTurn(slot: 2, n: n, count: short, plan: chatPlan, cap: 0,
                                      creating: false, match: 0, limit: 64, reuse: false, window: window)
            precondition(window?.visit(0, valid: true) != true)
            rejects { try chat.forward(0..<short) {} }
            try chat.predicted(2)
            precondition(chat.calls == 0 && chat.chunks.isEmpty)
        }
        try turn.predicted(3)
        precondition(turn.calls == (usePacked ? (slot == 0 ? chunks : 1)*273 : 0))
        precondition(turn.tailCalls == (usePacked ? 273 : 0))
        rejects { try turn.predicted(4) }
        rejects { try turn.forward(ranges.last!) {} }
    }
    guard let window else { return }
    rejects { _ = try window.forward(rows: 2046) {} }
    rejects { _ = try window.forward(rows: width) { throw Interrupted.cancelled } }
    precondition(window.rows == 0)
    rejects { _ = try window.forward(rows: width) { _ = try window.forward(rows: width) {} } }
    precondition(window.rows == 0)
    for fault in 0..<4 {
        rejects {
            _ = try window.forward(rows: width) {
                for i in 0..<(fault == 0 ? 272 : 273) {
                    _ = window.visit(i, valid: fault != 1 || i != 20)
                }
                if fault == 2 { _ = window.visit(10, valid: true) }
                if fault == 3 { _ = window.visit(273, valid: true) }
            }
        }
        precondition(window.rows == 0)
    }
}

for size in [8192, 32704] {
    try oneStudy(size, false)
    try oneStudy(size, true)
}
print("Packed schedule checks passed")

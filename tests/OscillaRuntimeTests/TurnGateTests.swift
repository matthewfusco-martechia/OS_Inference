import XCTest

@testable import OscillaRuntime

/// Records the order in which turns ran.
private actor Log {
    var order: [Int] = []
    func add(_ i: Int) { order.append(i) }
}

final class TurnGateTests: XCTestCase {
    /// Turns run in ticket (call) order even when their Tasks start in reverse order.
    func testFIFO_regardlessOfTaskStartOrder() async {
        let tickets = TicketDispenser()
        let gate = TurnGate()
        let log = Log()
        let ids = (0 ..< 8).map { _ in tickets.take() }
        var tasks: [Task<Void, Never>] = []
        for t in ids.reversed() {
            tasks.append(
                Task {
                    await gate.wait(for: t)
                    await log.add(t)
                    await gate.finish(t)
                })
        }
        for task in tasks { await task.value }
        let order = await log.order
        XCTAssertEqual(order, ids)
    }

    /// A turn cancelled before it starts is skipped without blocking or affecting the turns behind it.
    func testCancelBeforeStart_skipsOnlyThatTurn() async {
        let tickets = TicketDispenser()
        let gate = TurnGate()
        let log = Log()
        let first = tickets.take(), second = tickets.take(), third = tickets.take()
        await gate.wait(for: first)  // the first turn is "running"
        func turn(_ t: Int) -> Task<Void, Never> {
            Task {
                await gate.wait(for: t)
                if !Task.isCancelled { await log.add(t) }
                await gate.finish(t)
            }
        }
        let t2 = turn(second)
        let t3 = turn(third)
        t2.cancel()  // cancelled while queued
        t2.cancel()  // cancelling twice is harmless
        await log.add(first)
        await gate.finish(first)
        await t2.value
        await t3.value
        let order = await log.order
        XCTAssertEqual(order, [first, third])
        let served = await gate.served
        XCTAssertEqual(served, 3)
    }

    /// Cancelling a finished turn has no effect on the next one.
    func testCancelAfterFinish_doesNotHitNextTurn() async {
        let tickets = TicketDispenser()
        let gate = TurnGate()
        let log = Log()
        let a = tickets.take(), b = tickets.take()
        let ta = Task {
            await gate.wait(for: a)
            await log.add(a)
            await gate.finish(a)
        }
        await ta.value
        ta.cancel()
        let tb = Task {
            await gate.wait(for: b)
            if !Task.isCancelled { await log.add(b) }
            await gate.finish(b)
        }
        await tb.value
        let order = await log.order
        XCTAssertEqual(order, [a, b])
    }

    func testWaitUntilServed() async {
        let tickets = TicketDispenser()
        let gate = TurnGate()
        let a = tickets.take()
        let waiter = Task { await gate.waitUntilServed(upTo: tickets.issued) }
        await gate.wait(for: a)
        await gate.finish(a)
        await waiter.value
        let served = await gate.served
        XCTAssertEqual(served, 1)
    }
}

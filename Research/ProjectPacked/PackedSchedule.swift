// This state belongs to a single reader lane. No weights, arrays, tokens or
// references to the original job are retained here. The producer never sees it.
enum PackedError: Error {
    case selection, scope, schedule, module, product, receipt
}

final class PackedWindow {
    static let slots = 39 * 7
    private(set) var rows = 0
    private var seen = Array(repeating: false, count: PackedWindow.slots)
    private var count = 0
    private var invalid = false

    // Synchronous graph construction only. Evaluation, polls and callbacks
    // all occur after this method returns with the gate disarmed.
    func forward(rows m: Int, _ body: () throws -> Void) throws -> Int {
        guard rows == 0, [2048, 2047, 2044, 2043].contains(m) else { throw PackedError.schedule }
        rows = m
        count = 0
        invalid = false
        seen = Array(repeating: false, count: Self.slots)
        defer { rows = 0 }
        try body()
        guard !invalid, count == Self.slots else { throw PackedError.product }
        return count
    }

    func visit(_ index: Int, valid: Bool) -> Bool {
        guard rows > 0 else { return false }
        guard valid, seen.indices.contains(index), !seen[index] else {
            invalid = true
            return false
        }
        seen[index] = true
        count += 1
        return true
    }
}

final class PackedTurn {
    let slot, prompt, reused, prefix: Int
    let expected: [Range<Int>]
    let window: PackedWindow?
    private(set) var chunks = [Int]()
    private(set) var calls = 0
    private(set) var tailCalls = 0
    private(set) var prediction: UInt64?

    init(slot: Int, n: Int, count: Int, plan: ProjectPlan, cap: Int,
         creating: Bool, match: Int, limit: Int, reuse: Bool, window: PackedWindow?) throws {
        guard n == 8192 || n == 32704, (0...2).contains(slot), limit == 64,
              (window?.rows ?? 0) == 0 else { throw PackedError.schedule }
        let width = n == 8192 ? 2048 : 2044
        let shared = n - width
        let chat = slot == 2
        let keep = chat ? 0 : shared
        let start = slot == 1 ? shared : 0
        guard count == (chat ? (n == 8192 ? 128 : 160) : n),
              creating == (slot == 0), match == start, cap == keep, plan.authorized == keep,
              reuse == !chat, plan.width == (chat ? 0 : width),
              plan.consumed == (chat ? 0 : n - 1) else { throw PackedError.schedule }
        let ranges: [Range<Int>] = chat ? [] : stride(from: 0, to: n-1, by: width).map {
            $0..<min($0 + width, n - 1)
        }
        guard ranges == plan.ranges else { throw PackedError.schedule }
        self.slot = slot
        self.prompt = count
        self.reused = start
        self.prefix = keep
        self.window = chat ? nil : window
        expected = ranges.filter { $0.lowerBound >= start }
    }

    func forward(_ range: Range<Int>, _ body: () throws -> Void) throws {
        guard prediction == nil, chunks.count < expected.count, expected[chunks.count] == range
        else { throw PackedError.schedule }
        if let window {
            let products = try window.forward(rows: range.count, body)
            calls += products
            if range.upperBound == prompt - 1 { tailCalls += products }
        } else {
            try body()
        }
        chunks.append(range.count)
    }

    func predicted(_ stamp: UInt64) throws {
        let products = window == nil ? 0 : PackedWindow.slots
        guard prediction == nil, stamp > 0, chunks == expected.map({ $0.count }),
              calls == products * expected.count, tailCalls == products,
              (window?.rows ?? 0) == 0 else { throw PackedError.schedule }
        prediction = stamp
    }
}

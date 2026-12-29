// One request, no continuation. Every consumed input is an observed echo.
// Preserve raw greedy proposals even when a feedback input was substituted.
enum MatchedHistory {
    typealias Step = (_ consumed: [UInt32], _ input: UInt32) throws -> ([UInt32], Int)

    static func measure(_ supplied: [UInt32], first: UInt32, native: Step,
                        record: (UInt32) -> Bool) throws -> ([UInt32], [Int]) {
        guard [0, 2, 6].contains(supplied.count), supplied.allSatisfy({ (15...24).contains($0) }),
              first < 151936, record(first)
        else { throw EngineError("Invalid feedback window") }

        var pending = first
        var consumed: [UInt32] = []
        var cursors: [Int] = []
        for position in 0..<63 {
            let offset = position - 42
            let input = supplied.indices.contains(offset) ? supplied[offset] : pending
            let (observed, cursor) = try native(consumed, input)
            guard observed.count == 2, observed[0] == input, observed[1] < 151936,
                  cursor == 32704 + position + 1
            else { throw EngineError("Unexpected feedback callback or cursor") }
            consumed.append(observed[0])
            cursors.append(cursor)
            pending = observed[1]
            guard record(pending) else { throw EngineError("Interrupted feedback") }
        }
        return (consumed, cursors)
    }
}

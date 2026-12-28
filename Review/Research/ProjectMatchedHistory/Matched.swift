// One synthetic request. Each call to native consumes exactly the supplied ID.
// The greedy proposal is recorded and never used as an input to the next step.
enum MatchedHistory {
    typealias Step = (_ consumed: [UInt32], _ supplied: UInt32) throws -> ([UInt32], Int)

    static func measure(_ supplied: [UInt32], first: UInt32, native: Step,
                        record: (UInt32) -> Bool) throws -> ([UInt32], [Int]) {
        guard (supplied.count == 27 || supplied.count == 55),
              supplied.enumerated().allSatisfy({ i, t in
                  i % 7 == 6 ? t == 220 : (15...24).contains(t)
              }), first < 151936, record(first)
        else { throw EngineError("Invalid registered history") }

        var consumed: [UInt32] = []
        var cursors: [Int] = []
        for input in supplied {
            let (observed, cursor) = try native(consumed, input)
            guard observed.count == 2, observed[0] == input, observed[1] < 151936,
                  cursor == 32704 + consumed.count + 1
            else { throw EngineError("Unexpected history callback or cursor") }
            consumed.append(observed[0])
            cursors.append(cursor)
            guard record(observed[1]) else { throw EngineError("Cancelled observation") }
        }
        guard consumed == supplied else { throw EngineError("Changed input history") }
        return (consumed, cursors)
    }
}

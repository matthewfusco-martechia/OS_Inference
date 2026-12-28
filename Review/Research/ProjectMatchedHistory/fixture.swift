// Standalone Swift standard-library fixture. No engine, checkpoint or accelerator.
struct EngineError: Error {
    init(_ message: String) {}
}

func simulated(_ length: Int, _ issue: String) throws {
    var input = (0..<length).map { UInt32($0 % 7 == 6 ? 220 : 15 + $0 % 10) }
    if issue == "space" { input[6] = 16 }
    var proposals: [UInt32] = []
    let (echo, cursors) = try MatchedHistory.measure(input, first: 151645, native: { history, token in
        let i = history.count
        precondition(history == Array(input.prefix(i)))
        precondition(input[i] == token && proposals.count == i + 1)
        if i == 5 {
            if issue == "short" { return ([token], 32704 + i + 1) }
            if issue == "echo" { return ([220, 151645], 32704 + i + 1) }
            if issue == "cursor" { return ([token, 1], 32704 + i) }
            if issue == "invalid" { return ([token, 151936], 32704 + i + 1) }
            if issue == "extra" { return ([token, 0, 0], 32704 + i + 1) }
        }
        return ([token, UInt32(1000+i)], 32704 + i + 1)
    }, record: { value in
        proposals.append(value)
        return issue != "cancel" || proposals.count != 4
    })
    precondition(issue.isEmpty && echo == input && cursors == Array(32705...(32704+length)))
    precondition(proposals == [151645] + (0..<length).map { UInt32(1000+$0) })
}

for count in [27, 55] {
    try simulated(count, "")
    for issue in ["space", "short", "echo", "cursor", "invalid", "extra", "cancel"] {
        do { try simulated(count, issue); fatalError("accepted malformed callback") }
        catch is EngineError {}
    }
}

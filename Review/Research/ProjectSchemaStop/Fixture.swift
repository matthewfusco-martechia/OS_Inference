// CPU simulation of osc_generate: emit first token without consuming it,
// then consume the preceding token once per next step. No MLX required.
func simulate(_ schema: ListBoundary, _ raw: [UInt32], bad: String = "") throws
    -> ([UInt32], [String: Any]) {
    var rows: [UInt32] = []
    var output: [UInt32] = []
    var calls: [Int] = []
    let proof = try schema.generate(first: raw[0], native: { before, first, limit, send in
        precondition(before == rows && before == output)
        calls.append(limit)
        let n = limit + (bad == "too few" ? -1 : (bad == "too many" ? 1 : 0))
        for i in 0..<n {
            let token = i == 0 ? (bad == "wrong first" && calls.count == 2 ? 999 : first)
                               : raw[before.count + i]
            if i > 0 { rows.append(output.last!) }
            if !send(token) { break }
        }
    }, forward: { id in
        output.append(id)
        return bad != "cancel"
    })
    precondition(calls == [schema.cut + 1, 64 - schema.cut])
    precondition(rows == Array(output.dropLast()) && output.count == 64)
    return (output, proof)
}

func shouldReject(_ f: () throws -> Void) {
    do { try f(); fatalError("unexpected acceptance") } catch {}
}

for bad in [(0, 6, "on"), (1, 6, "on"), (10, 6, "on"), (8, 5, "on"), (8, 6, "guess")] {
    shouldReject { _ = try ListBoundary(count: bad.0, width: bad.1, mode: bad.2) }
}
var simulations = 0
for count in [2, 4, 8, 9] {
    let base = (0..<64).map { UInt32($0 % 7 == 6 ? 220 : 15 + $0 % 10) }
    for mode in ["shadow", "on"] {
        let rule = try ListBoundary(count: count, width: 6, mode: mode)
        for failure in ["cancel", "too few", "too many", "wrong first"] {
            shouldReject { _ = try simulate(rule, base, bad: failure) }
        }
        for stop in [UInt32(151643), UInt32(151645)] {
            for slot in 0...64 {
                var natural = base
                if slot < 64 { natural[slot] = stop }
                var expected = natural
                if mode == "on" && slot == rule.cut { expected[slot] = 220 }
                let (reply, proof) = try simulate(rule, natural)
                precondition(reply == expected)
                precondition(proof["eligible"] as? Bool == (slot == rule.cut))
                precondition(proof["raw_id"] as? UInt32 == natural[rule.cut])
                precondition(proof["replaced"] as? Bool == (expected != natural))
                simulations += 1
            }
            for slot in 0..<rule.cut {
                for bad: UInt32 in [14, 25, 198, 151643, 151645, slot % 7 == 6 ? 15 : 220] {
                    var malformed = base
                    malformed[slot] = bad
                    malformed[rule.cut] = stop
                    let (reply, proof) = try simulate(rule, malformed)
                    precondition(reply == malformed && proof["eligible"] as? Bool == false)
                    simulations += 1
                }
            }
        }
    }
}
print(simulations, "schema simulations passed")

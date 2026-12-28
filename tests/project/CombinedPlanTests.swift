// Pipe this after CombinedPlan.swift to the Swift interpreter. Pure integer
// arithmetic and synthetic arrays only. No framework or checkpoint required.
func args(_ n: Int, _ force: String, _ share: Int, _ priority: Int,
          _ trigger: String, _ cases: [String]) -> [String] {
    ["probe", "synthetic", String(n), "combined", "test_05-\(n)", force,
     String(share), String(priority), trigger] + cases
}

func exercise(_ n: Int, _ force: String, _ share: Int, _ priority: Int, _ trigger: String,
              _ b: String, _ ticket: String) {
    let plan = CombinedPlan(args(n, force, share, priority, trigger, ["agent_a", b, ticket]))!
    precondition(plan.forced == (force == "forced"))
    precondition(plan.eligible == (b == "agent_b"))
    let applied = share == 1 && b == "agent_b"
    precondition(plan.applied == applied)
    let reasons = ["unrelated": "project", "changed_width": "width", "edit_before": "edited", "agent_b": "shared"]
    precondition(plan.sharing == (share == 0 ? "disabled" : reasons[b]!))
    let reading = trigger.hasPrefix("read-")
    precondition(plan.service == (priority == 0 ? "fifo" : (reading ? "layer" : "decode")))
    if reading {
        precondition(plan.ordinal == 0 && trigger == "read-\(plan.arrivalMS)")
    } else {
        precondition(plan.arrivalMS == 0 && trigger == "decode-\(plan.ordinal)")
    }
    // Independent ceiling oracle in rows. 16 KiB pages and 512-row tails.
    func round(_ x: Int) -> Int { (x + 511) / 512 * 512 }
    let cap = applied ? (n == 8192 ? 6144 : 30660) : 0
    let aRows = round(cap) + round(n + 64 - cap)
    let bRows = round(n + (b == "changed_width" ? 32 : 0) + 64 - cap)
    let chatRows = round((ticket == "chat_long" ? 1024 : 160) + 64)
    let ceiling = (2560 << 20) / 46080
    let before = aRows + (priority == 1 ? chatRows : 0)
    precondition(chatRows <= 2560 && aRows + 2560 <= ceiling)
    precondition(plan.deferB == (before + bRows + 2560 > ceiling))
    let retained = plan.deferB ? 0 : aRows
    precondition(retained + bRows + chatRows + 2560 <= ceiling)
}

let regular = ["agent_a", "agent_b", "chat_short"]
var trials = 0
for n in [8192, 32704] {
    for count in [128, 160] {
        let short = (0..<count).map { UInt32($0) }
        let long = CombinedPlan.longer(short)!
        precondition(long.count == 1024 && long.prefix(32) == short.prefix(32))
        precondition(long.suffix(count - 32) == short.dropFirst(32))
        for i in 32..<(1024 - count + 32) { precondition(long[i] == short[32 + i % 32]) }
    }
    for share in 0...1 {
        for priority in 0...1 {
            let proof = CombinedPlan(args(n, "natural", share, priority, "contract", regular))
            precondition((proof != nil) == (n == 8192 || share == 1))
            if let proof { precondition(proof.contract && proof.arrivalMS == 250 && !proof.deferB) }
            precondition(CombinedPlan(args(n, "forced", share, priority, "contract", regular)) == nil)
            for force in ["forced", "natural"] {
                for name in ["agent_a"] + CombinedPlan.candidates + CombinedPlan.tickets {
                    let solo = CombinedPlan(args(n, force, share, priority, "alone", [name]))
                    precondition((solo != nil) == (share + priority == 0))
                    if let solo { precondition(solo.alone && !solo.eligible && !solo.deferB) }
                }
                for trigger in ["read-50", "read-250", "read-1450", "decode-8", "decode-20"] {
                    for b in CombinedPlan.candidates {
                        for ticket in CombinedPlan.tickets {
                            exercise(n, force, share, priority, trigger, b, ticket)
                            trials += 1
                        }
                    }
                }
            }
        }
    }
}
for bad in ["read-0", "read-49", "read-050", "read-1451", "decode-0", "decode-08", "decode-64", "alone"] {
    precondition(CombinedPlan(args(8192, "natural", 1, 1, bad, regular)) == nil)
}
for bad in [["agent_b", "agent_a", "chat_short"], ["agent_a", "foreign_scope", "chat_short"],
            ["agent_a", "agent_b", "chat"], ["agent_a"], ["agent_a", "agent_b"]] {
    precondition(CombinedPlan(args(8192, "natural", 1, 1, "read-250", bad)) == nil)
}
for pair in [(2, "8193"), (3, "shared"), (4, "../../bad"), (5, "open"), (6, "2"), (7, "-1")] {
    var cmd = args(8192, "natural", 1, 1, "read-250", regular)
    cmd[pair.0] = pair.1
    precondition(CombinedPlan(cmd) == nil)
}
precondition(CombinedPlan.longer([0]) == nil)
print("PASS \(trials) registration and 16 KiB budget combinations, chat expansion and invalid inputs")

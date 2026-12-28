#if OS_PROJECT_COMBINED
// Pure CPU registration rules. The host authenticates the original fixture
// manifest and all ID arrays before applying any of these synthetic grants.
struct CombinedPlan {
    static let candidates = ["agent_b", "unrelated", "changed_width", "edit_before"]
    static let tickets = ["chat_short", "chat_long"]
    let n: Int
    let run, trigger: String
    let forced, share, priority: Bool
    let names: [String]
    let arrivalMS, ordinal: Int
    var alone: Bool { trigger == "alone" }
    var contract: Bool { trigger == "contract" }
    var eligible: Bool { !alone && names[1] == "agent_b" }
    var applied: Bool { share && eligible }
    var deferB: Bool { n == 32704 && !alone && !applied }
    var service: String { alone ? "alone" : (!priority ? "fifo" : (ordinal == 0 ? "layer" : "decode")) }
    var sharing: String {
        if alone { return "alone" }
        if !share { return "disabled" }
        switch names[1] {
        case "agent_b": return "shared"
        case "unrelated": return "project"
        case "changed_width": return "width"
        default: return "edited"
        }
    }

    init?(_ args: [String]) {
        guard args.count == 10 || args.count == 12,
              let n = Int(args[2]), args[2] == String(n), [8192, 32704].contains(n),
              args[3] == "combined", (1...64).contains(args[4].utf8.count),
              args[4].utf8.allSatisfy({
                  (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) ||
                  $0 == 45 || $0 == 95
              }),
              ["forced", "natural"].contains(args[5]), ["0", "1"].contains(args[6]),
              ["0", "1"].contains(args[7]) else { return nil }
        self.n = n
        run = args[4]
        forced = args[5] == "forced"
        share = args[6] == "1"
        priority = args[7] == "1"
        trigger = args[8]
        names = Array(args.dropFirst(9))
        if trigger == "alone" {
            guard !share, !priority, names.count == 1,
                  (["agent_a"] + Self.candidates + Self.tickets).contains(names[0]) else { return nil }
            arrivalMS = 0
            ordinal = 0
            return
        }
        guard names.count == 3, names[0] == "agent_a", Self.candidates.contains(names[1]),
              Self.tickets.contains(names[2]) else { return nil }
        if trigger == "contract" {
            guard !forced, n == 8192 || share, names == ["agent_a", "agent_b", "chat_short"] else { return nil }
            arrivalMS = 250
            ordinal = 0
        } else if trigger == "decode-8" || trigger == "decode-20" {
            arrivalMS = 0
            ordinal = trigger == "decode-8" ? 8 : 20
        } else {
            guard let ms = Int(trigger.dropFirst(5)), (50...1450).contains(ms),
                  trigger == "read-\(ms)" else { return nil }
            arrivalMS = ms
            ordinal = 0
        }
    }

    static func longer(_ source: [UInt32]) -> [UInt32]? {
        guard source.count == 128 || source.count == 160 else { return nil }
        // Repeat only this private fixture's own filler, leaving the final
        // ticket, instruction and native assistant markers byte-for-byte intact.
        var ids = Array(source.prefix(32))
        for _ in 0..<((1024 - source.count) / 32) { ids.append(contentsOf: source[32..<64]) }
        ids.append(contentsOf: source.dropFirst(32))
        return ids
    }
}
#endif

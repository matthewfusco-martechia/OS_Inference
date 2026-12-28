/// A position-only plan. The caller takes the balanced width from the
/// pinned prefill policy and passes nil for the ordinary short-prompt path.
/// Never invoke the MLX chunk execution driver while planning or restoring.
struct ProjectPlan {
    let width, authorized, consumed: Int
    let ranges: [Range<Int>]

    init(total: Int, shareable: Int, balancedWidth: Int?) {
        if let chunk = balancedWidth {
            let positions = total - 1
            width = chunk
            authorized = min(shareable, positions) / chunk * chunk
            consumed = positions
            ranges = stride(from: 0, to: positions, by: chunk).map {
                $0..<min($0 + chunk, positions)
            }
        } else {
            width = 0
            authorized = 0
            consumed = 0
            ranges = []
        }
    }
}

#if OS_PROJECT_LAYER_CHAT
// One cold 8K request. Layer L's incoming K/V depend on all L previous
// transformer blocks. Never count the remainder of block L as complete.
enum ProjectLayerSchedule {
    enum Interval: Int {
        case pair = 2
        #if OS_PROJECT_ARRIVALS
        case single = 1
        #endif
    }

    static func firstReady<Request>(
        interval: Interval = .pair,
        evaluate: (Range<Int>) throws -> Void, offer: (Int) throws -> Request?
    ) rethrows -> Request? {
        var first = 0
        for completed in stride(from: interval.rawValue, through: 38, by: interval.rawValue) {
            try evaluate(first..<(completed + 1))
            first = completed + 1
            if let request = try offer(completed) { return request }
        }
        return nil
    }

    static func admits(owner: String, scope: String, tokens: Int, limit: Int,
                       paused: UInt64, cancelled: Bool) -> Bool {
        !cancelled && !owner.isEmpty && owner.utf8.elementsEqual(scope.utf8) &&
        tokens == 41 && limit == 64 && paused > 0
    }
}
#endif

#if OS_PROJECT_ARRIVALS
#if !OS_PROJECT_LAYER_CHAT
#error("OS_PROJECT_ARRIVALS requires OS_PROJECT_LAYER_CHAT")
#endif
// The registered arrival travels in the case label, so the campaign's
// schedule and per-process command both contain the original integer.
struct ProjectChatArrival {
    let seconds: Double
    let interval: ProjectLayerSchedule.Interval
    let registered: Bool

    func firstChunkReady(_ completed: Int, at time: Double) -> Bool {
        registered && completed == 2048 && time >= seconds
    }

    init?(route: String, size: Int, cases: [String]) {
        let alone = route == "chat-alone" || route == "chat-control"
        let agents = ["agent_a", "agent_b"]
        if cases == ["ticket"] || (!alone && cases == agents + ["ticket"]) {
            seconds = alone ? 0 : 0.25
            interval = .pair
            registered = false
            return
        }
        guard size == 8192, route == "chat-layer" || route == "chat-yield",
              cases.count == 3, cases.starts(with: agents) else { return nil }
        let fields = cases[2].split(separator: "/", omittingEmptySubsequences: false)
        guard fields.count == 2 || (fields.count == 3 && route == "chat-layer" && fields[1] == "layer1"),
              fields.last == "ticket", fields[0].hasPrefix("arrival-"),
              let ms = Int(fields[0].dropFirst(8)), (50...1450).contains(ms),
              fields[0] == "arrival-\(ms)" else { return nil }
        seconds = Double(ms) / 1000
        interval = fields.count == 3 ? .single : .pair
        registered = true
    }
}
#endif

#if OS_PROJECT_SCALE
// Used only by the isolated comparison. Slots are private histories on one
// serial reader, with an identical public prefix and no interactive service.
struct ProjectScalePlan {
    struct Fixture: Decodable {
        let name, path, sha256: String
        let slot, round: Int
    }
    struct Manifest: Decodable {
        let schema: Int
        let cases: [Fixture]

        var valid: Bool {
            guard schema == 1, cases.count == 16 else { return false }
            for (i, item) in cases.enumerated() {
                let name = "s\(i % 8)r\(i / 8)"
                guard item.slot == i % 8, item.round == i / 8, item.name == name,
                      item.path == "8192/\(name).json", item.sha256.utf8.count == 64,
                      item.sha256.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
                else { return false }
            }
            return true
        }
    }

    let route: String
    let slots, rounds: Int
    var shared: Bool { route == "scale-shared" }
    var serial: Bool { route == "scale-serial" }
    var budget: UInt64 { route == "scale-provisioned" ? 4 << 30 : 2560 << 20 }
    var indices: [Int] { (0..<rounds).flatMap { round in (0..<slots).map { 8 * round + $0 } } }

    init?(route: String, slots: Int, rounds: Int) {
        guard ["scale-shared", "scale-independent", "scale-serial", "scale-provisioned"].contains(route),
              [1, 2, 4, 8].contains(slots), (1...2).contains(rounds) else { return nil }
        self.route = route
        self.slots = slots
        self.rounds = rounds
    }

    static func compatible(_ prompts: [[UInt32]]) -> Bool {
        guard prompts.count == 16, let first = prompts.first else { return false }
        let common = first.prefix(6144)
        return prompts.allSatisfy { $0.count == 8192 && $0.starts(with: common) } &&
               Set(prompts).count == prompts.count
    }

    func accepts(slot: Int, count: Int, shareable: Int, limit: Int, reuse: Bool,
                 audit: Bool, offersChat: Bool) -> Bool {
        (0..<slots).contains(slot) && count == 8192 && shareable == 6144 && limit == 64 &&
        reuse == shared && audit && !offersChat
    }
}
#endif

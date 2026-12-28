#if OS_PROJECT_STOP || OS_PROJECT_COMBINED
// Standalone synthetic experiment. No changes to decoding, cache layout,
// model admission, the service boundary or the reader's default KV ceiling.
import CryptoKit
import Foundation
import MLX
import OscillaEngine

private let order = ["agent_a", "agent_b", "chat_short"]
let modelPin = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
let rowBytes = 46_080
let limit = 64
private let delay: UInt64 = 250_000_000
func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func hex(_ data: Data) -> String { data.map { String(format: "%02x", $0) }.joined() }
func pinned(_ url: URL, _ expected: String) throws -> Data {
    let raw = try Data(contentsOf: url)
    guard hex(Data(SHA256.hash(data: raw))) == expected else { throw EngineError("Fixture changed") }
    return raw
}
private func stop(_ id: UInt32) -> Bool { id == 151643 || id == 151645 }

struct Fixture {
    struct Manifest: Decodable {
        struct Item: Decodable {
            let name, project, session, path, sha256: String
            let size, length, project_tokens, width: Int
        }
        let schema: Int
        let cases: [Item]
    }
    let slot, cap, width: Int
    let prompt: [UInt32]
    let pin: String

    // Orchard's two agents share only authorized whole project chunks.
    // The synthetic host explicitly grants the pinned Willow ticket a
    // private turn in slot 2. It cannot read or create any project row.
    static func load(_ root: URL, manifest: String, size n: Int) throws -> [Fixture] {
        let raw = try pinned(root.appendingPathComponent("manifest.json"), manifest)
        let plan = try JSONDecoder().decode(Manifest.self, from: raw)
        return try load(root, registry: plan, size: n)
    }

    static func load(_ root: URL, registry plan: Manifest, size n: Int) throws -> [Fixture] {
        let cap = n == 8192 ? 6144 : 30660
        let width = n == 8192 ? 2048 : 2044
        guard plan.schema == 1, plan.cases.count == 22 else { throw EngineError("Wrong workload") }
        var result = [Fixture]()
        for (slot, name) in order.enumerated() {
            let path = "\(n)/\(name).json"
            let chat = slot == 2
            let count = chat ? (n == 8192 ? 128 : 160) : n
            guard let item = plan.cases.first(where: { $0.size == n && $0.name == name }),
                  item.path == path, item.length == count, item.width == (chat ? count - 1 : width),
                  item.session == (chat ? "chat" : name), item.project == (chat ? "willow" : "orchard"),
                  item.project_tokens == (chat ? 0 : cap) else { throw EngineError("Wrong request grant") }
            let data = try pinned(root.appendingPathComponent(path), item.sha256)
            let ids = try JSONDecoder().decode([UInt32].self, from: data)
            guard ids.count == count, ids.allSatisfy({ $0 < 151936 }) else { throw EngineError("Invalid prompt") }
            result.append(Fixture(slot: slot, cap: item.project_tokens, width: chat ? 0 : width,
                                  prompt: ids, pin: item.sha256))
        }
        let a = result[0].prompt, b = result[1].prompt
        guard a.prefix(cap) == b.prefix(cap), a.dropFirst(cap) != b.dropFirst(cap) else {
            throw EngineError("Invalid project or private suffix")
        }
        return result
    }
}

// Reproduce the exact preflight in the host before starting the clock.
// ProjectReader still performs the authoritative admission at every call.
struct Reservation {
    let budget: OscProjectBudget
    let fields: [String: UInt64]
    init(_ fixture: Fixture, share: Bool = false, prefix: UInt64 = 0,
         tails: UInt64 = 0, paused: UInt64 = 0, requireDeferral: Bool = false) throws {
        var r = OscProjectBudgetInput()
        let create = share && fixture.slot == 0
        r.work = fixture.slot == 2 ? OSC_KV_CHAT : (create ? OSC_KV_CREATE : OSC_KV_RUN)
        r.ceiling_bytes = 2560 << 20
        r.chat_reserve_bytes = UInt64(2560 * rowBytes)
        r.page_bytes = UInt32(getpagesize())
        r.held_prefix_bytes = prefix
        r.held_private_bytes = tails
        r.in_flight_bytes = paused
        r.prompt_tokens = UInt32(fixture.prompt.count)
        r.output_limit = UInt32(limit)
        r.shared_rows = share ? UInt32(fixture.cap) : 0
        r.candidate_rows = create ? r.shared_rows : 0
        var b = OscProjectBudget()
        let accepted = osc_project_budget(&r, &b)
        guard b.required_bytes > 0, accepted == (b.required_bytes <= r.ceiling_bytes),
              accepted != requireDeferral else { throw EngineError("Unexpected KV reservation") }
        budget = b
        fields = [
            "held": b.held_bytes, "candidate": b.candidate_bytes, "chunk": b.chunk_bytes, "tail": b.tail_bytes,
            "extra": b.extra_bytes, "peak": b.peak_bytes, "required": b.required_bytes, "paused": paused,
            "limit": r.ceiling_bytes, "reserve": r.chat_reserve_bytes,
            "shared_rows": UInt64(r.shared_rows), "page": UInt64(r.page_bytes),
        ]
    }
}

final class Turn {
    let fixture: Fixture
    let plan: Reservation
    let forced, reuse: Bool
    var start: UInt64 = 0, begin: UInt64 = 0, end: UInt64 = 0
    var first: UInt64?, visible: UInt64?, last: UInt64?
    var ids = [UInt32]()
    var boundary = 0, peak = 0
    var result: Result<ProjectUsage, Error>?
    var invalid = false
    #if OS_PROJECT_COMBINED
    var nested = false
    var ordinal = 0
    var arrival: UInt64?
    var tokenTimes = [UInt64]()
    #endif
    private var polls = 0
    private var stopped = false

    init(_ input: Fixture, _ reservation: Reservation, forced: Bool = false, reuse: Bool = false) {
        fixture = input
        plan = reservation
        self.forced = forced
        self.reuse = reuse
    }

    // The first direct poll occurs in generateLocked. For a nested ticket
    // the reader also polls once before admission and stream synchronization.
    // The second poll then marks entry into the same generation routine.
    func cancelled() -> Bool {
        polls += 1
        #if OS_PROJECT_COMBINED
        if polls == (nested ? 2 : 1) { begin = now() }
        #else
        if polls == (boundary == 0 ? 1 : 2) { begin = now() }
        #endif
        return invalid
    }

    func token(_ id: UInt32, reader: ProjectReader) -> Bool {
        let at = now()
        if first == nil { first = at }
        last = at
        ids.append(id)
        if stop(id) { stopped = true }
        #if OS_PROJECT_COMBINED
        tokenTimes.append(at)
        if ids.count == ordinal, !stopped { arrival = at }
        #endif
        if !stopped && visible == nil {
            let text = reader.decode(ids)
            if !text.hasSuffix("\u{FFFD}") && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                visible = now()
            }
        }
        return forced || !stopped
    }

    func finish(_ outcome: Result<ProjectUsage, Error>) {
        end = now()
        peak = Int(Memory.peakMemory)
        if result != nil { invalid = true }
        result = outcome
    }

    func run(_ reader: ProjectReader, _ scope: String, service: ((Int) -> ProjectChat?)? = nil) throws {
        guard start == 0 else { throw EngineError("Repeated request") }
        start = now()
        let u = try reader.generate(fixture.prompt, scope: scope, agent: fixture.slot,
                                    shareable: reuse ? fixture.cap : 0, limit: limit, reuse: reuse,
                                    audit: true, cancelled: cancelled, serviceChat: service) { [self] id in
            token(id, reader: reader)
        }
        finish(.success(u))
    }

    func validate() throws -> ProjectUsage {
        #if OS_PROJECT_COMBINED
        guard tokenTimes.count == ids.count, tokenTimes.first == first, tokenTimes.last == last,
              zip(tokenTimes, tokenTimes.dropFirst()).allSatisfy({ $0 < $1 }) else {
            throw EngineError("Invalid token timing")
        }
        #endif
        guard let result, !invalid, let first, let last,
              start > 0, start <= begin, begin <= first, first <= last, last <= end,
              visible.map({ $0 >= first && $0 <= end }) ?? true,
              !ids.isEmpty, ids.count <= limit else { throw EngineError("Incomplete event") }
        let target = forced ? limit : (ids.firstIndex(where: stop).map { $0 + 1 } ?? limit)
        let u = try result.get()
        let match = reuse && fixture.slot == 1 ? fixture.cap : 0
        let shared = reuse ? fixture.cap : 0
        guard ids.count == target, ids.count == u.generated, u.cacheSHA256 != nil,
              u.reused == match, u.prefixUsed == shared, u.width == fixture.width,
              u.processed == fixture.prompt.count - match,
              u.activeTokens == fixture.prompt.count + target - 1, u.activeBytes == u.activeTokens * rowBytes,
              u.privateTokens == u.activeTokens - shared, u.agentPrivateBytes == u.privateTokens * rowBytes
        else { throw EngineError("Unexpected stop, active rows or grant") }
        return u
    }
}

private func schedule(_ inputs: [Fixture], index: Int) throws -> [Turn] {
    if index < 6 {
        let f = inputs[index % 3]
        return [Turn(f, try Reservation(f), forced: index < 3)]
    }
    let a = try Reservation(inputs[0], share: true)
    let prefix = a.budget.candidate_bytes
    let b: Reservation, chat: Reservation
    if index == 7 || index == 8 {
        chat = try Reservation(inputs[2], paused: a.budget.extra_bytes)
        b = try Reservation(inputs[1], share: true, prefix: prefix, tails: a.budget.tail_bytes + chat.budget.tail_bytes)
    } else {
        b = try Reservation(inputs[1], share: true, prefix: prefix, tails: a.budget.tail_bytes)
        chat = try Reservation(inputs[2], prefix: prefix, tails: a.budget.tail_bytes + b.budget.tail_bytes)
    }
    return [Turn(inputs[0], a, reuse: true), Turn(inputs[1], b, reuse: true), Turn(inputs[2], chat)]
}

private func serve(_ turns: [Turn], reader: ProjectReader, scope: String, yielding: Bool) throws {
    let a = turns[0]
    if turns.count == 1 {
        try a.run(reader, scope)
        return
    }
    let chat = turns[2]
    let offer: (Int) -> ProjectChat? = { rows in
        guard chat.start == 0 else { return nil }
        let dispatch = now()
        guard rows == a.fixture.width, dispatch >= a.start + delay else {
            a.invalid = true // Do not substitute a later boundary or a simulated delay.
            return nil
        }
        chat.start = dispatch
        chat.boundary = rows
        return ProjectChat(scope: scope, prompt: chat.fixture.prompt, limit: limit, audit: true,
                           cancelled: chat.cancelled, onToken: { chat.token($0, reader: reader) },
                           completion: chat.finish)
    }
    try a.run(reader, scope, service: yielding ? offer : nil)
    guard !yielding || (chat.end > 0 && chat.end <= (a.first ?? 0)) else {
        throw EngineError("Missing first-boundary service")
    }
    try turns[1].run(reader, scope)
    if !yielding {
        guard now() >= a.start + delay else { throw EngineError("Missing chat arrival") }
        try chat.run(reader, scope)
    }
}

// Verify all slots, including those expected to be empty. The digest covers
// the active rows only, so speculative work drained at EOS adds no history.
func audit(_ reader: ProjectReader, lease: CheckpointLease,
                   committed: [Int: ProjectUsage]) throws -> [String: [String: Any]] {
    var result = [String: [String: Any]]()
    for slot in 0...2 {
        do {
            let state = try reader.auditBranch(scope: lease.scope, agent: slot)
            guard let u = committed[slot], state.activeTokens == u.activeTokens,
                  state.cacheSHA256 == u.cacheSHA256 else { throw EngineError("Changed private state") }
            result[String(slot)] = ["active_tokens": state.activeTokens, "cache_sha256": state.cacheSHA256]
        } catch let error as EngineError where error.description == "No committed branch" && committed[slot] == nil {
            continue
        }
    }
    try lease.validate()
    return result
}

func verifyOwner(_ reader: ProjectReader, lease: CheckpointLease, foreign: String, chat: Fixture) throws {
    var callbacks = 0
    do {
        _ = try reader.generate(chat.prompt, scope: foreign, agent: 2, shareable: 0, limit: limit,
                                reuse: false, audit: true, cancelled: { callbacks += 1; return true }) { _ in
            callbacks += 1
            return false
        }
        throw EngineError("Accepted unrelated owner")
    } catch let error as EngineError where error.description == "Unauthorized project scope" {
        guard foreign != lease.scope && callbacks == 0 else { throw EngineError("Foreign callback") }
    }
    _ = try audit(reader, lease: lease, committed: [:])
}

private func report(_ turns: [Turn], reader: ProjectReader, lease: CheckpointLease,
                    size: Int, mode: String, run: String, emit: ([String: Any]) throws -> Void) throws {
    var committed = [Int: ProjectUsage]()
    var allocated: UInt64 = 0, privateBytes = 0, shared = 0
    // Nested chat finishes before the mapping is published. Its reservation
    // includes the paused work, its committed allocation does not.
    for turn in turns.sorted(by: { $0.end < $1.end }) {
        let u = try turn.validate()
        let b = turn.plan.budget
        allocated += b.candidate_bytes + b.tail_bytes
        privateBytes += u.agentPrivateBytes
        if b.candidate_bytes != 0 { shared = turn.fixture.cap }
        guard UInt64(u.allocatedBytes) == allocated, u.privateBytes == privateBytes,
              u.sharedTokens == shared, u.sharedBytes == shared * rowBytes,
              committed[turn.fixture.slot] == nil else { throw EngineError("Inconsistent retained state") }
        committed[turn.fixture.slot] = u
    }
    let auditStart = now()
    let final = try audit(reader, lease: lease, committed: committed)
    let auditTime = now() - auditStart
    let clock = turns[0].start
    let agents = turns.filter { $0.fixture.slot != 2 }
    let agentsLast = agents.compactMap(\.last).max(), agentsEnd = agents.map(\.end).max()
    let done = turns.map(\.end).max()!
    for (sequence, turn) in turns.enumerated() {
        let f = turn.fixture
        let arrival = clock + (turns.count == 3 && f.slot == 2 ? delay : 0)
        guard arrival <= turn.start, let u = committed[f.slot], let hash = u.cacheSHA256 else {
            throw EngineError("Missing committed turn")
        }
        let row: [String: Any] = [
            "schema": 1, "route": mode, "run": run, "size": size, "sequence": sequence,
            "case": order[f.slot], "slot": f.slot, "length": f.prompt.count, "prompt_sha256": f.pin,
            "forced": turn.forced, "ids": turn.ids, "reuse_enabled": turn.reuse, "reused": u.reused,
            "active_tokens": u.activeTokens, "cache_sha256": hash, "allocated_bytes": u.allocatedBytes,
            "admission": turn.plan.fields, "peak_mlx_bytes": turn.peak, "owner_denied": true, "final": final,
            "boundary_rows": turn.boundary, "clock_ns": clock, "arrival_ns": arrival,
            "start_ns": turn.start, "begin_ns": turn.begin, "first_ns": turn.first as Any,
            "visible_ns": turn.visible as Any, "last_ns": turn.last as Any, "end_ns": turn.end,
            "agents_last_ns": agentsLast as Any, "agents_end_ns": agentsEnd as Any,
            "done_ns": done, "final_audit_ns": auditTime,
        ]
        try emit(row)
    }
}

func stopContract(manifest: String, profile: String, emit: ([String: Any]) throws -> Void) async throws {
    let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
    guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
          env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] == nil,
          let model = env["OSCILLA_MODEL_DIR"], args.count >= 6,
          let n = Int(args[2]), [8192, 32704].contains(n), args[2] == String(n),
          let index = (0...9).first(where: { args[4] == "\(n)-0\($0)" }) else {
        throw EngineError("Expected a registered stop trial on the exclusive queue")
    }
    let yielding = index == 7 || index == 8
    let mode = index < 3 ? "stop-forced" : (index < 6 ? "stop-natural" : (yielding ? "stop-yield" : "stop-fifo"))
    guard args[3] == mode, Array(args.dropFirst(5)) == (index < 6 ? [order[index % 3]] : order)
    else { throw EngineError("Wrong registered order") }
    let inputs = try Fixture.load(URL(fileURLWithPath: args[1]), manifest: manifest, size: n)
    let turns = try schedule(inputs, index: index)
    let directory = URL(fileURLWithPath: model)
    let lease = try CheckpointLease(directory: directory, account: "synthetic", project: "orchard", execution: profile)
    let fingerprint = try lease.fingerprint()
    guard hex(fingerprint) == modelPin else { throw EngineError("Unexpected checkpoint") }
    let foreign = try ProjectIdentity(account: "unrelated", project: "orchard", model: fingerprint, execution: profile)
    let reader = try await ProjectReader(directory: directory, scope: lease.scope, authorization: lease)
    try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: inputs[2])
    try serve(turns, reader: reader, scope: lease.scope, yielding: yielding)
    try report(turns, reader: reader, lease: lease, size: n, mode: mode, run: args[4], emit: emit)
}
#endif

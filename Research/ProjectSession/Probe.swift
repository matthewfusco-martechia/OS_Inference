// Launch one synthetic project workload. No user prompts are accepted. The
// benchmark driver supplies an ephemeral experiment key over stdin for restart.
import Foundation
import CryptoKit
import Tokenizers
import MLX

private final class DeniedRecords: ProjectRecords {
    let recordScope: String
    let recordBinding = Data(repeating: 8, count: 32)
    var calls = 0
    init(_ scope: String) { recordScope = scope }
    func read(_ chunk: Int, _ ids: [UInt32], _ layer: Int) throws -> Data? {
        calls += 1
        throw ArchiveError.invalid
    }
    func write(_ chunk: Int, _ ids: [UInt32], _ layer: Int, _ bytes: Data) throws {
        calls += 1
        throw ArchiveError.invalid
    }
}

private struct Scenario: Decodable {
    let name, path, sha256, project, session: String
    let size, length, project_tokens: Int
    var slot: Int { session == "agent_b" ? 1 : session == "chat" ? 2 : 0 }
}
private struct Plan: Decodable {
    let cases: [Scenario]
}
private func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
private struct Clock {
    let start = DispatchTime.now().uptimeNanoseconds
    var seconds: Double { Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9 }
}
private struct ResearchKey: ArchiveKeys {
    let value: SymmetricKey
    init() throws {
        let input = try FileHandle.standardInput.read(upToCount: 32)
        guard let data = input, data.count == 32 else { throw ArchiveError.keyUnavailable }
        value = SymmetricKey(data: data)
    }
    func key(for scope: String, create: Bool) throws -> SymmetricKey { value }
    func forget(_ scope: String) throws { throw ArchiveError.unavailable }
}

private final class Events {
    var first: Double?, visible: Double?, last: Double?, ids = [UInt32]()
    let elapsed: Clock, decode: ([UInt32]) -> String
    private var stopped = false
    init(_ timer: Clock, _ decode: @escaping ([UInt32]) -> String) {
        elapsed = timer
        self.decode = decode
    }
    func onToken(_ value: UInt32) -> Bool {
        ids.append(value)
        let now = elapsed.seconds
        if first == nil { first = now }
        last = now
        if value == 151643 || value == 151645 { stopped = true }
        if !stopped && visible == nil {
            let s = decode(ids)
            if !s.hasSuffix("\u{FFFD}") && !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                visible = elapsed.seconds
            }
        }
        return true
    }
}

private typealias Record = [String: Any]
private func record(_ row: Record) throws {
    var line = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
    line.append(10)
    try FileHandle.standardOutput.write(contentsOf: line)
}
private func check(_ ok: Bool, _ why: String) throws { if !ok { throw EngineError(why) } }

@main private struct ProjectProbe {
    static let pin = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
    static let profile = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
    static let budget = 4 << 30

    static func main() async {
        do { try await launch() }
        catch {
            FileHandle.standardError.write(Data("project-probe failed: \(error)\n".utf8))
            exit(1)
        }
    }
    static func launch() async throws {
        #if OS_PROJECT_COMBINED
        #if OS_PROJECT_LIVE
        #if OS_PROJECT_DYNAMIC
        #if OS_PROJECT_INTERACTIVE
        #if OS_PROJECT_WARM
        _ = try WarmMode.selection.get()
        #if OS_PROJECT_VETO
        _ = try VetoArm.selected.get()
        #endif
        #endif
        #if OS_PROJECT_RELIABLE
        if CommandLine.arguments.dropFirst(3).first == "reliable" {
            try await reliableContract(manifest: pin, profile: profile, emit: record)
            return
        }
        #endif
        if CommandLine.arguments.dropFirst(3).first == "interactive" {
            try await interactiveContract(manifest: pin, profile: profile, emit: record)
            return
        }
        #endif
        if CommandLine.arguments.dropFirst(3).first == "dynamic" {
            try await dynamicContract(manifest: pin, profile: profile, emit: record)
            return
        }
        #endif
        if CommandLine.arguments.dropFirst(3).first == "live" {
            try await liveContract(manifest: pin, profile: profile, emit: record)
            return
        }
        #endif
        try await combinedContract(manifest: pin, profile: profile, emit: record)
        #elseif OS_PROJECT_STOP
        try await stopContract(manifest: pin, profile: profile, emit: record)
        #else
        let boot = Clock()
        let argv = CommandLine.arguments, env = ProcessInfo.processInfo.environment
        guard argv.count >= 6, let n = Int(argv[2]), let folder = env["OSCILLA_MODEL_DIR"],
              env["OS_CORE_QUEUE"] == "1" else {
            throw EngineError("Use the serial queue and pass FIXTURES SIZE MODE RUN CASE...")
        }
        let root = URL(fileURLWithPath: argv[1]), mode = argv[3], run = argv[4]
        let planData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
        try check(digest(planData) == pin, "Unregistered fixture plan")
        let cases = try JSONDecoder().decode(Plan.self, from: planData).cases.filter { $0.size == n }
        let modelPath = URL(fileURLWithPath: folder)
        if mode.hasPrefix("chat-") {
            try await chatTrial(mode: mode, run: run, size: n, cases: cases,
                                fixtures: root, modelPath: modelPath, boot: boot)
            return
        }
        let control = mode == "fresh" || mode == "live"
        let loading = mode == "restored", saving = mode == "save"
        let useDisk = loading || saving
        let audit = env["OS_PROBE_TIMING_ONLY"] != "1"
        try check(control || ["shared","independent","save","restored"].contains(mode), "Unknown route")
        try check(!(mode == "fresh" || useDisk) || argv.count == 6, "Expected one case per process")
        try check(!saving || argv[5] == "baseline", "Export only the registered public baseline")
        let storage = env["OS_RESEARCH_ARCHIVE"].map { URL(fileURLWithPath: $0) }
        let key = try useDisk ? ResearchKey() : nil
        try check(!useDisk || storage != nil, "Provide an isolated archive directory")
        let initClock = Clock()
        let reader = try await control ?
            PromptReader(directory: modelPath, kvBits: 4) : nil
        let tok = try await control ? AutoTokenizer.from(modelFolder: modelPath) : nil
        guard let first = cases.first(where: { $0.name == argv[5].split(separator: "/").last.map(String.init) })
        else { throw EngineError("Missing initial case") }
        let primary = try ProjectIdentity(account: "synthetic", project: first.project,
                                          model: Data(repeating: 0, count: 32), execution: profile)
        let lease = try useDisk ? CheckpointLease(directory: modelPath, account: "synthetic",
                                                  project: first.project, execution: profile) : nil
        // Permit measured comparison of three full private histories on this
        // 48 GiB development machine. The ordinary API has a lower KV budget.
        let experimentalLimit: UInt64 = 6 << 30
        var project = try await control ? nil : ProjectReader(directory: modelPath, scope: primary.scope,
                                                   authorization: lease, cacheBudget: experimentalLimit)
        let initialization = initClock.seconds
        var previous: Scenario?
        var scope = primary.scope
        for (seq, rawCase) in argv.dropFirst(5).enumerated() {
            let request = Clock()
            let cmd = rawCase.split(separator: "/").map(String.init)
            guard let name = cmd.last, let c = cases.first(where: { $0.name == name }) else {
                throw EngineError("Unregistered case")
            }
            let cancel = cmd.count == 2 ? cmd[0] : ""
            try check(cancel.isEmpty || (mode == "shared" && ["prefill","decode"].contains(cancel)), "Invalid cancellation")
            let bytes = try Data(contentsOf: root.appendingPathComponent(c.path))
            let prompt = try JSONDecoder().decode([UInt32].self, from: bytes)
            try check(digest(bytes) == c.sha256 && c.length == prompt.count, "Changed token IDs")
            let prep = request.seconds
            let clock = Clock()
            let events = Events(clock) { tokens in
                if let tok { return tok.decode(tokens: tokens.map(Int.init), skipSpecialTokens: true) }
                return project!.decode(tokens)
            }
            var result: Record = ["run": "\(run)-\(seq)", "case": name, "size": n, "length": c.length,
                                  "route": saving ? "shared" : mode, "prompt_sha256": c.sha256,
                                  "cancelled": false, "reason": "", "initialize_s": initialization,
                                  "prepare_s": prep, "audit": audit, "sequence": seq,
                                  "clock_ns": clock.start, "entry_ns": boot.start]
            if let reader {
                try check(previous == nil || previous?.project == c.project, "Cross-project live reuse")
                if let previous { result["prior_case"] = previous.name }
                let sink = TokenSink(events.onToken)
                let reused = try reader.generate(prompt, limit: 64, independent: true, sink: sink)
                result["reused"] = reused
                result["processed"] = c.length - reused
                result["allocated_bytes"] = reader.allocatedBytes
                result["cache_bytes"] = (c.length + 63) * 46080
                if audit { result["cache_sha256"] = try reader.activeDigest(c.length + 63) }
            } else {
                let local = try ProjectIdentity(account: "synthetic", project: c.project,
                                                model: Data(repeating: 0, count: 32), execution: profile)
                if scope != local.scope {
                    if let previous {
                        let before = try project!.auditBranch(scope: scope, agent: previous.slot)
                        let rejected = DeniedRecords(local.scope)
                        var emits = 0
                        func deny(_ operation: () throws -> Void) throws {
                            do { try operation() }
                            catch let error as EngineError where error.description == "Unauthorized project scope" { return }
                            throw ArchiveError.invalid
                        }
                        try deny { _ = try project!.auditBranch(scope: local.scope, agent: previous.slot) }
                        try deny { try project!.reset(scope: local.scope) }
                        try deny { try project!.exportPrefix(scope: local.scope, to: rejected) }
                        try deny {
                            _ = try project!.restorePrefix(prompt, scope: local.scope,
                                                           shareable: prompt.count, from: rejected)
                        }
                        try deny {
                            _ = try project!.generate(prompt, scope: local.scope, agent: previous.slot,
                                                      shareable: prompt.count, limit: 64,
                                                      onToken: { _ in emits += 1; return false })
                        }
                        do {
                            _ = try project!.restorePrefix(prompt, scope: scope, shareable: prompt.count, from: rejected)
                            throw ArchiveError.invalid
                        } catch ProjectAccessError.nonempty {}
                        try check(emits == 0 && rejected.calls == 0, "Unexpected private callback")
                        let after = try project!.auditBranch(scope: scope, agent: previous.slot)
                        try check(before == after, "Rejected project changed a private branch")
                        result["wrong_scope_rejected"] = true
                        var removals = 0
                        try deny { try project!.forget(scope: local.scope, remove: { removals += 1 }) }
                        do {
                            try project!.forget(scope: scope, remove: {
                                removals += 1
                                throw ArchiveError.unavailable
                            })
                            throw ArchiveError.invalid
                        } catch ArchiveError.unavailable {}
                        do {
                            _ = try project!.auditBranch(scope: scope, agent: previous.slot)
                            throw ArchiveError.invalid
                        } catch ProjectAccessError.revoked {}
                        try deny { try project!.forget(scope: local.scope, remove: { removals += 1 }) }
                        try project!.forget(scope: scope, remove: { removals += 1 })
                        try project!.forget(scope: scope, remove: { removals += 1 })
                        try check(removals == 2, "Unexpected project deletion count")
                        do {
                            try project!.reset(scope: scope)
                            throw ArchiveError.invalid
                        } catch ProjectAccessError.revoked {}
                    }
                    project = nil
                    scope = local.scope
                    project = try await ProjectReader(directory: modelPath, scope: scope, cacheBudget: experimentalLimit)
                }
                let runner = project!
                if loading, let key, let storage {
                    guard let lease else { throw ArchiveError.unavailable }
                    let identity = try lease.identity()
                    result["fingerprint_s"] = clock.seconds
                    let restore = Clock()
                    do {
                        let archive = try ProjectArchive(folder: storage, policy: .optedIn, identity: identity,
                                                         budget: budget, keys: key)
                        result["restored_tokens"] = try runner.restorePrefix(prompt, scope: scope,
                                                                            shareable: c.project_tokens,
                                                                            from: archive)
                        result["archive_read_bytes"] = archive.transferred
                        if result["restored_tokens"] as? Int == 0 {
                            result["route"] = "fallback"
                            result["reason"] = "no compatible prefix"
                        }
                    } catch {
                        // A missing or rejected archive can be recomputed. A
                        // stale model, denied request or deferral cannot.
                        switch error {
                        case ArchiveError.unavailable, ArchiveError.invalid, ArchiveError.incomplete,
                             ArchiveError.keyUnavailable, is CryptoKitError: break
                        default: throw error
                        }
                        try lease.requireActive(owner: scope)
                        try runner.reset(scope: scope)
                        result["route"] = "fallback"
                        result["reason"] = "archive unavailable or rejected"
                        result["restored_tokens"] = 0
                    }
                    result["restore_s"] = restore.seconds
                }
                var checks = 0
                let before = try cancel.isEmpty ? nil : runner.auditBranch(scope: scope, agent: c.slot)
                do {
                    let used = try runner.generate(prompt, scope: scope, agent: c.slot, shareable: c.project_tokens,
                                                  limit: 64, reuse: mode != "independent", audit: audit, cancelled: {
                        checks += 1
                        return (cancel == "prefill" && checks == 4) || (cancel == "decode" && events.ids.count == 4)
                    }, onToken: events.onToken)
                    try check(cancel.isEmpty, "Cancellation request ignored")
                    try check(used.generated == 64, "Short generation")
                    if loading { try check(used.reused == result["restored_tokens"] as? Int, "Unexpected reuse") }
                    result["cache_bytes"] = used.activeBytes
                    result["reused"] = used.reused
                    result["processed"] = used.processed
                    result["allocated_bytes"] = used.allocatedBytes
                    result["shared_bytes"] = used.sharedBytes
                    result["private_bytes"] = used.privateBytes
                    result["current_private_bytes"] = used.agentPrivateBytes
                    result["shared_tokens"] = used.sharedTokens
                    result["prefix_used"] = used.prefixUsed
                    if let digest = used.cacheSHA256 { result["cache_sha256"] = digest }
                    if saving, let key, let storage {
                        let save = Clock()
                        guard let lease else { throw ArchiveError.unavailable }
                        let identity = try lease.identity()
                        result["fingerprint_s"] = save.seconds
                        let write = Clock()
                        let archive = try ProjectArchive(folder: storage, policy: .optedIn, identity: identity,
                                                         budget: budget, keys: key,
                                                         save: (used.width, used.sharedTokens / used.width))
                        try runner.exportPrefix(scope: scope, to: archive)
                        try lease.authorize(archive, owner: scope)
                        try archive.commit { try lease.authorize(archive, owner: scope) }
                        result["archive_write_bytes"] = archive.transferred
                        result["write_s"] = write.seconds
                    }
                } catch is CancellationError {
                    guard let before, !cancel.isEmpty else { throw CancellationError() }
                    let after = try runner.auditBranch(scope: scope, agent: c.slot)
                    try check(after == before, "Cancellation changed an agent's private state")
                    try check(events.ids.count == (cancel == "decode" ? 4 : 0), "Cancellation at unexpected boundary")
                    result["cancelled"] = true
                    result["reason"] = cancel
                    result["preserved"] = true
                }
            }
            result["ids"] = events.ids
            result["ttft_s"] = events.first as Any
            result["visible_s"] = events.visible as Any
            result["total_s"] = max(events.last ?? 0, events.visible ?? 0)
            result["wall_s"] = clock.seconds
            result["since_entry_s"] = boot.seconds
            result["peak_mlx_bytes"] = Memory.peakMemory
            try record(result)
            previous = c
        }
        #endif
    }
}

// The two work requests arrive together. A synthetic user submits a short
// independent question 250 ms later. All scheduling times share one clock.
extension ProjectProbe {
    // Probe intentional early stop and explicit cancellation on the same
    // reader. The paired contexts are synthetic and never touch disk state.
    private static func streamContract(model: URL, scope: String, background: [UInt32],
                                       ticket: [UInt32]) async throws {
        let reader = try await ProjectReader(directory: model, scope: scope)
        let work = Array(background.prefix(2050))
        try check(work.count == 2050 && ticket.count == 41, "Wrong stream inputs")
        var expectedWork = [UInt32](), expectedChat = [UInt32]()
        let a = try reader.generate(work, scope: scope, agent: 0, shareable: 0, limit: 2, audit: true) {
            expectedWork.append($0)
            return true
        }
        let c = try reader.generate(ticket, scope: scope, agent: 2, shareable: 0, limit: 2, audit: true) {
            expectedChat.append($0)
            return true
        }
        guard let agentHash = a.cacheSHA256, let chatHash = c.cacheSHA256 else {
            throw EngineError("Missing direct control audit")
        }
        try check(a.activeTokens == work.count + 1 && c.activeTokens == ticket.count + 1 &&
                  expectedWork.count == 2 && expectedChat.count == 2, "Wrong direct controls")
        func verify(_ slot: Int, _ count: Int, _ hash: String) throws {
            let post = try reader.auditBranch(scope: scope, agent: slot)
            try check(post.activeTokens == count && post.cacheSHA256 == hash, "Committed state changed")
        }
        try reader.reset(scope: scope)
        var boundaries = [Int]()
        for cancelling in [false, true] {
            var ran = false, cancelled = false
            var finished = [Result<ProjectUsage, Error>]()
            var agentIDs = [UInt32](), chatIDs = [UInt32]()
            let offer: (Int) -> ProjectChat? = { offset in
                guard !ran else { return nil }
                ran = true
                boundaries.append(offset)
                return ProjectChat(scope: scope, prompt: cancelling ? ticket + [198] : ticket,
                                   limit: 8, audit: true, cancelled: { cancelled },
                                   onToken: { token in
                    chatIDs.append(token)
                    if chatIDs.count != 2 { return true }
                    cancelled = cancelling
                    return false
                }, completion: { finished.append($0) })
            }
            let usage = try reader.generate(work, scope: scope, agent: 0, shareable: 0,
                                            limit: 8, audit: true, serviceChat: offer) { token in
                agentIDs.append(token)
                return agentIDs.count < 2
            }
            try check(ran && finished.count == 1 && chatIDs.count == 2 &&
                      usage.generated == 2 && agentIDs == expectedWork &&
                      usage.cacheSHA256 == agentHash, "Unexpected stream or agent result")
            switch finished[0] {
            case .success(let result):
                try check(!cancelling && result.generated == 2 && chatIDs == expectedChat &&
                          result.cacheSHA256 == chatHash, "Unexpected chat commit")
            case .failure(let error):
                try check(cancelling && cancelled && error is CancellationError, "Unexpected chat failure")
            }
            try verify(0, a.activeTokens, agentHash)
            try verify(2, c.activeTokens, chatHash)
        }
        var callbacks = 0, cancel = false
        do {
            _ = try reader.generate(ticket, scope: scope, agent: 0, shareable: 0, limit: 8,
                                    cancelled: { cancel }) { _ in
                callbacks += 1
                cancel = callbacks == 2
                return !cancel
            }
            throw EngineError("Cancelled agent committed")
        } catch is CancellationError {
            try check(callbacks == 2, "Unexpected cancellation point")
        }
        try verify(0, a.activeTokens, agentHash)
        try verify(2, c.activeTokens, chatHash)
        try check(boundaries == [1025, 1025], "Unexpected service boundary")
        try record(["schema": 1, "contract": "intentional-stop-and-cancellation",
                    "agent_ids": expectedWork, "chat_ids": expectedChat, "service_rows": boundaries,
                    "agent_active": a.activeTokens, "chat_active": c.activeTokens,
                    "agent_sha256": agentHash, "chat_sha256": chatHash, "state_checks": 6])
    }

    private static func chatTrial(mode: String, run: String, size: Int, cases: [Scenario],
                                  fixtures: URL, modelPath: URL, boot: Clock) async throws {
        try check(["chat-control", "chat-alone", "chat-fifo", "chat-turn", "chat-yield", "chat-contract",
                   "chat-capacity", "chat-isolation"].contains(mode),
                  "Unexpected chat schedule")
        let ticket: [UInt32] = [151644,872,198,2195,331,567,6236,13,3017,869,11727,1372,374,220,
                                22,15,19,24,16,21,13,17841,1172,448,279,4743,18509,315,847,11727,
                                1372,13,151645,198,151644,77091,198,151667,271,151668,271]
        let ticketHash = ticket.map(\.littleEndian).withUnsafeBytes { digest(Data($0)) }
        try check(ticketHash == "9184e018ecca3b0aabf06a16963b4556ceedb9c4a4d8556b07fba5baa1c6fa58",
                  "Chat fixture drift")
        func input(_ name: String) throws -> (Scenario, [UInt32]) {
            guard let c = cases.first(where: { $0.name == name }) else { throw EngineError("Missing agent") }
            let bytes = try Data(contentsOf: fixtures.appendingPathComponent(c.path))
            try check(digest(bytes) == c.sha256 && c.project == "orchard", "Invalid workload")
            return (c, try JSONDecoder().decode([UInt32].self, from: bytes))
        }
        let a = try input("agent_a"), b = try input("agent_b")
        let scope = try ProjectIdentity(account: "synthetic", project: "orchard",
                                        model: Data(repeating: 0, count: 32), execution: profile).scope
        if mode == "chat-capacity" {
            try check(size == 8192, "Use the 8K fixture for the chat limit")
            try await record(admissionContract(modelPath: modelPath, scope: scope, background: a.1, ticket: ticket))
            return
        }
        if mode == "chat-isolation" {
            try check(size == 8192, "Use the 8K fixture for the isolation checks")
            let baseline = try input("baseline"), chat = try input("chat")
            try await record(isolationContract(modelPath: modelPath, project: "orchard", profile: profile,
                                               baseline: baseline.1, agentA: a.1, agentB: b.1, chat: chat.1))
            return
        }
        if mode == "chat-contract" {
            try check(size == 8192, "Use the 8K fixture for the stream contract")
            try await streamContract(model: modelPath, scope: scope, background: a.1, ticket: ticket)
            return
        }
        let reference = mode == "chat-control", alone = reference || mode == "chat-alone"
        let old = try await reference ? PromptReader(directory: modelPath, kvBits: 4) : nil
        let tok = try await reference ? AutoTokenizer.from(modelFolder: modelPath) : nil
        let runner = try await reference ? nil : ProjectReader(directory: modelPath, scope: scope)
        let clock = Clock()
        let decode: ([UInt32]) -> String = { ids in
            if let tok { return tok.decode(tokens: ids.map(Int.init), skipSpecialTokens: true) }
            return runner!.decode(ids)
        }
        let chat = Events(clock, decode), arrival: Double = alone ? 0 : 0.25
        var start: Double?, boundary: Int?, response: Result<ProjectUsage, Error>?
        var checksums: [Int: String] = [:]
        var rows = [Record]()
        func row(_ events: Events, name: String, ordinal: Int, arrived: Double, started: Double,
                 reuse: Int, hash: String, active: Int, bytes: Int) throws -> Record {
            guard let first = events.first, let last = events.last, events.ids.count == 64,
                  first >= started, started >= arrived else { throw EngineError("Bad timing or token count") }
            return ["run": "\(run)-\(ordinal)", "case": name, "route": mode, "size": size, "sequence": ordinal,
                    "audit": true, "ids": events.ids, "reused": reuse, "cancelled": false,
                    "prompt_sha256": name == "ticket" ? ticketHash : (name == "agent_a" ? a.0.sha256 : b.0.sha256),
                    "arrived_s": arrived, "started_s": started, "queue_s": started-arrived,
                    "first_s": first, "last_s": last, "ttft_s": first-arrived,
                    "visible_s": events.visible.map { $0-arrived } as Any, "total_s": last-arrived,
                    "entry_ns": boot.start, "clock_ns": clock.start, "cache_bytes": active,
                    "cache_sha256": hash, "allocated_bytes": bytes]
        }
        func privateTurn() throws {
            guard let runner, start == nil else { throw EngineError("Chat was already served") }
            start = clock.seconds
            response = .success(try runner.generate(ticket, scope: scope, agent: 2, shareable: 0,
                                                     limit: 64, reuse: false, audit: true, onToken: chat.onToken))
        }
        let offer: (Int) -> ProjectChat? = { done in
            guard start == nil, clock.seconds >= arrival else { return nil }
            start = clock.seconds
            boundary = done
            return ProjectChat(scope: scope, prompt: ticket, limit: 64, audit: true, onToken: chat.onToken,
                               completion: { response = $0 })
        }
        func agent(_ args: (Scenario, [UInt32]), first: Bool) throws {
            guard let runner else { throw EngineError("Missing reader") }
            let (c, prompt) = args
            let events = Events(clock, decode)
            let when = clock.seconds
            let result = try runner.generate(prompt, scope: scope, agent: c.slot, shareable: c.project_tokens,
                                             limit: 64, audit: true,
                                             serviceChat: first && mode == "chat-yield" ? offer : nil,
                                             onToken: events.onToken)
            guard let hash = result.cacheSHA256 else { throw EngineError("Missing agent audit") }
            checksums[c.slot] = hash
            rows.append(try row(events, name: c.name, ordinal: c.slot, arrived: 0, started: when,
                                reuse: result.reused, hash: hash, active: result.activeBytes, bytes: result.allocatedBytes))
        }
        if !alone {
            try agent(a, first: true)
            if mode == "chat-turn" { try privateTurn() }
            try agent(b, first: false)
        }
        if let old {
            start = clock.seconds
            _ = try old.generate(ticket, limit: 64, independent: true, sink: TokenSink(chat.onToken))
            rows.append(try row(chat, name: "ticket", ordinal: 0, arrived: 0, started: start!, reuse: 0,
                                hash: old.activeDigest(ticket.count+63), active: (ticket.count+63)*46080,
                                bytes: old.allocatedBytes))
        } else if let runner {
            if mode == "chat-alone" || mode == "chat-fifo" { try privateTurn() }
            guard let start, let response else { throw EngineError("Chat never served") }
            let u = try response.get()
            guard let hash = u.cacheSHA256, u.reused == 0 && u.prefixUsed == 0 else {
                throw EngineError("Short chat used project context")
            }
            checksums[2] = hash
            var report = try row(chat, name: "ticket", ordinal: alone ? 0 : 2, arrived: arrival,
                                 started: start, reuse: 0, hash: hash, active: u.activeBytes, bytes: u.allocatedBytes)
            report["boundary"] = boundary as Any
            rows.append(report)
            for (slot, hash) in checksums {
                let state = try runner.auditBranch(scope: scope, agent: slot)
                try check(state.cacheSHA256 == hash, "Private branch changed")
            }
        }
        for item in rows { try record(item) }
    }
}

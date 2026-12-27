// Synthetic host-only tests. No checkpoint, GPU, application Keychain or user files.
import Foundation
import CryptoKit
import Darwin

#if OS_PROJECT_HASH_TEST
// Deterministic mutations on a synthetic fixture. No sleeps or assumptions
// about which of the three workers finishes first.
final class HashTestMutation: @unchecked Sendable {
    enum Action { case replace, truncate, replaceAfterJoin }
    static let shared = HashTestMutation()
    private let lock = NSLock()
    private var next: (URL, Action)?
    private var interrupt: (URL, () -> Void)?

    func arm(_ url: URL, _ action: Action) { lock.withLock { next = (url, action) } }
    func onFirstRead(_ url: URL, cancel: @escaping () -> Void) {
        lock.withLock { interrupt = (url, cancel) }
    }
    var fired: Bool { lock.withLock { next == nil } }
    static func afterRead(_ url: URL) throws { try shared.fire(url) }
    static func afterJoin() throws { try shared.fire(nil) }

    private func fire(_ file: URL?) throws {
        try lock.withLock {
            if let (target, cancel) = interrupt, file == target {
                interrupt = nil
                cancel()
                return
            }
            guard let (target, action) = next else { return }
            if action == .replaceAfterJoin {
                guard file == nil else { return }
            } else {
                guard file == target else { return }
            }
            if action == .truncate {
                let handle = try FileHandle(forWritingTo: target)
                defer { try? handle.close() }
                try handle.truncate(atOffset: 0)
            } else {
                try Data(contentsOf: target).write(to: target, options: .atomic)
            }
            next = nil
        }
    }
}
#endif

private final class TestKeys: ArchiveKeys {
    var material = SymmetricKey(size: .bits256)
    var calls = 0, forgets = 0
    var onAccess: (() -> Void)?
    var denyErase = false
    func key(for scope: String, create: Bool) throws -> SymmetricKey {
        calls += 1
        onAccess?()
        return material
    }
    func forget(_ scope: String) throws {
        forgets += 1
        if denyErase { throw ArchiveError.keyUnavailable }
    }
}

@main struct ArchiveChecks {
    @MainActor static func main() async throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: false,
                                               attributes: [.posixPermissions: 0o700])
        defer { try? FileManager.default.removeItem(at: scratch) }
        let project = scratch.appendingPathComponent("archive")
        let model = Data(repeating: 7, count: 32)
        func identity(_ account: String = "one", _ workspace: String = "orchard",
                      revision: String = "qwen3-affine-v1", bytes: Data? = nil) throws -> ProjectIdentity {
            try ProjectIdentity(account: account, project: workspace, model: bytes ?? model, execution: revision)
        }
        let owner = try identity(), keys = TestKeys()
        let entry = project.appendingPathComponent(owner.scope + ".prefix")
        let data = Data(repeating: 0x88, count: 2 * 1152)
        let prompts: [[UInt32]] = [[1,2],[3,4]]
        let budget = 750000
        var passed = [String]()
        func check(_ name: String, _ ok: Bool) {
            guard ok else { fatalError("Failed " + name) }
            passed.append(name)
        }
        func rejects(_ name: String, _ test: () throws -> Void) {
            do { try test() } catch { passed.append(name); return }
            fatalError("Accepted " + name)
        }
        func cancelled(_ name: String, before: Bool = true, _ test: @escaping () throws -> Void) async throws {
            try await Task { @MainActor in
                if before { withUnsafeCurrentTask { $0?.cancel() } }
                do { try test() }
                catch is CancellationError { return }
                fatalError("Ignored cancellation: " + name)
            }.value
            passed.append(name)
        }
        func connect(_ storing: Bool, _ who: ProjectIdentity = owner, _ bytes: Int = budget,
                     policy: ArchivePolicy = .optedIn) throws -> ProjectArchive {
            try ProjectArchive(folder: project, policy: policy, identity: who, budget: bytes,
                               keys: keys, save: storing ? (2,2) : nil)
        }
        func fill(_ file: ProjectArchive) throws {
            for index in 0..<2 {
                for layer in 0..<40 { try file.write(index, prompts[index], layer, data) }
            }
        }
        func store() throws {
            let file = try connect(true)
            try fill(file)
            try file.commit(revalidate: {})
        }
        func restore() throws -> Int {
            let file = try connect(false)
            for index in 0..<2 {
                for layer in 0..<40 {
                    guard try file.read(index, prompts[index], layer) == data else { throw ArchiveError.invalid }
                }
            }
            return file.transferred
        }
        let parts = CheckpointLease.metadata + CheckpointLease.weights
        let indexPath = scratch.appendingPathComponent("model.safetensors.index.json")
        func inventory(_ paths: [String]) throws -> Data {
            let entries = Dictionary(uniqueKeysWithValues: paths.enumerated().map { ("layer.\($0.offset)", $0.element) })
            return try JSONSerialization.data(withJSONObject: ["weight_map":entries], options: [.sortedKeys])
        }
        var hashes = Data()
        for (index, name) in parts.enumerated() {
            let count = name == "tokenizer.json" ? (256 << 10) + 41 :
                index < CheckpointLease.metadata.count ? 3 :
                name == CheckpointLease.weights[0] ? (4 << 20) + 13 : (8 << 20) + 27
            var source = name == indexPath.lastPathComponent ? try inventory(CheckpointLease.weights)
                : Data(repeating: UInt8(index), count: count)
            if count > 3 {
                for at in stride(from: 0, to: count, by: 8191) {
                    source[at] = UInt8(truncatingIfNeeded: index + at)
                }
            }
            try source.write(to: scratch.appendingPathComponent(name))
            hashes.append(contentsOf: [0,0,0,32])
            hashes.append(contentsOf: SHA256.hash(data: source))
        }
        let reference = Data(SHA256.hash(data: hashes))
        func lease(_ account: String = "one", _ revision: String = "v1") throws -> CheckpointLease {
            try CheckpointLease(directory: scratch, account: account, project: "orchard", execution: revision)
        }
        let originalLease = try lease()
        try await cancelled("cancelled before identity") { _ = try originalLease.identity() }
        check("streaming identity preserves all file hashes", try originalLease.fingerprint() == reference)
        check("repeated hash preserves file and block order", try originalLease.fingerprint() == reference)
        let expected = try ProjectIdentity(account: "one", project: "orchard", model: reference, execution: "v1")
        check("archive binding matches independent full-file digest", try originalLease.identity().binding == expected.binding)
        try await cancelled("cancelled cached identity") { _ = try originalLease.identity() }
        #if OS_PROJECT_HASH_TEST
        let stopped = try lease()
        // The parent arms the hook on the same actor before the child runs.
        // The caller can be cancelled by either a serial or a dispatch read.
        let hashing = Task { @MainActor in try stopped.identity() }
        HashTestMutation.shared.onFirstRead(scratch.appendingPathComponent(CheckpointLease.weights[1])) {
            hashing.cancel()
        }
        do { _ = try await hashing.value; fatalError("Accepted cancelled shard hash") }
        catch is CancellationError { passed.append("cancelled during shard read") }
        check("new task after cancelled hash", try stopped.identity().binding == expected.binding)
        #endif
        check("two mapped sources", originalLease.shards.count == 2 && originalLease.shards[0] != originalLease.shards[1])
        _ = try originalLease.identity()
        let tokPath = scratch.appendingPathComponent("tokenizer.json")
        try Data([8,7,5]).write(to: tokPath, options: [.atomic])
        rejects("replaced input after model load") { _ = try originalLease.identity() }
        check("changed tokenizer invalidates identity", try lease().fingerprint() != reference)
        #if OS_PROJECT_HASH_TEST
        let changed = try lease().fingerprint()
        func mutation(_ name: String, _ action: HashTestMutation.Action) throws {
            let path = scratch.appendingPathComponent(name)
            let bytes = try Data(contentsOf: path)
            let subject = try lease()
            HashTestMutation.shared.arm(path, action)
            do {
                _ = try subject.identity()
                fatalError("Accepted mutation during fingerprint")
            } catch ArchiveError.invalid where action != .truncate {
            } catch ArchiveError.incomplete where action == .truncate {
            }
            check("detected \(action) for \(name)", HashTestMutation.shared.fired)
            rejects("failed identity stays unavailable") { _ = try subject.identity() }
            if action == .truncate { try bytes.write(to: path, options: .atomic) }
            check("new lease verifies original bytes", try lease().fingerprint() == changed)
        }
        try mutation(CheckpointLease.weights[0], .replace)
        try mutation(CheckpointLease.weights[1], .truncate)
        try mutation("config.json", .replace)
        try mutation("tokenizer.json", .replaceAfterJoin)
        #endif
        try inventory(CheckpointLease.weights + ["third.safetensors"]).write(to: indexPath)
        rejects("unexpected shard") { _ = try lease() }
        try inventory([CheckpointLease.weights[0]]).write(to: indexPath)
        rejects("missing registered shard") { _ = try lease() }
        try inventory(CheckpointLease.weights).write(to: indexPath)
        let loaded = try lease()
        let revision = try loaded.identity()
        let firstShard = scratch.appendingPathComponent(CheckpointLease.weights[0])
        let copy = try Data(contentsOf: firstShard)
        try copy.write(to: firstShard, options: [.atomic])
        rejects("replaced weight file with identical bytes") { _ = try loaded.identity() }
        let pinned = try lease()
        check("content match on reload", try pinned.identity().binding == revision.binding)
        rejects("private write") { _ = try connect(true, policy: .privateSession) }
        rejects("private read") { _ = try connect(false, policy: .privateSession) }
        rejects("disabled") { _ = try connect(true, policy: .disabled) }
        try await cancelled("cancelled before key access") { _ = try connect(true) }
        check("no private key or file access", keys.calls == 0 && !FileManager.default.fileExists(atPath: project.path))
        keys.onAccess = { withUnsafeCurrentTask { $0?.cancel() } }
        try await cancelled("cancelled during key access", before: false) { _ = try connect(true) }
        keys.onAccess = nil
        check("aborted open removed pending file", !FileManager.default.fileExists(
            atPath: project.appendingPathComponent(".oscilla-prefix-v1.pending").path))
        rejects("insufficient quota") { _ = try connect(true, owner, 32) }
        rejects("missing") { _ = try connect(false) }
        do {
            let writer = try connect(true, revision)
            try pinned.authorize(writer, owner: revision.scope)
            check("same project and checkpoint accepted", writer.transferred == 52)
            rejects("foreign project bound to reader") { try pinned.authorize(writer, owner: "other") }
            let foreign = try lease("two")
            rejects("mismatched archive passed to reader") { try foreign.authorize(writer, owner: foreign.scope) }
            let stale = try lease("one", "v2")
            rejects("changed execution layout") { try stale.authorize(writer, owner: stale.scope) }
            pinned.revoke()
            rejects("lease revoked") { try pinned.authorize(writer, owner: revision.scope) }
            check("denials sent no cache data", writer.transferred == 52)
        }
        do {
            let writer = try connect(true, revision)
            let valid = try lease()
            try valid.authorize(writer, owner: revision.scope)
            try fill(writer)
            do {
                try writer.commit {
                    valid.revoke()
                    try valid.authorize(writer, owner: revision.scope)
                }
                fatalError("Published after revocation")
            } catch ProjectAccessError.revoked {
                check("reauthorize after flush", !FileManager.default.fileExists(atPath: entry.path))
            }
            rejects("cannot retry a revoked publication") { try writer.commit(revalidate: {}) }
        }
        try Data().write(to: scratch.appendingPathComponent(CheckpointLease.weights[1]))
        rejects("empty model shard") { _ = try lease() }
        try store()
        let original = try Data(contentsOf: entry)
        do {
            let file = try connect(false)
            try await cancelled("cancelled before read") { _ = try file.read(0, prompts[0], 0) }
            check("no cancelled record read", file.transferred == 52)
            rejects("cannot resume a cancelled read") { _ = try file.read(0, prompts[0], 0) }
        }
        do {
            let file = try connect(true)
            try await cancelled("cancelled before write") { try file.write(0, prompts[0], 0, data) }
            check("no cancelled record write", file.transferred == 52)
            rejects("cannot resume a cancelled write") { try file.write(0, prompts[0], 0, data) }
        }
        try await cancelled("cancelled after flush", before: false) {
            let writer = try connect(true)
            try fill(writer)
            try writer.commit { withUnsafeCurrentTask { $0?.cancel() } }
        }
        check("cancelled publication preserved old entry", try Data(contentsOf: entry) == original)
        check("round trip and length", try restore() == original.count)
        check("no raw cache rows", original.range(of: data) == nil)
        let permissions = try FileManager.default.attributesOfItem(atPath: entry.path)[.posixPermissions] as? NSNumber
        check("private mode", permissions?.intValue == 0o600)
        do {
            let file = try connect(false)
            check("first layer", try file.read(0, prompts[0], 0) == data)
            for layer in 1..<40 { _ = try file.read(0, prompts[0], layer) }
            check("prefix-only after edit", try file.read(1, [3,5], 0) == nil)
            rejects("continue after miss") { _ = try file.read(1, prompts[1], 0) }
        }
        check("width mismatch", try connect(false).read(0, [1], 0) == nil)
        rejects("out-of-order layer") { _ = try connect(false).read(0, prompts[0], 1) }
        rejects("other account") { _ = try connect(false, identity("two")) }
        rejects("other project") { _ = try connect(false, identity("one", "other")) }
        do {
            let second = try identity("two")
            let other = project.appendingPathComponent(second.scope + ".prefix")
            try FileManager.default.copyItem(at: entry, to: other)
            defer { try? FileManager.default.removeItem(at: other) }
            rejects("transplanted archive with same key") { _ = try connect(false, second) }
        }
        do {
            let changed = try connect(true)
            try changed.write(0, prompts[0], 0, data)
            rejects("interleaved write") { try changed.write(0, [1,3], 1, data) }
            rejects("poisoned writer") { try changed.write(0, prompts[0], 1, data) }
        }
        do {
            let changed = try connect(false)
            _ = try changed.read(0, prompts[0], 0)
            rejects("interleaved read") { _ = try changed.read(0, [1,3], 1) }
            rejects("poisoned reader") { _ = try changed.read(0, prompts[0], 1) }
        }
        rejects("changed execution profile") { _ = try connect(false, identity(revision: "different")) }
        rejects("changed model or tokenizer") { _ = try connect(false, identity(bytes: Data(repeating: 4, count: 32))) }
        let old = keys.material
        keys.material = SymmetricKey(size: .bits256)
        rejects("different key") { _ = try connect(false) }
        keys.material = old
        rejects("budget covers both generations") { _ = try connect(true, owner, original.count + 1) }
        rejects("incomplete commit") {
            let writer = try connect(true)
            try writer.write(0, prompts[0], 0, data)
            rejects("concurrent writer") { _ = try connect(true) }
            try writer.commit(revalidate: {})
        }
        check("retains prior version", try restore() == original.count)
        try Data([1,2,3]).write(to: project.appendingPathComponent(".oscilla-prefix-v1.pending"))
        check("interrupted read retains prior", try restore() == original.count)
        try store()
        check("interrupted file cleaned", try restore() == original.count &&
              !FileManager.default.fileExists(atPath: project.appendingPathComponent(".oscilla-prefix-v1.pending").path))
        // Change only files created inside this unique test directory.
        for index in [0, 74, 256, original.count-1] {
            var changed = original
            changed[index] ^= 1
            try changed.write(to: entry)
            rejects("damaged record \(index)") { _ = try restore() }
        }
        try original.dropLast().write(to: entry)
        rejects("truncation") { _ = try restore() }
        try original.write(to: entry)
        try store()
        os_project_simulate_failed_dir_sync()
        do {
            try store()
            fatalError("missing post-rename error")
        } catch ArchiveError.durabilityUnknown {
            check("post-rename failure is distinct", try restore() == original.count)
        }
        let replacement = try Data(contentsOf: entry)
        check("uncertain durability still published a valid replacement", original != replacement)
        var mixed = replacement
        mixed.replaceSubrange(112..<(112+2332), with: original[112..<(112+2332)])
        try mixed.write(to: entry)
        rejects("mixed generations") { _ = try restore() }
        try replacement.write(to: entry)
        try ProjectArchive.delete(folder: project, identity: owner, keys: keys)
        check("deletion removes file and key", keys.forgets == 1 && !FileManager.default.fileExists(atPath: entry.path))
        rejects("evicted entry") { _ = try connect(false) }
        let absent = scratch.appendingPathComponent("absent")
        try ProjectArchive.delete(folder: absent, identity: owner, keys: keys)
        check("missing archive revokes key", keys.forgets == 2)
        // The host retains the deletion identity for retries. It does not
        // reactivate a revoked reader or mint a replacement key.
        let retry = TestKeys()
        try original.write(to: entry)
        retry.denyErase = true
        do {
            try ProjectArchive.delete(folder: project, identity: owner, keys: retry)
            fatalError("Ignored key deletion failure")
        } catch ArchiveError.keyUnavailable {
            check("file removed before key retry", !FileManager.default.fileExists(atPath: entry.path))
        }
        retry.denyErase = false
        try ProjectArchive.delete(folder: project, identity: owner, keys: retry)
        check("direct host delete retry without key lookup", retry.forgets == 2 && retry.calls == 0)
        let missingParent = scratch.appendingPathComponent("removed")
        let nested = missingParent.appendingPathComponent("project")
        do {
            try ProjectArchive.delete(folder: nested, identity: owner, keys: retry)
            fatalError("Claimed deletion without the directory lease")
        } catch ArchiveError.unavailable {
            check("no key change without exclusive lease", retry.forgets == 2)
        }
        try FileManager.default.createDirectory(at: missingParent, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        try ProjectArchive.delete(folder: nested, identity: owner, keys: retry)
        check("retry after directory recovery", retry.forgets == 3 && retry.calls == 0)
        do {
            let writer = try connect(true)
            withExtendedLifetime(writer) {
                rejects("cannot delete while writing") {
                    try ProjectArchive.delete(folder: project, identity: owner, keys: keys)
                }
                check("writer key remains available", keys.forgets == 2)
            }
        }
        let target = scratch.appendingPathComponent("outside")
        try original.write(to: target)
        try FileManager.default.createSymbolicLink(at: entry, withDestinationURL: target)
        rejects("symlink read") { _ = try restore() }
        rejects("symlink write") { try store() }
        check("symlink target unchanged", try Data(contentsOf: target) == original)
        let summary: [String:Any] = ["checks": passed, "passed": passed.count, "keys": "synthetic"]
        FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys]))
        print()
    }
}

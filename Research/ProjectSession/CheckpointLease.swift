import Foundation
import CryptoKit
import Darwin
#if OS_PROJECT_PARALLEL_HASH
import Dispatch
#endif

// The checkpoint must remain immutable while mapped. Pin every input descriptor
// before the reader opens and reject a replacement during or after initialization.
private final class PinnedInput {
    let name: String
    private let url: URL
    private let fd: Int32
    private let stamp: stat
    var source: ProjectSource {
        ProjectSource(device: UInt64(truncatingIfNeeded: stamp.st_dev), inode: stamp.st_ino,
                      bytes: UInt64(stamp.st_size))
    }
    init(_ folder: URL, _ name: String) throws {
        self.name = name
        url = folder.appendingPathComponent(name)
        let descriptor = Darwin.open(url.path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)
        guard descriptor >= 0 else { throw ArchiveError.unavailable }
        var s = stat()
        guard fstat(descriptor, &s) == 0, s.st_mode & S_IFMT == S_IFREG, s.st_size > 0 else {
            Darwin.close(descriptor)
            throw ArchiveError.invalid
        }
        stamp = s
        fd = descriptor
    }
    deinit { Darwin.close(fd) }
    func verify() throws {
        var live = stat(), named = stat()
        func original(_ s: stat) -> Bool {
            s.st_dev == stamp.st_dev && s.st_ino == stamp.st_ino && s.st_size == stamp.st_size &&
            s.st_mtimespec.tv_sec == stamp.st_mtimespec.tv_sec &&
            s.st_mtimespec.tv_nsec == stamp.st_mtimespec.tv_nsec &&
            s.st_ctimespec.tv_sec == stamp.st_ctimespec.tv_sec &&
            s.st_ctimespec.tv_nsec == stamp.st_ctimespec.tv_nsec
        }
        guard fstat(fd, &live) == 0, fstatat(AT_FDCWD, url.path, &named, 0) == 0,
              original(live), original(named) else { throw ArchiveError.invalid }
    }
    func stream(_ storage: UnsafeMutableRawBufferPointer,
                checkpoint: () throws -> Void = { try Task.checkCancellation() },
                _ sink: (UnsafeRawBufferPointer) -> Void) throws {
        try verify()
        var offset = 0
        while offset < stamp.st_size {
            try checkpoint()
            let size = min(storage.count, Int(stamp.st_size) - offset)
            let n = Darwin.pread(fd, storage.baseAddress, size, off_t(offset))
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { throw ArchiveError.incomplete }
            try checkpoint()
            sink(UnsafeRawBufferPointer(start: storage.baseAddress, count: n))
            offset += n
            #if OS_PROJECT_HASH_TEST
            if offset == n { try HashTestMutation.afterRead(url) }
            #endif
        }
        try verify()
    }
    func checkIndex(_ expected: [String]) throws {
        guard stamp.st_size <= 16 << 20 else { throw ArchiveError.invalid }
        var raw = Data()
        let page = UnsafeMutableRawBufferPointer.allocate(byteCount: 65536, alignment: 64)
        defer { page.deallocate() }
        try stream(page) { raw.append(contentsOf: $0) }
        guard let obj = try JSONSerialization.jsonObject(with: raw) as? [String: Any],
              let map = obj["weight_map"] as? [String: String],
              Set(map.values) == Set(expected) else { throw ArchiveError.invalid }
    }
}

#if OS_PROJECT_PARALLEL_HASH
// A batch owns one set of immutable descriptor references and one read
// buffer. Only one worker runs each batch. The owner joins every worker
// before inspecting results, including when a file has changed or failed.
private final class FingerprintBatch: @unchecked Sendable {
    private let files: ArraySlice<PinnedInput>
    private let bytes: Int
    private let lock = NSLock()
    private var result: Result<[Data], Error>?
    private var cancelled = false

    init(_ files: ArraySlice<PinnedInput>, bytes: Int) {
        self.files = files
        self.bytes = bytes
    }

    func cancel() { lock.withLock { cancelled = true } }
    private func checkpoint() throws {
        if lock.withLock({ cancelled }) { throw CancellationError() }
    }

    func run() {
        let completed = Result {
            let storage = UnsafeMutableRawBufferPointer.allocate(byteCount: bytes, alignment: 64)
            defer { storage.deallocate() }
            return try files.map { file in
                var hash = SHA256()
                try file.stream(storage, checkpoint: checkpoint) { hash.update(bufferPointer: $0) }
                return Data(hash.finalize())
            }
        }
        lock.withLock { result = completed }
    }

    func orderedHashes() throws -> [Data] {
        guard let completed = lock.withLock({ result }) else { throw ArchiveError.incomplete }
        return try completed.get()
    }
}
#endif

// One lease belongs to one reader. All use is serialized by the reader's owner.
// A change in the authorized project, execution profile or any input breaks reuse.
final class CheckpointLease: ProjectAuthorization {
    static let metadata = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                           "added_tokens.json", "merges.txt", "vocab.json", "model.safetensors.index.json"]
    static let weights = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    let scope: String, directory: URL
    private let account: String, project: String, execution: String
    private let files: [PinnedInput]
    private var pinned: ProjectIdentity?
    private(set) var active = true
    var shards: [ProjectSource] { files.suffix(Self.weights.count).map(\.source) }

    init(directory: URL, account: String, project: String, execution: String) throws {
        try Task.checkCancellation()
        self.directory = directory.standardizedFileURL
        self.account = account
        self.project = project
        self.execution = execution
        scope = try ProjectIdentity(account: account, project: project,
                                    model: Data(repeating: 0, count: 32), execution: execution).scope
        let paths = Self.metadata + Self.weights
        files = try paths.map { try PinnedInput(directory, $0) }
        try files[Self.metadata.count - 1].checkIndex(Self.weights)
        try validate()
    }

    func validate() throws {
        try Task.checkCancellation()
        guard active else { throw ProjectAccessError.revoked }
        for item in files { try item.verify() }
        try Task.checkCancellation()
    }

    func fingerprint() throws -> Data {
        try validate()
        var all = SHA256()
        #if OS_PROJECT_PARALLEL_HASH
        let split = Self.metadata.count
        guard Self.weights.count == 2, files.count == split + 2 else { throw ArchiveError.invalid }
        let batches = [
            FingerprintBatch(files[..<split], bytes: 256 << 10),
            FingerprintBatch(files[split..<(split + 1)], bytes: 4 << 20),
            FingerprintBatch(files[(split + 1)...], bytes: 4 << 20),
        ]
        // Dispatch workers do not inherit the caller's Swift task. Relay
        // cancellation while waiting and drain the bounded set before exit.
        let workers = DispatchGroup()
        for batch in batches {
            DispatchQueue.global().async(group: workers) { batch.run() }
        }
        while workers.wait(timeout: .now() + .milliseconds(20)) == .timedOut {
            if Task.isCancelled {
                batches.forEach { $0.cancel() }
                workers.wait()
                throw CancellationError()
            }
        }
        try Task.checkCancellation()
        // Frame hashes in registration order, independent of completion order.
        for batch in batches {
            for hash in try batch.orderedHashes() {
                all.update(data: Data([0,0,0,32]))
                all.update(data: hash)
            }
        }
        #else
        let storage = UnsafeMutableRawBufferPointer.allocate(byteCount: 4 << 20, alignment: 64)
        defer { storage.deallocate() }
        for file in files {
            var hash = SHA256()
            try file.stream(storage) { hash.update(bufferPointer: $0) }
            all.update(data: Data([0,0,0,32]))
            all.update(data: Data(hash.finalize()))
        }
        #endif
        #if OS_PROJECT_HASH_TEST
        try HashTestMutation.afterJoin()
        #endif
        try validate()
        return Data(all.finalize())
    }

    func identity() throws -> ProjectIdentity {
        try validate()
        if let pinned { return pinned }
        let result = try ProjectIdentity(account: account, project: project, model: fingerprint(), execution: execution)
        try Task.checkCancellation()
        pinned = result
        return result
    }
    func archiveBinding() throws -> Data { try identity().binding }
    func revoke() {
        active = false
        pinned = nil
    }
}

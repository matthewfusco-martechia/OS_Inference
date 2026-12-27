// Apple host adapter for the isolated research executable. The engine provides
// validated complete chunks. This adapter never sees the agent's private suffix.
import Foundation
import CryptoKit
import Security
import Darwin

enum ArchiveError: Error {
    case disabled, unavailable, keyUnavailable, invalid, incomplete, overBudget, durabilityUnknown
}
enum ArchivePolicy { case disabled, privateSession, optedIn }

private func digest(_ bytes: Data) -> Data { Data(SHA256.hash(data: bytes)) }
private func number(_ x: Int) -> Data { withUnsafeBytes(of: UInt32(x).bigEndian) { Data($0) } }
private func int32(_ bytes: Data.SubSequence) -> Int {
    bytes.reduce(0) { $0 * 256 + Int($1) }
}
private func bound(_ fields: [Data]) -> Data {
    fields.reduce(into: Data()) { result, field in
        result.append(number(field.count))
        result.append(field)
    }
}

struct ProjectIdentity {
    let scope: String
    let binding: Data

    init(account: String, project: String, model: Data, execution: String) throws {
        guard !account.isEmpty, !project.isEmpty, !execution.isEmpty, model.count == 32 else {
            throw ArchiveError.invalid
        }
        let owner = digest(bound([Data(account.utf8), Data(project.utf8)]))
        scope = owner.map { String(format: "%02x", $0) }.joined()
        binding = digest(bound([Data("oscilla-research-prefix-v1".utf8), owner, model, Data(execution.utf8)]))
    }
}

protocol ArchiveKeys {
    func key(for scope: String, create: Bool) throws -> SymmetricKey
    func forget(_ scope: String) throws
}

// Only for a signed application with the data protection Keychain entitlement.
// A locked or inaccessible item never causes a downgrade to plaintext or a file key.
struct DeviceKeys: ArchiveKeys {
    private func query(_ scope: String) -> [String:Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "ai.oscilla.research.project-prefix.v1",
         kSecAttrAccount as String: scope, kSecUseDataProtectionKeychain as String: true,
         kSecAttrSynchronizable as String: false]
    }
    func key(for scope: String, create: Bool) throws -> SymmetricKey {
        var search = query(scope)
        search[kSecReturnData as String] = true
        var value: CFTypeRef?
        let status = SecItemCopyMatching(search as CFDictionary, &value)
        if status == errSecSuccess, let bytes = value as? Data, bytes.count == 32 {
            return SymmetricKey(data: bytes)
        }
        guard status == errSecItemNotFound && create else { throw ArchiveError.keyUnavailable }
        var add = query(scope)
        let key = SymmetricKey(size: .bits256)
        add[kSecValueData as String] = key.withUnsafeBytes { Data($0) }
        add[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        let result = SecItemAdd(add as CFDictionary, nil)
        if result == errSecDuplicateItem { return try self.key(for: scope, create: false) }
        guard result == errSecSuccess else { throw ArchiveError.keyUnavailable }
        return key
    }
    func forget(_ scope: String) throws {
        let status = SecItemDelete(query(scope) as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw ArchiveError.keyUnavailable }
    }
}

final class ProjectArchive: ProjectRecords {
    var recordScope: String { identity.scope }
    var recordBinding: Data { identity.binding }
    private var currentIDs: [UInt32] = []
    private static let layers = 40, tagBytes = 28, headerBytes = 24
    private let file: OpaquePointer
    private let key: SymmetricKey
    private let identity: ProjectIdentity
    private let writer: Bool
    private var generation = Data()
    private(set) var width = 0, chunks = 0, transferred = 0
    private var next = 0, stopped = false, cumulative = SHA256()
    var size: Int { os_project_size(file) }
    private var layerBytes: Int { width * 1152 }
    private static func length(width: Int, chunks: Int) throws -> Int {
        guard (1...2048).contains(width), (1...128).contains(chunks), width * chunks < 131072 else {
            throw ArchiveError.invalid
        }
        return headerBytes + tagBytes + chunks * (32 + tagBytes + layers * (1152 * width + tagBytes))
    }

    init(folder: URL, policy: ArchivePolicy, identity: ProjectIdentity, budget: Int, keys: any ArchiveKeys,
         save: (width: Int, chunks: Int)? = nil) throws {
        guard policy == .optedIn else { throw ArchiveError.disabled }
        guard budget > 0 else { throw ArchiveError.overBudget }
        try Task.checkCancellation()
        self.identity = identity
        writer = save != nil
        let planned = try save.map { try Self.length(width: $0.width, chunks: $0.chunks) } ?? 0
        guard planned <= budget else { throw ArchiveError.overBudget }
        guard let opened = os_project_open(folder.path, identity.scope, UInt64(budget), UInt64(planned))
        else { throw ArchiveError.unavailable }
        do {
            try Task.checkCancellation()
            let material = try keys.key(for: identity.scope, create: writer)
            try Task.checkCancellation()
            guard material.bitCount == 256 else { throw ArchiveError.keyUnavailable }
            key = material
        } catch {
            os_project_close(opened)
            throw error
        }
        file = opened
        if let save {
            width = save.width
            chunks = save.chunks
            let salt = withUnsafeBytes(of: UUID().uuid) { Data($0) }
            try seal(number(width) + number(chunks) + salt, index: 0)
            generation = salt
        } else {
            let header = try open(Self.headerBytes, index: 0)
            width = int32(header.prefix(4))
            chunks = int32(header[4..<8])
            generation = Data(header.suffix(16))
            guard try Self.length(width: width, chunks: chunks) == size else { throw ArchiveError.invalid }
        }
    }
    deinit { os_project_close(file) }

    static func delete(folder: URL, identity: ProjectIdentity, keys: any ArchiveKeys) throws {
        guard let lease = os_project_forget(folder.path, identity.scope) else { throw ArchiveError.unavailable }
        defer { os_project_close(lease) }
        try keys.forget(identity.scope)
    }

    // A cancelled transfer must not expose data or be resumed by another
    // task. Closing the handle rolls back any unpublished replacement.
    private func checkpoint() throws {
        if Task.isCancelled {
            stopped = true
            throw CancellationError()
        }
    }

    private func seal(_ data: Data, index: Int) throws {
        let aad = identity.binding + generation + number(index)
        let box = try AES.GCM.seal(data, using: key, authenticating: aad)
        try checkpoint()
        guard let payload = box.combined, payload.count == data.count + Self.tagBytes,
              payload.withUnsafeBytes({ os_project_write(file, $0.baseAddress, $0.count) })
        else { throw ArchiveError.incomplete }
        transferred += payload.count
        try checkpoint()
    }
    private func open(_ count: Int, index: Int) throws -> Data {
        let aad = identity.binding + generation + number(index)
        var payload = Data(count: count + Self.tagBytes)
        guard payload.withUnsafeMutableBytes({ os_project_read(file, $0.baseAddress, $0.count) })
        else { throw ArchiveError.incomplete }
        transferred += payload.count
        try checkpoint()
        let data = try AES.GCM.open(AES.GCM.SealedBox(combined: payload), using: key, authenticating: aad)
        try checkpoint()
        return data
    }
    private func tokens(_ ids: [UInt32]) -> Data {
        // Hash the complete preceding sequence. IDs are never written to disk.
        ids.map(\.littleEndian).withUnsafeBytes { cumulative.update(bufferPointer: $0) }
        return Data(cumulative.finalize())
    }
    private func validate(chunk: Int, layer: Int) throws {
        try checkpoint()
        guard !stopped, chunk == next / Self.layers, layer == next % Self.layers else {
            throw ArchiveError.invalid
        }
    }
    func write(_ chunk: Int, _ ids: [UInt32], _ layer: Int, _ data: Data) throws {
        try validate(chunk: chunk, layer: layer)
        guard writer, chunk < chunks, ids.count == width, data.count == layerBytes else {
            throw ArchiveError.invalid
        }
        if layer == 0 {
            currentIDs = ids
            try seal(tokens(ids), index: next + chunk + 1)
        } else if currentIDs != ids {
            stopped = true
            throw ArchiveError.invalid
        }
        try seal(data, index: next + chunk + 2)
        next += 1
    }
    // Require the host to supply the post-flush lease check at every call site.
    func commit(revalidate: () throws -> Void) throws {
        guard writer, !stopped, next == Self.layers * chunks, transferred == size else {
            throw ArchiveError.incomplete
        }
        stopped = true
        try Task.checkCancellation()
        guard os_project_flush_pending(file) else { throw ArchiveError.incomplete }
        try Task.checkCancellation()
        try revalidate()
        try Task.checkCancellation()
        switch os_project_publish(file) {
        case 1: return
        case 2: throw ArchiveError.durabilityUnknown
        default: throw ArchiveError.incomplete
        }
    }
    func read(_ chunk: Int, _ ids: [UInt32], _ layer: Int) throws -> Data? {
        try validate(chunk: chunk, layer: layer)
        guard !writer else { throw ArchiveError.invalid }
        if layer == 0 {
            guard chunk < chunks, ids.count == width,
                  try open(32, index: next + chunk + 1) == tokens(ids) else {
                stopped = true
                return nil
            }
            currentIDs = ids
        } else if currentIDs != ids {
            stopped = true
            throw ArchiveError.invalid
        }
        let data = try open(layerBytes, index: next + chunk + 2)
        next += 1
        return data
    }
}

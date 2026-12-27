import Foundation

// Trusted host contracts. Host code authenticates access to the project before
// creating a reader. A project scope alone cannot authorize another archive.
package struct ProjectSource: Equatable {
    package let device, inode, bytes: UInt64
    package init(device: UInt64, inode: UInt64, bytes: UInt64) {
        self.device = device
        self.inode = inode
        self.bytes = bytes
    }
}

package protocol ProjectRecords: AnyObject {
    var recordScope: String { get }
    var recordBinding: Data { get }
    func read(_ chunk: Int, _ ids: [UInt32], _ layer: Int) throws -> Data?
    func write(_ chunk: Int, _ ids: [UInt32], _ layer: Int, _ bytes: Data) throws
}

package protocol ProjectAuthorization: AnyObject {
    var scope: String { get }
    var directory: URL { get }
    var shards: [ProjectSource] { get }
    func validate() throws
    func archiveBinding() throws -> Data
    func revoke()
}

package enum ProjectAccessError: Error { case mismatched, revoked, nonempty, deferForMemory }

/// Owned by one ProjectReader. The reader checks the byte-exact scope and
/// holds its execution lock for the entire operation, including both callbacks.
/// Revocation and erasure are independent. A failed erasure leaves no route
/// back to inference. The host must finish it before reusing this scope.
final class ProjectRemoval {
    private enum State { case active, pending, removed }
    private var state: State = .active

    var revoked: Bool { state != .active }

    func forget(revoke: () -> Void, remove: () throws -> Void) rethrows {
        if state == .removed { return }
        if state == .active {
            state = .pending
            revoke()
        }
        try remove()
        state = .removed
    }
}

extension ProjectAuthorization {
    // The caller holds the reader lane. Reset and forget must remain possible
    // even after revocation or replacement of a checkpoint input.
    func requireActive(owner: String) throws {
        try Task.checkCancellation()
        try validate()
        guard !owner.isEmpty, owner.utf8.elementsEqual(scope.utf8) else {
            throw ProjectAccessError.mismatched
        }
        try Task.checkCancellation()
    }

    func authorize(_ records: any ProjectRecords, owner: String) throws {
        try requireActive(owner: owner)
        guard owner.utf8.elementsEqual(records.recordScope.utf8) else {
            throw ProjectAccessError.mismatched
        }
        let binding = try archiveBinding()
        guard !binding.isEmpty, binding == records.recordBinding else { throw ProjectAccessError.mismatched }
        try requireActive(owner: owner)
    }
}

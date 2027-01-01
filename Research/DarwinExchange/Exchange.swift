import Foundation
import CryptoKit
import Darwin

// Isolated synthetic target only. Never discovers or opens endpoints.
// Source-only. All operations are injected. No entry point or descriptor discovery.
final class BeforeOutput {
    enum Failure: Error { case refused }
    private var used = false

    // Serial use only. Each transport callback must enforce the same absolute
    // deadline, cancellation and a single owner. A nil read means verified EOF.
    func check(_ frame: Data, stdout: Data, precommit: Data,
               checkBudget: () throws -> Void,
               replyPending: () throws -> Bool,
               sendAndClose: (Data) throws -> Void,
               readReply: (Int) throws -> Data?) throws {
        guard !used else { throw Failure.refused }
        used = true
        try checkBudget()
        guard frame.count == 1376, frame.prefix(8) == Data("FITEND01".utf8),
              precommit.count == 32, precommit.contains(where: { $0 != 0 }),
              frame.dropFirst(8).prefix(32) == precommit,
              stdout.last == 10, stdout.count <= 8388608,
              frame.dropFirst(40).prefix(32) == Data(SHA256.hash(data: stdout)),
              !(try replyPending()) else { throw Failure.refused }

        var expected = Data("FITACK01".utf8)
        expected.append(contentsOf: SHA256.hash(data: frame))
        try checkBudget()
        try sendAndClose(frame)
        var reply = Data()
        while true {
            try checkBudget()
            let part = try readReply(expected.count + 1 - reply.count)
            try checkBudget()
            guard let chunk = part else { break }
            guard !chunk.isEmpty, chunk.count <= expected.count - reply.count
            else { throw Failure.refused }
            reply.append(chunk)
        }
        guard reply == expected else { throw Failure.refused }
        try checkBudget()
    }
}

private enum Reject: Error { case transport }

private struct Wire {
    let end: UInt64

    func check() throws {
        guard DispatchTime.now().uptimeNanoseconds < end else { throw Reject.transport }
    }

    func configure(_ fd: Int32, _ direction: Int32) throws {
        var st = stat()
        let flags = fcntl(fd, F_GETFL)
        guard fstat(fd, &st) == 0, (st.st_mode & mode_t(S_IFMT)) == mode_t(S_IFIFO),
              flags >= 0, (flags & O_ACCMODE) == direction,
              fcntl(fd, F_SETFD, FD_CLOEXEC) == 0,
              fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { throw Reject.transport }
    }

    func awaitFD(_ fd: Int32, _ events: Int16, pending: Bool = false) throws -> Bool {
        while true {
            let now = DispatchTime.now().uptimeNanoseconds
            guard now < end else { throw Reject.transport }
            let ms = pending ? 0 : Int32((end - now + 999999) / 1000000)
            var item = pollfd(fd: fd, events: events, revents: 0)
            let n = Darwin.poll(&item, 1, ms)
            if n < 0 && errno == EINTR { continue }
            try check()
            if n == 0 && pending { return false }
            guard n == 1, item.revents & Int16(POLLERR | POLLNVAL) == 0,
                  item.revents & events != 0 ||
                  (events == Int16(POLLIN) && item.revents & Int16(POLLHUP) != 0)
            else { throw Reject.transport }
            return true
        }
    }

    func send(_ fd: Int32, _ data: Data) throws {
        try data.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
            guard let start = buffer.baseAddress else { throw Reject.transport }
            var offset = 0
            while offset < buffer.count {
                _ = try awaitFD(fd, Int16(POLLOUT))
                let n = Darwin.write(fd, start.advanced(by: offset), buffer.count - offset)
                if n < 0 && (errno == EINTR || errno == EAGAIN) { continue }
                guard n > 0 else { throw Reject.transport }
                offset += n
            }
        }
        guard Darwin.close(fd) == 0 else { throw Reject.transport }
        try check()
    }

    func readReply(_ limit: Int) throws -> Data? {
        guard (1...41).contains(limit) else { throw Reject.transport }
        var bytes = [UInt8](repeating: 0, count: limit)
        while true {
            _ = try awaitFD(4, Int16(POLLIN))
            let n = bytes.withUnsafeMutableBytes { Darwin.read(4, $0.baseAddress!, limit) }
            if n < 0 && (errno == EINTR || errno == EAGAIN) { continue }
            guard n >= 0 else { throw Reject.transport }
            if n == 0 { return nil }
            return Data(bytes.prefix(n))
        }
    }
}

@main
enum Fixture {
    static func main() throws {
        let wire = Wire(end: DispatchTime.now().uptimeNanoseconds + 2_000_000_000)
        guard CommandLine.arguments.count == 1 else { throw Reject.transport }
        signal(SIGPIPE, SIG_IGN)
        try wire.configure(3, O_WRONLY)
        try wire.configure(4, O_RDONLY)
        var input = stat()
        var output = stat()
        var diagnostic = stat()
        guard getpgrp() == getpid(), getsid(0) == getpid(),
              fstat(0, &input) == 0, input.st_mode & mode_t(S_IFMT) == mode_t(S_IFCHR),
              (fcntl(0, F_GETFL) & O_ACCMODE) == O_RDONLY,
              fstat(1, &output) == 0, fstat(2, &diagnostic) == 0,
              output.st_ino != diagnostic.st_ino else { throw Reject.transport }
        for (fd, st) in [(Int32(1), output), (Int32(2), diagnostic)] {
            guard st.st_mode & mode_t(S_IFMT) == mode_t(S_IFREG),
                  st.st_nlink == 0, st.st_size == 0, st.st_uid == geteuid(),
                  st.st_mode & 0o077 == 0,
                  (fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDWR else { throw Reject.transport }
        }
        let stdout = Data([UInt8(123), 125, 10])
        let pin = Data(repeating: 90, count: 32)
        var frame = Data("FITEND01".utf8)
        frame.append(pin)
        frame.append(contentsOf: SHA256.hash(data: stdout))
        frame.append(Data(repeating: 0, count: 1304))
        let hash = SHA256.hash(data: frame).map { String(format: "%02x", $0) }.joined()
        guard hash == "734a7bebf9428cb1c8c5697c1538610d919208b4f75ce28b3e0653bb4e04cd2c"
        else { throw Reject.transport }
        try BeforeOutput().check(frame, stdout: stdout, precommit: pin,
            checkBudget: wire.check,
            replyPending: { try wire.awaitFD(4, Int16(POLLIN), pending: true) },
            sendAndClose: { try wire.send(3, $0) }, readReply: wire.readReply)
        guard Darwin.close(4) == 0 else { throw Reject.transport }
        try wire.check()
        let wrote = stdout.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            Darwin.write(STDOUT_FILENO, bytes.baseAddress!, bytes.count)
        }
        guard wrote == stdout.count, Darwin.close(STDOUT_FILENO) == 0 else { throw Reject.transport }
        try wire.check()
    }
}

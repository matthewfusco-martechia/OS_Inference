// CPU-only logical view over the evaluated affine4 cache. No MLX operations.
import CryptoKit
import Foundation

struct ActiveKV {
    enum Failure: Error { case layout, extent, prefix, history }
    static let checkpoint = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
    static let roles = ["KC", "KS", "KB", "VC", "VS", "VB"]

    let profile, promptSHA: String
    let n, pitch, k, v: Int

    init(profile: String, promptSHA: String, n: Int, pitch: Int) throws {
        guard ["k32", "v32"].contains(profile), (1...32704).contains(n),
              (n + 63...33792).contains(pitch), UInt16(littleEndian: 1) == 1,
              promptSHA.utf8.count == 64,
              promptSHA.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
        else { throw Failure.layout }
        self.profile = profile
        self.promptSHA = promptSHA
        self.n = n
        self.pitch = pitch
        k = profile == "k32" ? 32 : 64
        v = profile == "k32" ? 64 : 32
    }

    struct Mark: Equatable {
        let active: Int
        let planes: [String]
        let root: String
        var record: [String: Any] {
            ["active_tokens": active, "active_bytes": active * 48640,
             "planes": planes, "sha256": root]
        }
    }

    static func hex(_ hash: SHA256.Digest) -> String {
        hash.map { String(format: "%02x", $0) }.joined()
    }

    func stride(_ i: Int) -> Int { i % 3 == 0 ? 64 : 256 / (i % 6 < 3 ? k : v) }

    // Consume one borrowed plane at a time. The owning tensor arrays outlive the call.
    func snapshot(rows: Int, read: (Int) throws -> Data) throws -> Mark {
        guard rows == n || rows == n + 63 else { throw Failure.extent }
        let header = Data("oscilla-kv-v1|\(Self.checkpoint)|\(promptSHA)|\(n)|\(rows)|40|8|4|\(k)|\(v)\n".utf8)
        var root = SHA256()
        root.update(data: header)
        root.update(data: Data("root\n".utf8))
        var planes: [String] = []
        for i in 0..<240 {
            let size = stride(i)
            let digest: String = try autoreleasepool {
                let plane = try read(i)
                guard plane.count == 8 * pitch * size else { throw Failure.extent }
                var h = SHA256()
                h.update(data: header)
                h.update(data: Data("\(i / 6)|\(Self.roles[i % 6])|\(size)\n".utf8))
                plane.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                    for head in 0..<8 {
                        let start = head * pitch * size
                        h.update(bufferPointer: UnsafeRawBufferPointer(rebasing: bytes[start..<(start + rows * size)]))
                    }
                }
                return Self.hex(h.finalize())
            }
            root.update(data: Data((digest + "\n").utf8))
            planes.append(digest)
        }
        return Mark(active: rows, planes: planes, root: Self.hex(root.finalize()))
    }

    func finish(before: Mark, read: (Int) throws -> Data) throws -> [String: Any] {
        let after = try snapshot(rows: n, read: read)
        guard before == after else { throw Failure.prefix }
        let final = try snapshot(rows: n + 63, read: read)
        return ["schema": 1, "profile": profile, "key": k, "value": v,
                "checkpoint": Self.checkpoint, "prompt_sha256": promptSHA, "pitch": pitch,
                "prefill": before.record, "prefix_after_decode": after.root, "final": final.record]
    }
}

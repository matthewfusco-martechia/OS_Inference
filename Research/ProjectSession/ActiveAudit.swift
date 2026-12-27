
// Appended to a build-local copy of PromptReader.swift for the two unchanged
// fresh/live controls only. Hash active rows after all GPU work has drained.
import CryptoKit
extension PromptReader {
    func activeDigest(_ count: Int) throws -> String {
        guard kvBits == 4, count > 0, count <= capacity, cache.count == 40 else {
            throw EngineError("Invalid active cache size")
        }
        var hash = SHA256()
        let planes = cache.flatMap { $0.innerState() }
        guard planes.count == 240 else { throw EngineError("Expected all cache planes") }
        for (index, tensor) in planes.enumerated() {
            let rowBytes = index % 3 == 0 ? 64 : 4
            let view = tensor.asData(access: .noCopy)
            guard view.data.count == 8 * capacity * rowBytes else { throw EngineError("Changed cache layout") }
            view.data.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
                for head in 0..<8 {
                    let start = buf.baseAddress!.advanced(by: head * capacity * rowBytes)
                    hash.update(bufferPointer: UnsafeRawBufferPointer(start: start, count: count * rowBytes))
                }
            }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

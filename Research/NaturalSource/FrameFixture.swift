// Standalone synthetic known-answer test. No model, input or transport.
import Foundation
import CryptoKit

private enum ActiveKV {
    enum Failure: Error { case history }
    static func hex(_ bytes: SHA256.Digest) -> String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }
}

@main
enum FrameFixture {
    static func main() throws {
        do {
            // BEGIN FIXTURE
            func fixtureOnly() throws {
                let words = [UInt32](repeating: 0, count: 326)
                let stdout = Data([UInt8(123), 125, 10])
            func frame(_ precommit: Data) throws -> Data {
                guard precommit.count == 32, precommit.contains(where: { $0 != 0 }),
                      words.count == 326, stdout.last == 10, stdout.count <= 8388608
                else { throw ActiveKV.Failure.history }
                var bytes = Data("FITEND01".utf8)
                bytes.append(precommit)
                bytes.append(contentsOf: SHA256.hash(data: stdout))
                for word in words {
                    var little = word.littleEndian
                    Swift.withUnsafeBytes(of: &little) { bytes.append(contentsOf: $0) }
                }
                guard bytes.count == 1376 else { throw ActiveKV.Failure.history }
                return bytes
            }
                let synthetic = try frame(Data(repeating: 90, count: 32))
                guard ActiveKV.hex(SHA256.hash(data: synthetic)) == "734a7bebf9428cb1c8c5697c1538610d919208b4f75ce28b3e0653bb4e04cd2c"
                else { throw ActiveKV.Failure.history }
            }
            try fixtureOnly()
            // END FIXTURE
            // Standalone byte-order case, excluded from the disabled source map.
            do {
                let words = (0..<326).map { UInt32(0x01020304 + $0 * 65539) }
                let stdout = Data("{\"test\":1}\n".utf8)
            func frame(_ precommit: Data) throws -> Data {
                guard precommit.count == 32, precommit.contains(where: { $0 != 0 }),
                      words.count == 326, stdout.last == 10, stdout.count <= 8388608
                else { throw ActiveKV.Failure.history }
                var bytes = Data("FITEND01".utf8)
                bytes.append(precommit)
                bytes.append(contentsOf: SHA256.hash(data: stdout))
                for word in words {
                    var little = word.littleEndian
                    Swift.withUnsafeBytes(of: &little) { bytes.append(contentsOf: $0) }
                }
                guard bytes.count == 1376 else { throw ActiveKV.Failure.history }
                return bytes
            }
                let data = try frame(Data((0..<32).map { UInt8($0) }))
                guard ActiveKV.hex(SHA256.hash(data: data)) == "aef5c89a28c8901aa1d5a2246007ce5598f698560fc6b28604d8aa6d9d88ad82"
                else { throw ActiveKV.Failure.history }
            }
        }
    }
}

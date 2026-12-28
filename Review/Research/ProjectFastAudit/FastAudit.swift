// One fresh, synchronous 32K K32/V64 turn. Only digests leave this helper.
import CryptoKit
import Foundation
import MLX
import OscillaEngine

final class FastAudit {
    // These identities cover the original input bytes, including the final
    // LF for project rows only. No held-out or newly supplied prompts.
    private static let agents = [
        "52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23",
        "541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7",
    ]
    private static let archives = [
        "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
        "05cc91505cbdbc8eefd908023cd56bf20d99f31c1b14151d63fc11845f406d69",
    ]
    private let layout: ActiveKV
    private let before: ActiveKV.Mark
    private let addresses: [UInt]
    private var closed = false

    private init(_ layout: ActiveKV, _ before: ActiveKV.Mark, _ addresses: [UInt]) {
        self.layout = layout
        self.before = before
        self.addresses = addresses
    }

    private static func identify(_ prompt: [UInt32]) throws -> String {
        guard prompt.count == 32704, prompt.allSatisfy({ $0 < 151936 }) else {
            throw ActiveKV.Failure.history
        }
        var input = try JSONEncoder().encode(prompt)
        let bare = ActiveKV.hex(SHA256.hash(data: input))
        if archives.contains(bare) { return bare }
        input.append(10)
        let terminated = ActiveKV.hex(SHA256.hash(data: input))
        guard agents.contains(terminated) else { throw ActiveKV.Failure.history }
        return terminated
    }

    // Check each entire allocation before reading any plane. Adjacent planes
    // are legitimate, aliases or overlaps are not. Addresses stay in process.
    private static func locations(_ layout: ActiveKV, _ buffers: [OscBuffer]) throws -> [UInt] {
        guard buffers.count == 240 else { throw ActiveKV.Failure.layout }
        var ranges = [Range<UInt>]()
        for (i, buffer) in buffers.enumerated() {
            guard let base = buffer.data, buffer.bytes == 8 * layout.pitch * layout.stride(i) else {
                throw ActiveKV.Failure.extent
            }
            let start = UInt(bitPattern: base)
            let (end, overflow) = start.addingReportingOverflow(UInt(buffer.bytes))
            guard !overflow else { throw ActiveKV.Failure.extent }
            ranges.append(start..<end)
        }
        let ordered = ranges.sorted { $0.lowerBound < $1.lowerBound }
        for (a, b) in zip(ordered, ordered.dropFirst()) where a.upperBound > b.lowerBound {
            throw ActiveKV.Failure.extent
        }
        return ranges.map(\.lowerBound)
    }

    private static func plane(_ layout: ActiveKV, _ i: Int, _ buffer: OscBuffer,
                              _ tensor: MLXArray) throws -> Data {
        let width = i % 3 == 0 ? 16 : layout.stride(i) / 2
        let view = tensor.asData(access: .noCopy)
        guard tensor.dtype == (i % 3 == 0 ? .uint32 : .bfloat16),
              view.shape == [1, 8, layout.pitch, width],
              Array(view.strides.suffix(3)) == [layout.pitch * width, width, 1],
              let base = buffer.data, view.data.count == buffer.bytes,
              view.data.withUnsafeBytes({ (raw: UnsafeRawBufferPointer) in
                  raw.baseAddress == UnsafeRawPointer(base)
              }) else { throw ActiveKV.Failure.extent }
        return view.data
    }

    // Invoke directly before osc_generate, after eval(tensors). The timed
    // path returns before JSON encoding, address checks or any tensor read.
    static func begin(enabled: Bool, prompt: [UInt32], capacity: Int, reused: Int,
                      independent: Bool, limit: Int, buffers: [OscBuffer],
                      tensors: [MLXArray]) throws -> FastAudit? {
        guard enabled else { return nil }
        guard !independent, reused == 0, limit == 64, capacity == 33792, tensors.count == 240
        else { throw ActiveKV.Failure.history }
        let layout = try ActiveKV(profile: "k32", promptSHA: identify(prompt),
                                  n: prompt.count, pitch: capacity)
        let addresses = try locations(layout, buffers)
        let mark = try withExtendedLifetime(tensors) {
            try layout.snapshot(rows: layout.n) { try plane(layout, $0, buffers[$0], tensors[$0]) }
        }
        return FastAudit(layout, mark, addresses)
    }

    // Invoke once after native drain. The caller separately checks that
    // 64 predictions were delivered and the native cursor consumed 32,767 IDs.
    func finish(buffers: [OscBuffer], tensors: [MLXArray]) throws -> [String: Any] {
        guard !closed else { throw ActiveKV.Failure.history }
        closed = true
        guard tensors.count == 240, try Self.locations(layout, buffers) == addresses
        else { throw ActiveKV.Failure.extent }
        return try withExtendedLifetime(tensors) {
            try layout.finish(before: before) { try Self.plane(layout, $0, buffers[$0], tensors[$0]) }
        }
    }
}

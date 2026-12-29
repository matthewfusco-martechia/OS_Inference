// Host-only checks on evaluated synthetic inputs. Never on the timed path.
import Foundation
import MLX

enum FragmentAudit {
    static func aligned(_ address: UInt) -> Bool {
        address != 0 && address % 16 == 0
    }

    static func inputs(_ q: MLXArray, _ state: [MLXArray], _ capacity: Int) -> Bool {
        guard state.count == 6, q.asData(access: .noCopy).strides.last == 1 else { return false }
        for (i, x) in state.enumerated() {
            let width = i % 3 == 0 ? 16 : 2
            let pitches = x.asData(access: .noCopy).strides
            guard x.shape == [1, 8, capacity, width],
                  Array(pitches.suffix(3)) == [capacity * width, width, 1] else { return false }
        }
        return true
    }

    // Independent consumer ordering, using the two row coordinates and
    // four successive columns per half described by the NAX ABI.
    private static func nativeOffsets(_ value: Bool) -> [Int] {
        var offsets = [Int]()
        offsets.reserveCapacity(32768)
        for h in 0..<8 {
            for f in 0..<16 {
                let blockRow = value ? (f / 2) % 2 : f % 2
                let blockCol = value ? 2 * (f / 4) + (f % 2) : f / 2
                for lane in 0..<32 {
                    let a = lane / 4
                    let r = blockRow * 16 + ((a & 4) | ((lane / 2) & 3))
                    let c = blockCol * 16 + 4 * ((a & 2) | (lane & 1))
                    for e in 0..<8 {
                        let row = r + (e / 4) * 8
                        offsets.append(row * 1024 + h * 128 + c + e % 4)
                    }
                }
            }
        }
        return offsets
    }

    // Returns nil on a layout failure. The suffix starts with any historical
    // rows at the mixed seam and extends through the last live row.
    static func inverse(_ image: MLXArray, _ plain: MLXArray,
                        _ start: Int, _ end: Int, _ value: Bool) -> Int? {
        guard 0 < start, start < end, end < 32704 else { return nil }
        return withExtendedLifetime((image, plain)) { () -> Int? in
            let a = image.asData(access: .noCopy)
            let b = plain.asData(access: .noCopy)
            for x in [a, b] {
                guard x.dType == .bfloat16, x.shape == [1, end, 8, 128],
                      Array(x.strides.suffix(3)) == [1024, 128, 1],
                      x.data.count == end * 2048 else { return nil }
            }
            let offsets = nativeOffsets(value)
            let boundary = (start / 32) * 32768
            return a.data.withUnsafeBytes { (p: UnsafeRawBufferPointer) -> Int? in
                b.data.withUnsafeBytes { (q: UnsafeRawBufferPointer) -> Int? in
                    guard let ap = p.baseAddress, let bp = q.baseAddress,
                          aligned(UInt(bitPattern: ap)), aligned(UInt(bitPattern: bp)) else { return nil }
                    var diff = 0
                    for base in stride(from: 0, to: boundary, by: 32768) {
                        for (dst, src) in offsets.enumerated() {
                            let actual = p.load(fromByteOffset: 2 * (base + dst), as: UInt16.self)
                            let expected = q.load(fromByteOffset: 2 * (base + src), as: UInt16.self)
                            if actual != expected { diff += 1 }
                        }
                    }
                    for i in boundary..<(end * 1024) {
                        let actual = p.load(fromByteOffset: 2 * i, as: UInt16.self)
                        let expected = q.load(fromByteOffset: 2 * i, as: UInt16.self)
                        if actual != expected { diff += 1 }
                    }
                    return diff
                }
            }
        }
    }
}

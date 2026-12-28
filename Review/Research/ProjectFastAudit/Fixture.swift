// Interpreter-only stand-ins for the two borrowed buffer APIs. The test
// concatenates this file with the hash helper and the unchanged audit logic.
enum DType { case uint32, bfloat16 }
enum Access { case noCopy }
struct OscBuffer {
    var data: UnsafeMutableRawPointer?
    var bytes: Int
}
struct MLXArray {
    var dtype: DType
    var data: Data
    var shape, strides: [Int]
    func asData(access: Access) -> Self { self }
}

func reject(_ body: () throws -> Void) {
    do { try body(); fatalError("accepted invalid buffer evidence") }
    catch is ActiveKV.Failure {}
    catch { fatalError("unexpected failure") }
}

extension FastAudit {
    static func exercise() throws -> [String: Any] {
        let timed = try begin(enabled: false, prompt: [], capacity: 0, reused: 0,
                              independent: false, limit: 64, buffers: [], tensors: [])
        precondition(timed == nil)
        let layout = try ActiveKV(profile: "k32", promptSHA: agents[0], n: 3, pitch: 68)
        let count = layout.pitch * 48640
        let memory = UnsafeMutableRawPointer.allocate(byteCount: count, alignment: 64)
        defer { memory.deallocate() }
        var buffers = [OscBuffer](), tensors = [MLXArray]()
        var offset = 0
        for i in 0..<240 {
            let width = [16, 4, 4, 16, 2, 2][i % 6]
            let bytes = [64, 8, 8, 64, 4, 4][i % 6] * layout.pitch * 8
            let base = memory.advanced(by: offset)
            for h in 0..<8 {
                base.advanced(by: h * bytes / 8).initializeMemory(
                    as: UInt8.self, repeating: UInt8(i + h), count: bytes / 8)
            }
            buffers.append(OscBuffer(data: base, bytes: bytes))
            tensors.append(MLXArray(dtype: i % 3 == 0 ? .uint32 : .bfloat16,
                                    data: Data(bytesNoCopy: base, count: bytes, deallocator: .none),
                                    shape: [1, 8, layout.pitch, width],
                                    strides: [8 * layout.pitch * width, layout.pitch * width, width, 1]))
            offset += bytes
        }
        precondition(offset == count)
        let falseIDs = [UInt32](repeating: 5, count: 32704)
        reject { _ = try identify(falseIDs) }
        reject {
            _ = try begin(enabled: true, prompt: falseIDs, capacity: 33792, reused: 2044,
                          independent: false, limit: 64, buffers: buffers, tensors: tensors)
        }
        var invalid = buffers
        invalid[239].data = invalid[238].data
        reject { _ = try locations(layout, invalid) }
        invalid = buffers
        invalid[1].data = invalid[1].data!.advanced(by: -1)
        reject { _ = try locations(layout, invalid) }
        invalid = buffers
        invalid.swapAt(1, 4)
        reject { _ = try locations(layout, invalid) }
        reject { _ = try plane(layout, 0, buffers[0], tensors[3]) }
        var broken = tensors[0]
        broken.strides[1] -= 1
        reject { _ = try plane(layout, 0, buffers[0], broken) }
        broken = tensors[1]
        broken.dtype = .uint32
        reject { _ = try plane(layout, 1, buffers[1], broken) }
        let addresses = try locations(layout, buffers)
        let before = try layout.snapshot(rows: 3) { try plane(layout, $0, buffers[$0], tensors[$0]) }
        func turn() -> FastAudit { FastAudit(layout, before, addresses) }
        invalid = buffers
        invalid.swapAt(0, 3)
        var shuffled = tensors
        shuffled.swapAt(0, 3)
        reject { _ = try turn().finish(buffers: invalid, tensors: shuffled) }
        // First mutate one active prefix byte, then restore it and change the
        // last active byte and first padding byte of the final head instead.
        let base = buffers[239].data!.advanced(by: 7 * layout.pitch * 4)
        base.storeBytes(of: UInt8(2), toByteOffset: 11, as: UInt8.self)
        reject { _ = try turn().finish(buffers: buffers, tensors: tensors) }
        base.storeBytes(of: UInt8(246), toByteOffset: 11, as: UInt8.self)
        base.storeBytes(of: UInt8(9), toByteOffset: 66 * 4 - 1, as: UInt8.self)
        base.storeBytes(of: UInt8(8), toByteOffset: 66 * 4, as: UInt8.self)
        let test = turn()
        let receipt = try test.finish(buffers: buffers, tensors: tensors)
        reject { _ = try test.finish(buffers: buffers, tensors: tensors) }
        return receipt
    }
}

FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: FastAudit.exercise()))

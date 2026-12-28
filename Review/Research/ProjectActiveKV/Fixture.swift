// Concatenate after ActiveKV.swift for the synthetic CPU interpreter test.
func fixture(_ profile: String) throws -> [String: Any] {
    let a = try ActiveKV(profile: profile, promptSHA: String(repeating: "a", count: 64), n: 3, pitch: 68)
    func data(_ i: Int, _ damage: Int = -1, _ at: Int = 0) -> Data {
        let width = a.stride(i)
        var bytes = Data(repeating: UInt8(i), count: 8 * a.pitch * width)
        for h in 0..<8 {
            let lo = h * a.pitch * width
            bytes[lo] = UInt8((11*i + h) % 251)
            bytes[lo + 3 * width] = 253
            bytes[lo + 66 * width - 1] = 254
        }
        if i == damage { bytes[7 * a.pitch * width + at] ^= 1 }
        return bytes
    }
    let before = try a.snapshot(rows: 3) { data($0) }
    let out = try a.finish(before: before) { data($0) }
    let padded = try a.snapshot(rows: 66) { data($0, 239, 66 * a.stride(239)) }
    let normal = try a.snapshot(rows: 66) { data($0) }
    let changed = try a.snapshot(rows: 66) { data($0, 239, 66 * a.stride(239) - 1) }
    precondition(padded == normal && changed != normal && changed.planes[239] != normal.planes[239])
    do {
        _ = try a.finish(before: before) { data($0, 7, 2 * a.stride(7)) }
        fatalError("prefix mutation accepted")
    } catch ActiveKV.Failure.prefix {}
    do {
        _ = try a.snapshot(rows: 3) { data($0 == 1 ? 4 : $0) }
        fatalError("opposite tensor stride accepted")
    } catch ActiveKV.Failure.extent {}
    return out
}
let fake = try ["k32","v32"].map { try fixture($0) }
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: fake, options: [.sortedKeys]))

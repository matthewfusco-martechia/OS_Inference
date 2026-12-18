// EXP-0062: MLX-free parts of the single weight copy - the no-copy view plan (incl. the unaligned-file fallback's
// rejections), the mmap switch, the mapping accessors and residency, and the memory counters. The MLX side runs as
// BaselineBench's OSCILLA_MLX_ALIAS_SELFTEST=1 (experiments/EXP-0062/PLAN.md H62-U).
import Foundation
import Metal
import XCTest

@testable import OscillaCore

final class WeightMappingTests: XCTestCase {
    func info(_ dtype: String, _ shape: [Int], at off: Int) -> TensorInfo {
        let eb = MappedTensorViewPlan.elementBytes(dtype) ?? 1
        return TensorInfo(dtype: dtype, shape: shape, fileOffset: off, byteCount: shape.reduce(1, *) * eb)
    }

    /// A safetensors file whose data section starts at `dataStartMod16` (mod 16).
    static func write(_ es: [(String, String, [Int], [UInt8])], dataStartMod16: Int = 0) throws -> URL {
        var parts: [String] = []
        var off = 0
        for (name, dtype, shape, bytes) in es {
            let s = shape.map(String.init).joined(separator: ",")
            parts.append("\"\(name)\":{\"dtype\":\"\(dtype)\",\"shape\":[\(s)],\"data_offsets\":[\(off),\(off + bytes.count)]}")
            off += bytes.count
        }
        var header = "{" + parts.joined(separator: ",") + "}"
        while (8 + header.utf8.count) % 16 != dataStartMod16 { header += " " }
        var d = Data()
        var n = UInt64(header.utf8.count).littleEndian
        withUnsafeBytes(of: &n) { d.append(contentsOf: $0) }
        d.append(contentsOf: Array(header.utf8))
        for e in es { d.append(contentsOf: e.3) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("oscilla-e62-\(UUID().uuidString).safetensors")
        try d.write(to: url)
        return url
    }

    static let entries: [(String, String, [Int], [UInt8])] = [
        ("w", "U32", [4, 8], (0 ..< 128).map { UInt8($0 & 255) }),
        ("s", "BF16", [8], (0 ..< 16).map { UInt8(($0 * 3) & 255) }),
        ("f", "F32", [4], (0 ..< 16).map { UInt8(($0 * 5) & 255) }),
    ]

    func testAlignedTensorsBecomeWordViews() throws {
        let t = [
            "w": info("U32", [4, 8], at: 64), "s": info("BF16", [4, 1], at: 192), "n": info("BF16", [3], at: 208),
            "f": info("F32", [2, 2], at: 224),
        ]
        let p = try MappedTensorViewPlan(tensors: t, mappingLength: 16384)
        XCTAssertEqual(p.wholeWords, 4096)
        XCTAssertTrue(p.rejected.isEmpty, "\(p.rejected)")
        XCTAssertEqual(p.views["w"]?.wordStart, 16)
        XCTAssertEqual(p.views["w"]?.wordCount, 32)
        XCTAssertEqual(p.views["n"]?.wordCount, 2)
        XCTAssertEqual(p.views["n"]?.elementCount, 3)
        XCTAssertEqual(p.viewBytes, 128 + 8 + 6 + 16)
    }

    /// The unaligned-file fallback: every tensor that cannot be a view is rejected with a reason (the caller keeps its
    /// copy of exactly these).
    func testUnviewableTensorsAreRejectedWithAReason() throws {
        let t = [
            "odd2": info("U32", [4], at: 66), "bf16at2": info("BF16", [4], at: 130), "u64at4": info("U64", [2], at: 260),
            "past": info("U32", [8], at: 16384 - 16),
            "dtype": TensorInfo(dtype: "F8_E4M3", shape: [4], fileOffset: 512, byteCount: 4),
            "count": TensorInfo(dtype: "U32", shape: [4], fileOffset: 1024, byteCount: 12), "ok": info("U32", [4], at: 2048),
            "u8at4": info("U8", [5], at: 4096),
        ]
        let p = try MappedTensorViewPlan(tensors: t, mappingLength: 16384)
        XCTAssertEqual(Set(p.views.keys), ["ok", "u8at4"])
        XCTAssertEqual(Set(p.rejected.keys), ["odd2", "bf16at2", "u64at4", "past", "dtype", "count"])
        XCTAssertTrue(p.rejected["odd2"]!.contains("not aligned"))
        XCTAssertTrue(p.rejected["past"]!.contains("outside"))
    }

    func testWholeArrayLimits() {
        XCTAssertThrowsError(try MappedTensorViewPlan(tensors: [:], mappingLength: 16386)) {
            XCTAssertEqual($0 as? MappedTensorViewError, .lengthNotWordMultiple(16386))
        }
        let big = (Int(Int32.max) + 1) * 4
        XCTAssertThrowsError(try MappedTensorViewPlan(tensors: [:], mappingLength: big)) {
            XCTAssertEqual($0 as? MappedTensorViewError, .tooManyWords(big / 4))
        }
        let q4b = (2_263_022_544 + 16383) / 16384 * 16384  // Qwen3-4B 4-bit realigned
        XCTAssertNoThrow(try MappedTensorViewPlan(tensors: [:], mappingLength: q4b))
        XCTAssertGreaterThan(q4b, Int(Int32.max))
    }

    func testMapSwitchParsing() throws {
        XCTAssertEqual(try WeightMapMode.fromEnvironment([:]), .privateMapping)
        XCTAssertEqual(try WeightMapMode.fromEnvironment(["OSCILLA_WEIGHTS_MAP": ""]), .privateMapping)
        XCTAssertEqual(try WeightMapMode.fromEnvironment(["OSCILLA_WEIGHTS_MAP": "shared"]), .sharedMapping)
        XCTAssertEqual(try WeightMapMode.fromEnvironment(["OSCILLA_WEIGHTS_MAP": "private"]), .privateMapping)
        XCTAssertThrowsError(try WeightMapMode.fromEnvironment(["OSCILLA_WEIGHTS_MAP": "MAP_SHARED"]))
    }

    /// Both flags: same bytes, page-aligned base, every tensor inside the mapping, the plan aliases a 16-aligned file
    /// completely, and residency is reported (the file was just written, so it is resident).
    func testMappingAccessorsAndResidencyBothFlags() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let url = try Self.write(Self.entries)
        defer { try? FileManager.default.removeItem(at: url) }
        for mode in WeightMapMode.allCases {
            let f = try SafeTensorsFile(url: url, device: dev, mapping: mode)
            XCTAssertEqual(f.mapMode, mode)
            let page = Int(getpagesize())
            XCTAssertEqual(Int(bitPattern: f.mappingBase) % page, 0)
            XCTAssertEqual(f.mappingLength, (f.fileSize + page - 1) / page * page)
            for (name, i) in f.tensors {
                XCTAssertTrue(f.mappingContains(try f.rawPointer(name), bytes: i.byteCount), name)
            }
            let base = UnsafeRawPointer(f.mappingBase)
            XCTAssertTrue(f.mappingContains(base, bytes: f.mappingLength))
            XCTAssertFalse(f.mappingContains(base, bytes: f.mappingLength + 1))
            XCTAssertFalse(f.mappingContains(base + f.mappingLength, bytes: 1))
            let p = try MappedTensorViewPlan(tensors: f.tensors, mappingLength: f.mappingLength)
            XCTAssertEqual(p.views.count, Self.entries.count)
            for (name, v) in p.views { XCTAssertEqual(base + 4 * v.wordStart, try f.rawPointer(name), name) }
            let r = try XCTUnwrap(f.residentBytes())
            XCTAssertGreaterThan(r, 0)
            XCTAssertLessThanOrEqual(r, f.mappingLength)
            let fr = try XCTUnwrap(MemoryResidency.fileResidentBytes(path: url.path))
            XCTAssertEqual(fr.size, f.fileSize)
            XCTAssertGreaterThan(fr.resident, 0)
        }
    }

    /// The engine refuses an unaligned file (no engine fallback on this tip); the view plan still classifies it.
    func testUnalignedFileRefusedByEngineAndRejectedByPlan() throws {
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let url = try Self.write(Self.entries, dataStartMod16: 2)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertThrowsError(try SafeTensorsFile(url: url, device: dev, mapping: .sharedMapping)) {
            guard case SafeTensorsError.alignment = $0 else { return XCTFail("\($0)") }
        }
        let f = try SafeTensorsFile(url: url, device: dev, requireGPUAlignment: false, mapping: .sharedMapping)
        let p = try MappedTensorViewPlan(tensors: f.tensors, mappingLength: f.mappingLength)
        XCTAssertTrue(p.views.isEmpty)
        XCTAssertEqual(p.rejected.count, Self.entries.count)
    }

    func testResidencyOfAnonymousMemoryAndCounters() throws {
        let n = 64 * Int(getpagesize())
        let p = try XCTUnwrap(mmap(nil, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0))
        defer { munmap(p, n) }
        XCTAssertEqual(MemoryResidency.residentBytes(p, length: n), 0)  // nothing touched yet
        memset(p, 1, n / 2)
        XCTAssertEqual(MemoryResidency.residentBytes(p, length: n), n / 2)
        let s = ProcessMemorySnapshot.take()
        XCTAssertGreaterThan(s.physFootprint, 0)
        XCTAssertGreaterThan(s.faults, 0)
        XCTAssertNil(s.physicalEstimate)
        let h = HostVMSnapshot.take()
        XCTAssertGreaterThan(h.pageSize, 0)
        XCTAssertGreaterThan(h.free + h.active + h.inactive + h.wired, 0)
    }

    func testBalloonStopsAtCapAndReleases() {
        let b = PressureBalloon()
        let r = b.inflate(stepBytes: 1 << 20, capBytes: 4 << 20, weightsResident: { nil })
        XCTAssertEqual(r.stopReason, "cap")
        XCTAssertEqual(r.bytes, 4 << 20)
        XCTAssertEqual(r.steps.count, 5)
        b.release()
    }
}

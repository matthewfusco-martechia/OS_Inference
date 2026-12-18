// EXP-0031: read-only safetensors file mapped once and exposed to Metal without a copy (DESIGN.md s3).
// The whole file is mmapped (page-aligned base, length rounded up to the page size) and wrapped in ONE
// MTLBuffer created with bytesNoCopy; each tensor is a byte offset into it.
// EXP-0062: the mmap flag is an explicit switch (WeightMapMode, env OSCILLA_WEIGHTS_MAP, default private = unchanged),
// and the mapping is exposed (base, length, containment, page residency) so MLX can alias it instead of holding a
// second copy (BaselineBench NativeMode.swift, "single weight copy") and so its physical residency can be measured.
import Foundation
import Metal
#if !OSCILLA_APP_SINGLE_MODULE  // the iOS bench app compiles these sources into one module
import OscillaKernels
#endif

public enum SafeTensorsError: Error, CustomStringConvertible {
    case io(String)
    case format(String)
    case missing(String)
    case alignment(String)
    public var description: String {
        switch self {
        case .io(let s): "io: \(s)"
        case .format(let s): "format: \(s)"
        case .missing(let s): "missing tensor: \(s)"
        case .alignment(let s): "alignment: \(s)"
        }
    }
}

public struct TensorInfo: Sendable {
    public let dtype: String
    public let shape: [Int]
    /// Byte offset from the start of the FILE (8 + header + data_offsets[0]).
    public let fileOffset: Int
    public let byteCount: Int
}

/// EXP-0062: how the weights file is mapped (both PROT_READ, so neither can write the file).
/// - private (MAP_PRIVATE, the default since EXP-0031): on the iPhone a CPU read after Metal has used the bytesNoCopy
///   buffer charged the whole file to phys_footprint (EXP-0047, 4B: +2,159 MB, 5 of 5) [HW-VALIDATE];
/// - shared (MAP_SHARED): the same order cost 1-4 MB there (EXP-0047); the M4 showed no speed change (EXP-0055).
/// Env OSCILLA_WEIGHTS_MAP=private|shared (unset or empty = private); anything else is refused, never defaulted.
public enum WeightMapMode: String, Sendable, CaseIterable {
    case privateMapping = "private"
    case sharedMapping = "shared"

    public static let environmentName = "OSCILLA_WEIGHTS_MAP"

    public static func fromEnvironment(_ env: [String: String] = ProcessInfo.processInfo.environment) throws
        -> WeightMapMode
    {
        guard let v = env[environmentName], !v.isEmpty else { return .privateMapping }
        guard let m = WeightMapMode(rawValue: v) else {
            throw SafeTensorsError.format("\(environmentName)=\(v): expected private or shared")
        }
        return m
    }

    public var mmapFlags: Int32 { self == .sharedMapping ? MAP_SHARED : MAP_PRIVATE }
}

public final class SafeTensorsFile: @unchecked Sendable {
    public let url: URL
    public let buffer: MTLBuffer
    public let tensors: [String: TensorInfo]
    /// True when the MTLBuffer aliases the mapping (no copy was made).
    public let noCopy: Bool
    /// EXP-0062: the mmap flag this file was mapped with.
    public let mapMode: WeightMapMode
    /// EXP-0062: size of the file in bytes (the mapping is this rounded up to the page size).
    public let fileSize: Int
    private let base: UnsafeMutableRawPointer
    private let mappedLength: Int

    /// EXP-0062: the read-only whole-file mapping (page-aligned base; `mappingLength` = file size rounded up to the page
    /// size), for another runtime to wrap WITHOUT a copy. Valid while this object lives: whoever wraps it must keep a
    /// reference to this object. PROT_READ: never write through it.
    public var mappingBase: UnsafeMutableRawPointer { base }
    public var mappingLength: Int { mappedLength }

    /// EXP-0062: true when [p, p + bytes) lies inside the mapping (proof that a wrapped tensor was not copied).
    public func mappingContains(_ p: UnsafeRawPointer, bytes: Int) -> Bool {
        let lo = UInt(bitPattern: UnsafeRawPointer(base)), q = UInt(bitPattern: p)
        return q >= lo && bytes >= 0 && q - lo <= UInt(mappedLength) && UInt(bytes) <= UInt(mappedLength) - (q - lo)
    }

    /// EXP-0062: bytes of the mapping resident in physical memory (mincore over every page; asking does not fault
    /// anything in). A property of the FILE's pages (page cache / VM object), whoever touched them; for a clean
    /// mapping it is NOT part of phys_footprint. nil if mincore fails.
    public func residentBytes() -> Int? { MemoryResidency.residentBytes(base, length: mappedLength) }

    /// `requireGPUAlignment`: reject tensors whose file offset is not naturally aligned (needed for binding them to
    /// Metal). Pass false for files only read on the host (test fixtures).
    /// `mapping`: EXP-0062 mmap flag; nil = WeightMapMode.fromEnvironment() (default private, unchanged).
    public init(url: URL, device: MTLDevice, requireGPUAlignment: Bool = true, mapping: WeightMapMode? = nil) throws {
        self.url = url
        let mode = try mapping ?? WeightMapMode.fromEnvironment()
        mapMode = mode
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw SafeTensorsError.io("open \(url.path)") }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0 else { throw SafeTensorsError.io("fstat") }
        let size = Int(st.st_size)
        let page = Int(getpagesize())
        let length = (size + page - 1) / page * page
        guard let p = mmap(nil, length, PROT_READ, mode.mmapFlags, fd, 0), p != MAP_FAILED else {
            throw SafeTensorsError.io("mmap")
        }
        base = p
        mappedLength = length
        fileSize = size
        // EXP-0062 (as EXP-0048): a throw below leaves the object uninitialised, so deinit never runs: unmap here.
        var initialised = false
        defer { if !initialised { munmap(p, length) } }

        guard size >= 8 else { throw SafeTensorsError.format("short file") }
        let headerLen = Int(p.loadUnaligned(as: UInt64.self).littleEndian)
        guard 8 + headerLen <= size else { throw SafeTensorsError.format("header length") }
        let headerData = Data(bytes: p + 8, count: headerLen)
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafeTensorsError.format("header json")
        }
        var t: [String: TensorInfo] = [:]
        for (name, v) in json where name != "__metadata__" {
            guard let d = v as? [String: Any], let dtype = d["dtype"] as? String, let shape = d["shape"] as? [Int],
                let offs = d["data_offsets"] as? [Int], offs.count == 2
            else { throw SafeTensorsError.format("entry \(name)") }
            let fileOffset = 8 + headerLen + offs[0]
            let elem = dtype == "U32" || dtype == "F32" || dtype == "I32" ? 4 : (dtype == "BF16" || dtype == "F16" ? 2 : 1)
            // Metal reads u32 / bf16 at natural alignment from the bound offset.
            if requireGPUAlignment && fileOffset % elem != 0 { throw SafeTensorsError.alignment("\(name) at \(fileOffset) not \(elem)-aligned") }
            t[name] = TensorInfo(dtype: dtype, shape: shape, fileOffset: fileOffset, byteCount: offs[1] - offs[0])
        }
        tensors = t

        if let b = device.makeBuffer(
            bytesNoCopy: p, length: length, options: .storageModeShared, deallocator: nil)
        {
            buffer = b
            noCopy = true
        } else {
            // Fallback: one-time copy of the whole file (cost: file size). Not expected on Apple silicon.
            guard let b = device.makeBuffer(bytes: p, length: size, options: .storageModeShared) else {
                throw SafeTensorsError.io("makeBuffer")
            }
            buffer = b
            noCopy = false
        }
        initialised = true
    }

    deinit { munmap(base, mappedLength) }

    public func info(_ name: String) throws -> TensorInfo {
        guard let i = tensors[name] else { throw SafeTensorsError.missing(name) }
        return i
    }

    public func ref(_ name: String) throws -> BufferRef { BufferRef(buffer, offset: try info(name).fileOffset) }

    /// Host copy of a BF16 tensor as Float (tests, debugging).
    public func floats(_ name: String) throws -> [Float] {
        let i = try info(name)
        let p = base + i.fileOffset
        switch i.dtype {
        case "BF16":
            return (0 ..< i.byteCount / 2).map { bf16ToFloat(p.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) }
        case "F32":
            return (0 ..< i.byteCount / 4).map { p.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
        case "I32", "U32":
            return (0 ..< i.byteCount / 4).map { Float(p.loadUnaligned(fromByteOffset: 4 * $0, as: Int32.self)) }
        default:
            throw SafeTensorsError.format("floats(\(name)) dtype \(i.dtype)")
        }
    }

    /// Raw 16-bit patterns of a BF16 tensor.
    public func bf16Bits(_ name: String) throws -> [UInt16] {
        let i = try info(name)
        guard i.dtype == "BF16" else { throw SafeTensorsError.format("\(name) is \(i.dtype)") }
        let p = base + i.fileOffset
        return (0 ..< i.byteCount / 2).map { p.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self) }
    }

    /// Host pointer to a tensor's bytes inside the mapping (valid while this object lives).
    public func rawPointer(_ name: String) throws -> UnsafeRawPointer { UnsafeRawPointer(base + (try info(name)).fileOffset) }

    public func int32s(_ name: String) throws -> [Int32] {
        let i = try info(name)
        let p = base + i.fileOffset
        return (0 ..< i.byteCount / 4).map { p.loadUnaligned(fromByteOffset: 4 * $0, as: Int32.self) }
    }

    public func quantized(_ prefix: String) throws -> QuantizedMatrix {
        let w = try info(prefix + ".weight")
        guard w.dtype == "U32", w.shape.count == 2 else { throw SafeTensorsError.format("\(prefix).weight") }
        return QuantizedMatrix(
            weight: try ref(prefix + ".weight"), scales: try ref(prefix + ".scales"),
            biases: try ref(prefix + ".biases"), n: w.shape[0], k: w.shape[1] * 8)
    }
}

@inline(__always) public func bf16ToFloat(_ b: UInt16) -> Float { Float(bitPattern: UInt32(b) << 16) }

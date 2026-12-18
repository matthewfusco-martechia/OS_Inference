// EXP-0077 amendment 4: the KV cache in a shared mapping of an unlinked temporary file, which macOS and iOS do not
// charge to the app's footprint. Off by default; OSCILLA_KV_BACKING=file selects it for engines with kvMode .inPlace.
// MLX never writes to memory it did not allocate (array::is_donatable needs is_owned: a slice update would silently
// copy the layer to ordinary memory), so FileKVCache writes the rows itself and MLX only reads a view of the file.
// Safety of the host write: a chunk writes rows >= offset only, GPU work still in flight reads rows < offset only, and
// the readers of the new rows are built after the write.
import CryptoKit
import Darwin
import Foundation
import MLX
import MLXLMCommon
import Metal
#if !OSCILLA_APP_SINGLE_MODULE
import OscillaCore
import OscillaKernels
#endif

func fileKVRequested() -> Bool { ProcessInfo.processInfo.environment["OSCILLA_KV_BACKING"] == "file" }

struct FileKVError: Error, CustomStringConvertible { let description: String }

/// K and V of every layer, bf16 [heads, capacity, headDim] each, page-aligned, in one unlinked file. Unmapped when the
/// last MLX array and Metal buffer over it are gone.
final class FileKVStore: @unchecked Sendable {
    /// The latest store, for the memory trace (weak: a trace never keeps a request's memory alive).
    private static let currentLock = NSLock()
    nonisolated(unsafe) private static weak var latest: FileKVStore?
    static var current: FileKVStore? { currentLock.lock(); defer { currentLock.unlock() }; return latest }
    func residentBytes() -> Int? {
        var n = 0
        for p in bases {
            guard let r = MemoryResidency.residentBytes(p, length: 2 * stride) else { return nil }
            n += r
        }
        return n
    }

    let bases: [UnsafeMutableRawPointer]  // one per layer: keys, then values
    let bytes: Int, stride: Int
    let layers: Int, heads: Int, capacity: Int, headDim: Int

    init(layers: Int, heads: Int, capacity: Int, headDim: Int) throws {
        (self.layers, self.heads, self.capacity, self.headDim) = (layers, heads, capacity, headDim)
        let page = Int(getpagesize()), one = heads * capacity * headDim * 2
        stride = (one + page - 1) / page * page
        bytes = stride * 2 * layers
        let path = NSTemporaryDirectory() + "/oscilla-kv-\(UUID().uuidString)"
        let fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0o600)
        guard fd >= 0 else { throw FileKVError(description: "KV file: open errno \(errno)") }
        defer { close(fd) }  // the mapping keeps the file
        unlink(path)  // nothing is left behind, however the process ends
        // A full disk would surface as a crash at some later write, so refuse early and leave the user 1 GiB.
        var fs = statfs()
        guard fstatfs(fd, &fs) == 0, Int(fs.f_bavail) * Int(fs.f_bsize) >= bytes + 1 << 30 else {
            throw FileKVError(description: "KV file: needs \(bytes >> 20) MiB plus 1 GiB of free storage")
        }
        guard ftruncate(fd, off_t(bytes)) == 0 else { throw FileKVError(description: "KV file: ftruncate errno \(errno)") }
        // One mapping per layer: iOS refused a single 4.6 GB range (EXP-0077 amendment 5, 32,704 tokens).
        var maps: [UnsafeMutableRawPointer] = []
        for l in 0 ..< layers {
            guard let p = mmap(nil, 2 * stride, PROT_READ | PROT_WRITE, MAP_SHARED, fd, off_t(2 * l * stride)), p != MAP_FAILED else {
                let e = errno
                for q in maps { munmap(q, 2 * stride) }
                throw FileKVError(description: "KV file: mmap layer \(l) errno \(e)")
            }
            maps.append(p)
        }
        bases = maps
        Self.currentLock.lock(); Self.latest = self; Self.currentLock.unlock()
    }

    deinit { for p in bases { munmap(p, 2 * stride) } }

    /// Start of layer l's keys (which 0) or values (which 1).
    func start(_ l: Int, _ which: Int) -> UnsafeMutableRawPointer { bases[l] + which * stride }

    func mlxArray(_ l: Int, _ which: Int) -> MLXArray {
        MLXArray(rawPointer: start(l, which), [1, heads, capacity, headDim], dtype: .bfloat16) { [self] in
            withExtendedLifetime(self) {}
        }
    }

    func metalBuffer(_ l: Int, _ which: Int, device: MTLDevice) -> MTLBuffer? {
        device.makeBuffer(bytesNoCopy: start(l, which), length: stride, options: .storageModeShared) { [self] _, _ in
            withExtendedLifetime(self) {}
        }
    }
}

/// One layer's cache over a FileKVStore. Same values, shapes and masks as KVCacheSimple.
final class FileKVCache: BaseKVCache {
    let store: FileKVStore
    let layer: Int
    private let keys: MLXArray, values: MLXArray  // views of the file memory; MLX only reads them

    init(store: FileKVStore, layer: Int) {
        self.store = store
        self.layer = layer
        keys = store.mlxArray(layer, 0)
        values = store.mlxArray(layer, 1)
        super.init()
    }

    override func innerState() -> [MLXArray] { [keys, values] }

    override func update(keys k: MLXArray, values v: MLXArray) -> (MLXArray, MLXArray) {
        let n = k.dim(2)
        precondition(offset + n <= store.capacity, "file KV holds \(store.capacity) positions")
        precondition(k.dtype == .bfloat16 && v.dtype == .bfloat16, "file KV is bf16")
        precondition(k.shape == [1, store.heads, n, store.headDim] && v.shape == k.shape)
        let rows = [contiguous(k), contiguous(v)]
        eval(rows)
        for (which, a) in rows.enumerated() {
            let d = a.asData(access: .noCopyIfContiguous).data
            let run = n * store.headDim * 2
            precondition(d.count >= store.heads * run)
            d.withUnsafeBytes { src in
                for h in 0 ..< store.heads {
                    memcpy(store.start(layer, which) + (h * store.capacity + offset) * store.headDim * 2,
                           src.baseAddress! + h * run, run)
                }
            }
        }
        offset += n
        return (keys[.ellipsis, ..<offset, 0...], values[.ellipsis, ..<offset, 0...])
    }
}

func makeFileKVCaches(engine e: NativeQwen3) throws -> [KVCache] {
    let store = try FileKVStore(
        layers: e.layers.count, heads: e.config.num_key_value_heads, capacity: e.maxContext, headDim: e.config.head_dim)
    return (0 ..< e.layers.count).map { FileKVCache(store: store, layer: $0) }
}

/// The caches' file memory as the engine's KV storage (nil when `cache` is not file-backed).
func fileKVStorage(_ cache: [KVCache], engine e: NativeQwen3, expected: Int) throws -> (NativeQwen3.KVStorage, FileKVStore)? {
    guard let store = (cache.first as? FileKVCache)?.store else { return nil }
    var refs: [[BufferRef]] = [[], []]
    for (l, c) in cache.enumerated() {
        guard let f = c as? FileKVCache, f.store === store, f.layer == l, f.offset == expected else {
            throw FileKVError(description: "file KV: layer \(l) does not hold \(expected) positions")
        }
        for which in 0 ..< 2 {
            guard let b = store.metalBuffer(l, which, device: e.ctx.device) else {
                throw FileKVError(description: "file KV: Metal refused layer \(l)")
            }
            refs[which].append(BufferRef(b))
        }
    }
    return (NativeQwen3.KVStorage(
        keys: refs[0], values: refs[1], headStride: store.capacity * store.headDim, posStride: store.headDim,
        capacity: store.capacity, label: "file"), store)
}

/// Bytes this process has written to storage (diagnostic; the call is not in the iOS headers, so it is looked up), or nil.
func taskDiskBytesWritten() -> Int? {
    typealias Fn = @convention(c) (Int32, Int32, UnsafeMutableRawPointer) -> Int32
    guard let f = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "proc_pid_rusage") else { return nil }
    var r = rusage_info_v4()
    let rc = withUnsafeMutablePointer(to: &r) { unsafeBitCast(f, to: Fn.self)(getpid(), RUSAGE_INFO_V4, UnsafeMutableRawPointer($0)) }
    return rc == 0 ? Int(r.ri_diskio_byteswritten) : nil
}

/// Diagnostic (OSCILLA_KV_SHA=1): SHA-256 of the live rows, layer by layer, K then V, head by head.
func liveKVSHA256(_ s: NativeQwen3.KVStorage, heads: Int, headDim: Int, positions: Int) -> String {
    var h = SHA256()
    for (k, v) in zip(s.keys, s.values) {
        for r in [k, v] {
            precondition(s.posStride == headDim, "head-major storage")
            for head in 0 ..< heads {
                let p = r.buffer.contents() + r.offset + head * s.headStride * 2
                h.update(bufferPointer: UnsafeRawBufferPointer(start: p, count: positions * headDim * 2))
            }
        }
    }
    return h.finalize().map { String(format: "%02x", $0) }.joined()
}

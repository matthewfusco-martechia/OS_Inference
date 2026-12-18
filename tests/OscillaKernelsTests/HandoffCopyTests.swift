// EXP-0033: the GPU prefill handoff (kv_handoff_copy_u4, NativeQwen3.commitPrefillCopy) must produce exactly the bytes
// of the EXP-0031 host path (transpose to position-major + memcpy via loadPrefillLayer), for every layer, and must not
// write past position n. Source data are random bytes (every bf16 bit pattern, NaN payloads included: the copy must
// not interpret them).
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class HandoffCopyTests: XCTestCase {
    /// Random source buffer [heads][cap][hd] bf16 (MLX KVCacheSimple storage) and its host transpose [n][heads][hd].
    func randomSource(_ dev: MTLDevice, heads: Int, cap: Int, hd: Int, n: Int) -> (MTLBuffer, [UInt8]) {
        let b = dev.makeBuffer(length: heads * cap * hd * 2, options: .storageModeShared)!
        arc4random_buf(b.contents(), b.length)
        var t = [UInt8](repeating: 0, count: n * heads * hd * 2)
        let row = hd * 2
        t.withUnsafeMutableBytes { dst in
            for p in 0 ..< n { for h in 0 ..< heads {
                memcpy(dst.baseAddress! + (p * heads + h) * row, b.contents() + (h * cap + p) * row, row)
            } }
        }
        return (b, t)
    }

    func testKernelMatchesHostTransposeAndStopsAtN() throws {
        let ctx = try MetalContext()
        let heads = 8, hd = 128, cap = 768, n = 700, dstPositions = 1024
        let (sb, want) = randomSource(ctx.device, heads: heads, cap: cap, hd: hd, n: n)
        let db = ctx.device.makeBuffer(length: dstPositions * heads * hd * 2, options: .storageModeShared)!
        memset(db.contents(), 0xA5, db.length)
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        Kernels(ctx).handoffCopy(
            enc, src: BufferRef(sb), dst: BufferRef(db), n: n, srcHeadStride: cap * hd, srcPosStride: hd, heads: heads,
            headDim: hd)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let got = Array(UnsafeRawBufferPointer(start: db.contents(), count: want.count))
        XCTAssertTrue(got == want, "copied positions differ from the host transpose")
        let rest = UnsafeRawBufferPointer(start: db.contents() + want.count, count: db.length - want.count)
        XCTAssertTrue(rest.allSatisfy { $0 == 0xA5 }, "written past position n")
    }

    /// A position-major strided source (head stride hd, position stride heads * hd, i.e. a view whose storage already
    /// has the native layout, as a single-chunk MLX prefill leaves it) is copied unchanged.
    func testKernelPositionMajorSource() throws {
        let ctx = try MetalContext()
        let heads = 8, hd = 128, n = 512
        let sb = ctx.device.makeBuffer(length: n * heads * hd * 2, options: .storageModeShared)!
        arc4random_buf(sb.contents(), sb.length)
        let db = ctx.device.makeBuffer(length: (n + 16) * heads * hd * 2, options: .storageModeShared)!
        memset(db.contents(), 0xA5, db.length)
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        Kernels(ctx).handoffCopy(
            enc, src: BufferRef(sb), dst: BufferRef(db), n: n, srcHeadStride: hd, srcPosStride: heads * hd, heads: heads,
            headDim: hd)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(memcmp(sb.contents(), db.contents(), sb.length), 0)
        let rest = UnsafeRawBufferPointer(start: db.contents() + sb.length, count: db.length - sb.length)
        XCTAssertTrue(rest.allSatisfy { $0 == 0xA5 }, "written past position n")
    }

    /// Engine level: commitPrefillCopy (GPU) and loadPrefillLayer (EXP-0031 host path) give byte-identical caches.
    func testEngineGPUHandoffEqualsHostHandoff() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1280)
        let L = m.layers.count, heads = m.config.num_key_value_heads, hd = m.config.head_dim
        let cap = 1024, n = 1000
        var srcK: [MTLBuffer] = [], srcV: [MTLBuffer] = [], hostK: [[UInt8]] = [], hostV: [[UInt8]] = []
        for _ in 0 ..< L {
            let (kb, kt) = randomSource(m.ctx.device, heads: heads, cap: cap, hd: hd, n: n)
            let (vb, vt) = randomSource(m.ctx.device, heads: heads, cap: cap, hd: hd, n: n)
            srcK.append(kb)
            srcV.append(vb)
            hostK.append(kt)
            hostV.append(vt)
        }
        // Host path into the cache and snapshot; scribble; GPU path; compare.
        for l in 0 ..< L {
            hostK[l].withUnsafeBytes { k in
                hostV[l].withUnsafeBytes { v in m.loadPrefillLayer(l, n: n, keys: k.baseAddress!, values: v.baseAddress!) }
            }
        }
        let bytes = n * m.kvStride * 2
        func snap(_ b: MTLBuffer) -> [[UInt8]] {
            (0 ..< L).map { l in Array(UnsafeRawBufferPointer(start: b.contents() + l * m.layerCacheBytes, count: bytes)) }
        }
        let refK = snap(m.kCache), refV = snap(m.vCache)
        XCTAssertTrue(refK[0] == hostK[0])
        memset(m.kCache.contents(), 0x5A, m.kCache.length)
        memset(m.vCache.contents(), 0x5A, m.vCache.length)
        func src(_ b: MTLBuffer) -> NativeQwen3.HandoffSource { .init(BufferRef(b), headStride: cap * hd, posStride: hd) }
        let cb = try m.commitPrefillCopy(n: n, keys: srcK.map(src), values: srcV.map(src))
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(m.position, n)
        XCTAssertTrue(snap(m.kCache) == refK, "K cache differs from the host handoff")
        XCTAssertTrue(snap(m.vCache) == refV, "V cache differs from the host handoff")
        var past = 0
        for b in [m.kCache, m.vCache] { for l in 0 ..< L {
            let r = UnsafeRawBufferPointer(start: b.contents() + l * m.layerCacheBytes + bytes, count: m.layerCacheBytes - bytes)
            if !r.allSatisfy({ $0 == 0x5A }) { past += 1 }
        } }
        XCTAssertEqual(past, 0, "layers with bytes written past position n")
    }
}

// Private prompt adapter. Preserve each packed product, the Q4 cache
// writer and existing attention implementation. Split lazy evaluation at
// natural tensor boundaries for the instrumented executable only.
import Foundation
import Cmlx
import MLX
import MLXLMCommon
import ProjectGPU

final class BalanceMeter {
    enum Step: Int {
        case input, qkv, cacheWrite, expansion, attention, output, post, gateUp, activation, down
    }
    private let n: Int
    private let width: Int
    private let cache: [BaseKVCache]
    private var layer = -1
    private var chunk = -1
    private var rows = 0
    private var completed = 0
    private var pending = [MLXArray]()
    private var valid = true
    // A single serial probe owns the GPU stream. Hooks in the cache and
    // history converter are active only within a sampled layer.
    static weak var current: BalanceMeter?

    init(_ n: Int, _ cache: [BaseKVCache], _ start: UInt64) throws {
        var stream: Int32 = -1
        guard cache.count == 40, MLX.Device.defaultDevice().deviceType == .gpu,
              MLX.Stream.defaultStream == MLX.Stream.gpu,
              mlx_stream_get_index(&stream, MLX.StreamOrDevice.gpu.ctx) == 0,
              osc_profile_begin(stream, Int32(n), start) == 1 else {
            throw EngineError("Metal timing unavailable on this stream")
        }
        self.n = n
        self.width = n == 8192 ? 2048 : 2044
        self.cache = cache
    }

    func sample(_ layer: Int) -> BalanceMeter? { layer < 39 ? self : nil }

    func begin(_ layer: Int, _ chunk: Int, _ rows: Int, _ x: MLXArray) {
        guard valid, Self.current == nil, pending.isEmpty,
              layer == completed % 39, chunk == completed / 39,
              rows == min(width, n-1-chunk*width), cache[layer].offset == chunk*width
        else { valid = false; return }
        Self.current = self
        self.layer = layer
        self.chunk = chunk
        self.rows = rows
        mark(.input, [x])
    }

    func mark(_ stage: Step, _ arrays: [MLXArray]) {
        if stage == .activation && n == 32704 && arrays.isEmpty { return }
        guard valid, Self.current === self, !arrays.isEmpty else { valid = false; return }
        let bytes = arrays.reduce(0) { $0 + $1.nbytes }
        guard osc_profile_open(Int32(chunk), Int32(layer), Int32(stage.rawValue),
                               Int32(rows), UInt64(bytes)) == 1 else { valid = false; return }
        asyncEval(arrays)
        guard osc_profile_close() == 1 else {
            FileHandle.standardError.write(Data("Unobserved GPU stage \(stage) \(chunk) \(layer)\n".utf8))
            valid = false
            return
        }
        if stage == .down {
            completed += 1
            Self.current = nil
        }
    }

    func attention(_ index: Int, _ context: MLXArray) {
        guard layer == index, cache[layer].offset == chunk*width + rows else { valid = false; return }
        mark(.attention, [context])
    }

    func before(_ slot: Int, _ chunk: Int, _ m: Int, _ x: MLXArray) {
        switch slot % 7 {
        case 3: begin(slot / 7, chunk, m, x)
        case 4: attention(slot / 7, x)
        case 0: mark(.post, [x])
        case 2: mark(.activation, [x])
        default: break
        }
    }

    func after(_ slot: Int, _ result: MLXArray) {
        guard valid else { return }
        switch slot % 7 {
        case 3, 5, 0: pending.append(result)
        case 6, 1:
            let qkv = slot % 7 == 6
            guard pending.count == (qkv ? 2 : 1) else { valid = false; return }
            pending.append(result)
            mark(qkv ? .qkv : .gateUp, pending)
            pending.removeAll(keepingCapacity: true)
        case 4: mark(.output, [result])
        case 2: mark(.down, [result])
        default: valid = false
        }
    }

    func emit(_ end: UInt64) throws {
        guard valid, pending.isEmpty, Self.current == nil, completed == 39 * (n / width),
              osc_profile_report(end) == 1 else {
            throw EngineError("Incomplete Metal command profile")
        }
    }
}

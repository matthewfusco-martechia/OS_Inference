import Foundation
import MLX
import Witness

// The source assembler inserts the reader's exact layout, view, rows and
// closure owner. This fixture changes the model to fixed public metadata.
private enum ProjectAccessError: Error { case mismatched }
private struct EngineError: Error { init(_ message: String) {} }
private enum Failure: Error { case failed(String) }
private func need(_ condition: Bool, _ label: String) throws {
    if !condition { throw Failure.failed(label) }
}
// INSERT_LAYOUT
// INSERT_BORROW
private final class Mapping {
    let value: OpaquePointer
    let capacity = 512
    let scope = "public-test"
    init(_ key: OscPrefixKey, _ handle: OpaquePointer) throws {
        guard let p = fixture_create(handle, key) else { throw Failure.failed("map") }
        value = p
    }
    deinit { osc_project_destroy(value) }
// INSERT_VIEW
}

private final class Window {
    private var owner: Mapping?
    private var views: [MLXArray] = []
    private var buffers: UnsafeMutableRawPointer?
    var live: Bool { owner != nil || !views.isEmpty || buffers != nil }

    func prepare(_ key: OscPrefixKey, _ handle: OpaquePointer) throws {
        let m = try Mapping(key, handle)
        owner = m
        for i in 0..<240 {
            views.append(try m.rows(i, count: m.capacity))
        }
        guard let b = fixture_wrap(m.value) else { throw Failure.failed("Metal wrap") }
        buffers = b
    }

    // Validate the actual MLX arrays with the original owner retained.
    func read() throws -> Int {
        guard let owner else { throw Failure.failed("missing owner") }
        var total = 0
        for i in views.indices {
            let expected = try owner.view(i)
            let expectedBytes = osc_project_plane(owner.value, owner.scope, i).bytes
            let d = views[i].asData(access: .noCopy)
            try withExtendedLifetime(views[i]) {
                try d.data.withUnsafeBytes { bytes in
                    try need(bytes.count == expectedBytes && bytes.baseAddress == expected, "MLX alias")
                    try need(bytes.allSatisfy { $0 == UInt8(i+1) }, "MLX value")
                    total += bytes.count
                }
            }
        }
        try need(total > 0 && views.count == 240, "MLX total")
        return total
    }
    func copy() throws { try need(fixture_copy(buffers), "Metal blit") }
    func dropOwner() { owner = nil }
    func dropViews() { views.removeAll() }
    func dropBuffers() { fixture_free(buffers); buffers = nil }
    deinit { dropBuffers() }
}

private func snapshot(_ key: OscPrefixKey, _ observer: OpaquePointer, _ value: Int32,
                      _ detached: Int, _ mlx: Int, _ metal: Int, _ wait: Bool=false) throws {
    var r = OscPrefixRecord()
    let deadline = DispatchTime.now().uptimeNanoseconds + 2_000_000_000
    repeat {
        let state = osc_prefix_inspect(observer, key, &r)
        if state == value && r.detached == detached && r.mlx.live == mlx && r.metal.live == metal {
            try need(r.started == 1 && r.mapped == 1 && r.bytes == key.bytes && r.errors == 0
                && r.taken == 0 && r.mlx.opened == 240 && r.metal.opened == 240
                && r.mlx.wrapped == 240 && r.metal.wrapped == 240 && r.mlx.failed == 0
                && r.metal.failed == 0 && r.mlx.callbacks == 240-mlx && r.metal.callbacks == 240-metal,
                "bad counts")
            if value == OSC_PREFIX_PENDING {
                try need(osc_prefix_take(observer, key, &r) == OSC_PREFIX_PENDING && r.unmapAttempts == 0
                         && r.unmapped == 0 && r.taken == 0, "early release")
            } else {
                try need(r.unmapAttempts == 1 && r.unmapped == 1 && r.unmapError == 0, "unmap")
            }
            print("record", state, r.detached, r.mlx.live, r.mlx.callbacks, r.metal.live,
                  r.metal.callbacks, r.unmapAttempts, r.unmapped, r.taken)
            return
        }
        if !wait || state == OSC_PREFIX_FAILED { break }
        Thread.sleep(forTimeInterval: 0.002)
    } while DispatchTime.now().uptimeNanoseconds < deadline
    print("hold", r.detached, r.mlx.live, r.mlx.callbacks, r.metal.live, r.metal.callbacks, r.errors)
    throw Failure.failed("unresolved witness")
}

@inline(never)
private func run(_ i: Int, _ bytes: UInt64) throws {
    let key = OscPrefixKey(reader: 1, generation: 2, scope: 3, serial: UInt64(i+1), prefix: 4, bytes: bytes)
    guard let watch = osc_prefix_watch(key) else { throw Failure.failed("no observer") }
    defer { osc_prefix_unwatch(watch) }
    let holder = Window()
    try autoreleasepool {
        try holder.prepare(key, watch)
        let read = try holder.read()
        try need(UInt64(read) == bytes, "byte count")
        print("alias", i, 240, read)
    }
    autoreleasepool { holder.dropOwner() }
    try snapshot(key, watch, Int32(OSC_PREFIX_PENDING), 0, 240, 240)
    if i == 0 {
        // No Swift owner remains after the MLX references leave. Submit
        // a complete GPU read from just the remaining no-copy views.
        autoreleasepool { holder.dropViews() }
        try snapshot(key, watch, Int32(OSC_PREFIX_PENDING), 1, 0, 240, true)
        try holder.copy()
        print("blit", i, 240, bytes)
        autoreleasepool { holder.dropBuffers() }
    } else {
        try holder.copy()
        print("blit", i, 240, bytes)
        autoreleasepool { holder.dropBuffers() }
        try snapshot(key, watch, Int32(OSC_PREFIX_PENDING), 0, 240, 0, true)
        autoreleasepool { holder.dropViews() }
    }
    try need(!holder.live, "retained wrapper")
    try snapshot(key, watch, Int32(OSC_PREFIX_RELEASED), 1, 0, 0, true)
    var r = OscPrefixRecord()
    var wrong = key
    wrong.generation += 1
    try need(osc_prefix_take(watch, wrong, &r) == OSC_PREFIX_INVALID, "generation")
    try need(osc_prefix_take(watch, key, &r) == OSC_PREFIX_RELEASED && r.taken == 1, "take")
    try need(osc_prefix_take(watch, key, &r) == OSC_PREFIX_ALREADY && r.unmapAttempts == 1, "duplicate")
    print("settled", i, 1)
}

@main
struct PrefixTest {
    static func main() {
        do {
            for i in 0..<2 {
                try autoreleasepool { try run(i, TEST_BYTES) }
            }
            let loss = osc_prefix_losses()
            try need(loss.unclaimed == 0 && loss.failed == 0 && loss.unresolved == 0, "lost ownership")
            print("loss", loss.unclaimed, loss.failed, loss.unresolved)
        } catch {
            print("failure", error)
            exit(1)
        }
    }
}

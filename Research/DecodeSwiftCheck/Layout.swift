import Foundation

func must(_ ok: Bool, file: StaticString = #fileID, line: UInt = #line) {
    precondition(ok, "CPU invariant failed", file: file, line: line)
}

func layout() {
    func size<T>(_ t: T.Type, _ bytes: Int, _ align: Int) {
        must(MemoryLayout<T>.size == bytes && MemoryLayout<T>.stride == bytes)
        must(MemoryLayout<T>.alignment == align)
    }
    func at<T,U>(_ path: KeyPath<T,U>, _ expected: Int) {
        must(MemoryLayout<T>.offset(of: path) == expected)
    }
    typealias S = OscVetoStep
    typealias C = OscDynamicContext
    size(OscBuffer.self, 16, 8)
    at(\OscBuffer.data, 0); at(\OscBuffer.bytes, 8)
    size(OscProjectView.self, 16, 8)
    at(\OscProjectView.data, 0); at(\OscProjectView.bytes, 8)
    size(OscWarmSegment.self, 12, 4)
    at(\OscWarmSegment.submitted, 0); at(\OscWarmSegment.waited, 4)
    at(\OscWarmSegment.max_inflight, 8)
    size(OscYieldBlock.self, 24, 8)
    at(\OscYieldBlock.ready_ns, 0); at(\OscYieldBlock.commit_ns, 8)
    at(\OscYieldBlock.completed_ns, 16)
    size(S.self, 152, 8)
    at(\S.trace, 0); at(\S.blocks, 72); at(\S.saved_layers, 76)
    at(\S.restored_layers, 80); at(\S.saved_bytes, 84); at(\S.checked_bytes, 88)
    at(\S.private_entry, 92); at(\S.carry_ns, 96); at(\S.attempted_ns, 104)
    at(\S.encoded_ns, 112); at(\S.resolved_ns, 120); at(\S.ordinal, 128)
    at(\S.step, 132); at(\S.resumed, 136); at(\S.rechecked, 140); at(\S.discarded, 144)
    size(C.self, 88, 8)
    at(\C.receiver, 0); at(\C.depth, 8); at(\C.initial, 12); at(\C.resumed, 24)
    at(\C.uptime_ns, 40); at(\C.attempts, 48); at(\C.retain_cut, 56)
    at(\C.split, 60); at(\C.capacity, 64); at(\C.recheck, 68); at(\C.attempted, 72)
    at(\C.discarded, 76); at(\C.committed, 80)
}

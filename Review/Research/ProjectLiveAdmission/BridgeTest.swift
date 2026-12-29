// CPU-only integration. The Swift call uses the host layout's unrenamed
// planner. The C++ adapter independently resolves the two pinned variants.
@main
struct TestAdmission {
    static func main() {
        osc_test_cpp_checks()
        #if EXPECT_K32
        let row: UInt64 = 48_640
        #else
        let row: UInt64 = 46_080
        #endif
        let required = 38_912 * row
        for cap in [required, required-1, 1_800 << 20] {
            var n = OscLiveRequest()
            let gate = osc_test_two_agents(row, cap, &n)!
            let expected = cap >= required
            precondition(n.budget.required_bytes == required)
            var native = OscProjectBudget()
            precondition(osc_project_budget(&n.input, &native) == expected)
            precondition(native.required_bytes == required)
            precondition(native.extra_bytes == 2_560 * row)
            n.budget = native
            var ids = [UInt32](repeating: 0, count: Int(n.input.prompt_tokens))
            ids[0] = 1337
            var grant = OscLiveTicket()
            func begin() -> Int32 {
                ids.withUnsafeBufferPointer { osc_live_begin(gate, &n, $0.baseAddress, $0.count, &grant) }
            }
            // A corrupt hold must never be admitted, even above the limit.
            n.held.chat.bytes += 1
            precondition(begin() == Int32(OSC_LIVE_DENY) && grant.serial == 0)
            n.held.chat.bytes -= 1
            if expected {
                precondition(begin() == Int32(OSC_LIVE_BEGIN))
                precondition(grant.serial != 0 && grant.tail != 0 && grant.prefix == 0)
                precondition(osc_live_current(gate, grant))
                if cap == required {
                    // Publish one complete B over the shared prefix and prior private ticket.
                    var next = n.held
                    next.b = OscLiveBinding(id: grant.tail, bytes: native.tail_bytes,
                                            active: 2_071, capacity: 2_560, shared: 30_660)
                    precondition(osc_live_publish(gate, grant, &next))
                    precondition(!osc_live_publish(gate, grant, &next))
                } else {
                    precondition(osc_live_abort(gate, grant))
                }
                precondition(!osc_live_current(gate, grant) && !osc_live_abort(gate, grant))
            } else {
                precondition(begin() == Int32(OSC_LIVE_DEFER) && grant.serial == 0)
            }
            precondition(osc_test_finish(gate, expected ? 3 : 2))
        }
        print("Swift host verified on", row, "bytes per row,", required, "bytes required")
    }
}

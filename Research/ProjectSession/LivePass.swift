#if OS_PROJECT_LIVE
import Foundation
import OscillaEngine

// Owned by the serial lane. Provenance and measurements stay in the host,
// separate from the capability and its externally accessible receipt.
final class LivePass {
    enum Event { case polled(LivePoll), token(Int), beforePublication }
    typealias Observer = (LiveJob, Event) throws -> Void
    let inbox: LiveInbox
    let observe: Observer
    var results = [Int: ProjectUsage]()
    var gates = [Int: UInt64]()
    var returns = [Int: UInt64]()
    var admissions = [Int: [String: UInt64]]()
    var polls = [LivePoll]()
    var resume: UInt64?
    #if OS_PROJECT_DYNAMIC
    var dynamicTrace: DynamicTrace?
    #endif

    init(inbox: LiveInbox, observe: @escaping Observer) {
        self.inbox = inbox
        self.observe = observe
    }
    func record(_ slot: Int, input: OscProjectBudgetInput, budget: OscProjectBudget, accepted: Bool) {
        admissions[slot] = [
            "held": budget.held_bytes, "candidate": budget.candidate_bytes, "chunk": budget.chunk_bytes,
            "tail": budget.tail_bytes, "extra": budget.extra_bytes, "peak": budget.peak_bytes,
            "required": budget.required_bytes, "paused": input.in_flight_bytes, "limit": input.ceiling_bytes,
            "reserve": input.chat_reserve_bytes, "shared_rows": UInt64(input.shared_rows),
            "page": UInt64(input.page_bytes), "accepted": accepted ? 1 : 0,
        ]
    }
}
#endif

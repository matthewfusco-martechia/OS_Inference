#if OS_PROJECT_SENDER_DEVICE
import Foundation

// There is no test observer in the ordinary interactive host. The two
// fault cases wait for an external action after the fourth real callback.
// Their timings cannot enter a performance comparison.
final class SenderTrial {
    let expected: LiveStatus
    var agents = [Int]()
    var direct = 0, producers = 0
    var early: InteractiveReply?
    var taken: UInt64?
    private(set) var job: LiveJob?
    private var action: Evidence?

    private init(_ status: LiveStatus) { expected = status }

    static func select(_ env: [String: String], _ args: [String]) throws -> SenderTrial? {
        guard let mode = env["OS_PROJECT_SENDER_DEVICE"] else { return nil }
        guard args.count == 7, ["8192","32704"].contains(args[2]), args[3] == "interactive",
              args[4] == "sender-\(args[2])-\(mode)", args[5] == "decode", args[6] == "8",
              ["served","cancelled","failed"].contains(mode), let status = LiveStatus(rawValue: mode),
              try VetoArm.parse(env,args) == .recheck else { throw LiveError.boundary }
        return SenderTrial(status)
    }

    func delivered(_ inbox: LiveInbox, _ current: LiveJob, _ ordinal: Int) throws {
        if ordinal == 1 { job = current }
        guard job === current, current.slot == 2, current.shareable == 0,
              current.limit == 64, action == nil else { throw LiveError.boundary }
        guard expected != .served, ordinal == 4 else { return }
        guard let receipt = inbox.receipt(current), receipt.status == .running,
              receipt.delivered.count == 4 else { throw LiveError.boundary }
        let cancel = expected == .cancelled
        let (won,start,end) = try Transfer<Bool>().run {
            cancel ? receipt.cancel() : receipt.failConsumer()
        }
        guard won, receipt.status == expected, receipt.delivered.count == 4 else {
            throw LiveError.boundary
        }
        action = ["ordinal": ordinal, "external": true, "start_ns": start, "end_ns": end,
                  "method": cancel ? "cancel" : "failConsumer"]
    }

    func proof(_ inbox: LiveInbox, published: Bool) throws -> Evidence {
        guard agents == [0,1], direct == 0, producers == 1, let early, let taken, early.separate,
              let job, inbox.identify(early.receipt) === job, early.receipt.status == expected,
              early.receipt.delivered.count == (expected == .served ? 7 : 4),
              published == (expected == .served), (action == nil) == published
        else { throw LiveError.boundary }
        return ["status": expected.rawValue, "chat_served": published,
                "agents": agents, "direct_calls": direct, "producers": producers,
                "separate": early.separate, "same_receipt": true, "taken_ns": taken,
                "action": action as Any]
    }
}
#endif

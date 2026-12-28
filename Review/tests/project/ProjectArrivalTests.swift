// CPU only. No model, sleeps or GPU dependencies.
// mkdir -p .build/project
// swiftc -DOS_PROJECT_LAYER_CHAT -DOS_PROJECT_ARRIVALS \
//   Apps/BaselineBench/Sources/OscillaSessionKit/ProjectPlan.swift tests/project/ProjectArrivalTests.swift \
//   -o .build/project/check-arrivals
// .build/project/check-arrivals

@main
enum ProjectArrivalTests {
    typealias Arrival = ProjectChatArrival
    static let agents = ["agent_a", "agent_b"]

    static func main() {
        for name in ["chat-control", "chat-alone"] {
            let c = Arrival(route: name, size: 8192, cases: ["ticket"])!
            precondition(c.seconds == 0 && !c.registered)
        }
        for name in ["chat-fifo", "chat-turn", "chat-layer", "chat-yield"] {
            let c = Arrival(route: name, size: 8192, cases: agents + ["ticket"])!
            precondition(c.seconds == 0.25 && !c.registered && c.interval == .pair)
        }
        for ms in 50...1450 {
            let label = "arrival-\(ms)"
            let seconds = Double(ms) / 1000
            let chunk = Arrival(route: "chat-yield", size: 8192, cases: agents + ["\(label)/ticket"])!
            precondition(chunk.seconds == seconds && chunk.registered)
            precondition(!chunk.firstChunkReady(2048, at: seconds.nextDown))
            precondition(chunk.firstChunkReady(2048, at: seconds))
            precondition(!chunk.firstChunkReady(4096, at: seconds.nextUp))
            for every in [1, 2] {
                let ticket = every == 1 ? "\(label)/layer1/ticket" : "\(label)/ticket"
                let t = Arrival(route: "chat-layer", size: 8192, cases: agents + [ticket])!
                precondition(t.interval.rawValue == every && t.seconds == seconds && t.registered)
                // A synthetic first event at 50 ms and 38 ms per subsequent
                // block exercises every group, including exact-time arrivals.
                var prior = 0, polls = 0
                let chosen: Int? = ProjectLayerSchedule.firstReady(interval: t.interval, evaluate: { range in
                    precondition(range.lowerBound == prior && range.upperBound <= 39)
                    prior = range.upperBound
                }, offer: { block in
                    polls += 1
                    precondition(block == every * polls && prior == block + 1)
                    return Double(12 + block * 38) / 1000 >= t.seconds ? block : nil
                })
                let stepMS = 38 * every
                precondition(chosen == every * ((ms - 12 + stepMS - 1) / stepMS))
            }
        }
        for label in ["arrival-49/ticket", "arrival-1451/ticket", "arrival-050/ticket", "arrival-+50/ticket",
                      "arrival-250.5/ticket", "arrival-250//ticket", "arrival-250/other", "arrival-250/layer2/ticket",
                      "arrival-250/layer1/layer1/ticket", "arrival-250/ticket/", "arrival-250/ticket/ticket"] {
            precondition(Arrival(route: "chat-layer", size: 8192, cases: agents + [label]) == nil)
        }
        let valid = agents + ["arrival-250/ticket"]
        precondition(Arrival(route: "chat-layer", size: 32704, cases: valid) == nil)
        precondition(Arrival(route: "chat-layer", size: 8192, cases: valid + ["ticket"]) == nil)
        precondition(Arrival(route: "chat-yield", size: 8192, cases: agents + ["arrival-250/layer1/ticket"]) == nil)
        for name in ["chat-fifo", "chat-turn", "chat-control", "chat-alone"] {
            precondition(Arrival(route: name, size: 8192, cases: valid) == nil)
        }
        for interval in [ProjectLayerSchedule.Interval.single, .pair] {
            var groups = 0
            let missed: Int? = ProjectLayerSchedule.firstReady(interval: interval, evaluate: { _ in
                groups += 1
            }, offer: { _ in nil })
            precondition(missed == nil && groups * interval.rawValue == 38)
        }
        print("PASS 1401 synthetic arrivals at chunk, paired and single-block boundaries, defaults and rejection")
    }
}

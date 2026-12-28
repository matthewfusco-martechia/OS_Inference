// CPU-only scheduler and KV accounting. From the repository root:
// mkdir -p .build/project
// clang++ -std=c++17 -I Sources/OscillaEngine/include -c Sources/OscillaEngine/ProjectBudget.cpp -o .build/project/Budget.o
// swiftc -DOS_PROJECT_LAYER_CHAT -import-objc-header Sources/OscillaEngine/include/OscillaProjectBudget.h \
//   Apps/BaselineBench/Sources/OscillaSessionKit/ProjectPlan.swift tests/project/ProjectLayerTests.swift \
//   .build/project/Budget.o -lc++ -o .build/project/check-layer
// .build/project/check-layer

@main
enum ProjectLayerTests {
    static func main() throws {
        let plan = ProjectPlan(total: 8192, shareable: 6144, balancedWidth: 2048)
        precondition(plan.authorized == 6144 && plan.ranges.first == 0..<2048)
        // Every possible first-ready event, including arrival exactly at a
        // barrier. This synthetic clock is confined to the scheduler test.
        for eligible in 1...19 {
            var polls = 0, layers = [Int]()
            let chosen: Int? = ProjectLayerSchedule.firstReady(evaluate: { group in
                precondition(group.lowerBound == layers.count)
                layers.append(contentsOf: group)
            }, offer: { completed in
                polls += 1
                precondition(completed == 2 * polls && layers == Array(0...completed))
                let readyMS = 250 + (polls - eligible) * 10
                return readyMS >= 250 ? completed : nil
            })
            precondition(polls == eligible && chosen == 2 * eligible)
        }
        var seen = [Int]()
        let late: Int? = ProjectLayerSchedule.firstReady(evaluate: { seen += $0 }, offer: { _ in nil })
        precondition(late == nil && seen == Array(0...38))

        var offers = 0
        do {
            let _: Int? = try ProjectLayerSchedule.firstReady(evaluate: { group in
                if group.contains(4) { throw CancellationError() }
            }, offer: { _ in offers += 1; return nil })
            fatalError("Continued after a cancelled group")
        } catch is CancellationError { precondition(offers == 1) }

        let paused: UInt64 = 401_080_320
        func allowed(_ scope: String = "one", _ tokens: Int = 41, _ limit: Int = 64,
                     _ bytes: UInt64 = paused, _ cancelled: Bool = false) -> Bool {
            ProjectLayerSchedule.admits(owner: "one", scope: scope, tokens: tokens, limit: limit,
                                        paused: bytes, cancelled: cancelled)
        }
        precondition(allowed() && !allowed("two") && !allowed("one", 40) && !allowed("one", 42))
        precondition(!allowed("one", 41, 65) && !allowed("one", 41, 64, 0))
        precondition(!allowed("one", 41, 64, paused, true))

        var input = OscProjectBudgetInput()
        input.ceiling_bytes = 2560 << 20
        input.chat_reserve_bytes = 2560 * 46080
        input.page_bytes = 16384
        input.prompt_tokens = 8192
        input.output_limit = 64
        input.shared_rows = 6144
        input.candidate_rows = 6144
        input.work = OSC_KV_CREATE
        var out = OscProjectBudget()
        precondition(osc_project_budget(&input, &out) && out.extra_bytes == paused)
        input.in_flight_bytes = out.extra_bytes
        input.prompt_tokens = 41
        input.shared_rows = 0
        input.candidate_rows = 0
        input.work = OSC_KV_CHAT
        input.ceiling_bytes = paused + 512 * 46080
        precondition(osc_project_budget(&input, &out) && out.required_bytes == input.ceiling_bytes)
        input.ceiling_bytes -= 1
        precondition(!osc_project_budget(&input, &out) && out.required_bytes == input.ceiling_bytes + 1)
        print("PASS 19 layer arrivals, late and cancelled polls, scope, chat bounds and paused KV admission")
    }
}

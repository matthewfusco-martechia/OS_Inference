// Synthetic CPU checks. No prompt files, model or graphics dependencies.
// mkdir -p .build/project
// clang++ -std=c++17 -I Sources/OscillaEngine/include -c Sources/OscillaEngine/ProjectBudget.cpp -o .build/project/Budget.o
// swiftc -DOS_PROJECT_SCALE -import-objc-header Sources/OscillaEngine/include/OscillaProjectBudget.h \
//   Apps/BaselineBench/Sources/OscillaSessionKit/ProjectPlan.swift tests/project/ProjectScaleTests.swift \
//   .build/project/Budget.o -lc++ -o .build/project/check-scale
// .build/project/check-scale

@main
enum ProjectScaleTests {
    typealias Plan = ProjectScalePlan

    static func fixtures() {
        let entries = (0..<16).map { i in
            let name = "s\(i % 8)r\(i / 8)"
            return Plan.Fixture(name: name, path: "8192/\(name).json", sha256: String(repeating: "f", count: 64),
                                slot: i % 8, round: i / 8)
        }
        precondition(Plan.Manifest(schema: 1, cases: entries).valid)
        precondition(!Plan.Manifest(schema: 2, cases: entries).valid)
        precondition(!Plan.Manifest(schema: 1, cases: Array(entries.dropLast())).valid)
        var changed = entries
        changed.swapAt(0, 8)
        precondition(!Plan.Manifest(schema: 1, cases: changed).valid)
        changed = entries
        changed[0] = Plan.Fixture(name: "s0r0", path: "../s0r0.json", sha256: entries[0].sha256, slot: 0, round: 0)
        precondition(!Plan.Manifest(schema: 1, cases: changed).valid)
        var prompts = (0..<16).map { i in
            var ids = [UInt32](repeating: 1, count: 8192)
            ids[6144] = UInt32(i + 100)
            return ids
        }
        precondition(Plan.compatible(prompts))
        prompts[15][6143] = 2
        precondition(!Plan.compatible(prompts))
        prompts[15] = prompts[0]
        precondition(!Plan.compatible(prompts))
        prompts[15].removeLast()
        precondition(!Plan.compatible(prompts))
    }

    static func simulate(_ plan: Plan) {
        let row: UInt64 = 46080
        let shared = plan.route == "scale-shared"
        let serial = plan.route == "scale-serial"
        let tail = (shared ? 2560 : 8704) * row
        var prefix: UInt64 = 0
        var branches = [Int: UInt64]()
        let denied = plan.route == "scale-independent" && plan.slots == 8
        precondition(plan.budget == (plan.route == "scale-provisioned" ? 4294967296 : 2684354560))
        precondition(plan.indices.count == plan.slots * plan.rounds)
        for (seq, item) in plan.indices.enumerated() {
            let slot = item % 8
            precondition(seq / plan.slots == item / 8 && seq % plan.slots == slot)
            func allowed(_ slot: Int, _ chat: Bool = false, _ audit: Bool = true) -> Bool {
                plan.accepts(slot: slot, count: 8192, shareable: 6144, limit: 64,
                             reuse: shared, audit: audit, offersChat: chat)
            }
            precondition(allowed(slot) && !allowed(-1) && !allowed(plan.slots))
            precondition(!allowed(slot, true) && !allowed(slot, false, false))

            var input = OscProjectBudgetInput()
            input.ceiling_bytes = plan.budget
            input.chat_reserve_bytes = 2560 * row
            input.held_prefix_bytes = prefix
            input.held_private_bytes = branches.values.reduce(0, +)
            input.page_bytes = 16384
            input.prompt_tokens = 8192
            input.output_limit = 64
            input.shared_rows = shared ? 6144 : 0
            input.candidate_rows = shared && seq == 0 ? 6144 : 0
            input.work = input.candidate_rows == 0 ? OSC_KV_RUN : OSC_KV_CREATE
            var out = OscProjectBudget()
            let ok = osc_project_budget(&input, &out)
            let count = serial ? 0 : min(seq, plan.slots)
            let held = prefix + UInt64(count) * tail
            let extra = shared && seq > 0 ? 2560 * row : 8704 * row
            precondition(out.held_bytes == held && out.required_bytes == held + extra + 2560 * row)
            if !ok {
                precondition(denied && seq == 6 && branches.count == 6)
                precondition(held == 2_406_481_920 && out.required_bytes == 2_925_527_040)
                return
            }
            precondition(out.tail_bytes == tail)
            prefix += out.candidate_bytes
            if !serial { branches[slot] = out.tail_bytes }
        }
        precondition(!denied && branches.count == (serial ? 0 : plan.slots))
        precondition(prefix == (shared ? 6144 * row : 0))
    }

    static func main() {
        fixtures()
        for route in ["scale-shared", "scale-independent", "scale-serial", "scale-provisioned"] {
            for slots in [1, 2, 4, 8] {
                for rounds in [1, 2] { simulate(Plan(route: route, slots: slots, rounds: rounds)!) }
            }
        }
        precondition(Plan(route: "scale-shared", slots: 3, rounds: 1) == nil)
        precondition(Plan(route: "scale-independent", slots: 8, rounds: 3) == nil)
        precondition(Plan(route: "shared", slots: 4, rounds: 1) == nil)
        print("PASS scale manifest, private suffixes, slots and 32 CPU admission schedules")
    }
}

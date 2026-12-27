import Foundation
import MLX

// Compiled by check_plans.py with the pinned PrefillParameters source and a
// counter in place of the MLX allocator. No model or graphics library is used.
@main
enum ProjectPlanTests {
    static func main() throws {
        let policy = PrefillParameters(stepSize: 2048, chunking: .balanced)
        var sizes: Set<Int> = [1, 128, 8192, 8224, 32704, 32736, 131071]
        for block in 1...64 {
            for delta in [-65, -32, -1, 0, 1, 2, 33] {
                let count = block * 2048 + delta
                if count < 131072 { sizes.insert(count) }
            }
        }

        for n in sizes.sorted() {
            let ordinary = n <= policy.resolvedStepSize()
            let width = ordinary ? nil : policy.chunkLength(forChunking: n - 1)
            var reference: [Range<Int>] = []
            let before = Memory.clears
            // The ordinary LLMModel driver passes short prompts through whole.
            let count = ordinary ? 0 : try policy.forEachChunk(total: n, reserving: 1) {
                reference.append($0)
            }
            let after = Memory.clears
            precondition(after - before == reference.count)
            for cap in [0, 1, n / 2 - 1, n / 2, n - 2, n - 1, n] where cap >= 0 {
                let plan = ProjectPlan(total: n, shareable: cap, balancedWidth: width)
                precondition(plan.ranges == reference && plan.consumed == count)
                let full = reference.filter { $0.count == plan.width && $0.upperBound <= cap }
                precondition(plan.authorized == (full.last?.upperBound ?? 0))
                precondition(plan.ranges.filter { $0.lowerBound >= plan.authorized }.count +
                             full.count == reference.count)
                switch n {
                case 8192: precondition(plan.width == 2048 && reference.last?.count == 2047)
                case 32704: precondition(plan.width == 2044 && reference.last?.count == 2043)
                case 8224: precondition(plan.width == 1645)
                case 32736: precondition(plan.width == 2046)
                default: break
                }
            }
            precondition(Memory.clears == after, "Planning touched the execution cache")
        }
        print("PASS \(sizes.count) project lengths against the pinned balanced ranges")
    }
}

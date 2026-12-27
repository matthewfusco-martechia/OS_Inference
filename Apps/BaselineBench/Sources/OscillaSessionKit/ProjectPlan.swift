/// A position-only plan. The caller takes the balanced width from the
/// pinned prefill policy and passes nil for the ordinary short-prompt path.
/// Never invoke the MLX chunk execution driver while planning or restoring.
struct ProjectPlan {
    let width, authorized, consumed: Int
    let ranges: [Range<Int>]

    init(total: Int, shareable: Int, balancedWidth: Int?) {
        if let chunk = balancedWidth {
            let positions = total - 1
            width = chunk
            authorized = min(shareable, positions) / chunk * chunk
            consumed = positions
            ranges = stride(from: 0, to: positions, by: chunk).map {
                $0..<min($0 + chunk, positions)
            }
        } else {
            width = 0
            authorized = 0
            consumed = 0
            ranges = []
        }
    }
}

// Deliberately independent of prompts, sessions, model APIs, files and grading.
struct ListBoundary {
    enum Failure: Error { case unsupported, malformedStream }
    let count, width: Int
    let mode: String
    var cut: Int { (count - 1) * (width + 1) - 1 }

    init(count: Int, width: Int, mode: String) throws {
        // The registered tokenizer uses one token per digit and one per space.
        // Reserve room for the final stop under the fixed 64-ID budget.
        guard (2...9).contains(count), width == 6, count * (width + 1) <= 64,
              mode == "shadow" || mode == "on" else { throw Failure.unsupported }
        self.count = count
        self.width = width
        self.mode = mode
    }

    func eligible(_ prefix: [UInt32], _ raw: UInt32) -> Bool {
        guard prefix.count == cut, raw == 151643 || raw == 151645 else { return false }
        for (i, id) in prefix.enumerated() {
            if i % (width + 1) == width {
                if id != 220 { return false }
            } else if !(15...24).contains(id) {
                return false
            }
        }
        return true
    }

    func emission(_ prefix: [UInt32], _ raw: UInt32) -> UInt32 {
        mode == "on" && eligible(prefix, raw) ? 220 : raw
    }
}

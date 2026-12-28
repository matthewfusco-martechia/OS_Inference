// Two synchronous decode calls. The first call drains before the withheld
// prediction has a KV row. The second consumes the single selected ID.
extension ListBoundary {
    typealias Native = ([UInt32], UInt32, Int, @escaping (UInt32) -> Bool) throws -> Void

    func generate(first: UInt32, native: Native,
                  forward: @escaping (UInt32) -> Bool) throws -> [String: Any] {
        var head: [UInt32] = []
        var failed = false
        try native([], first, cut + 1) { token in
            guard head.count <= cut && token < 151936 else { failed = true; return false }
            head.append(token)
            if head.count <= cut && !forward(token) { failed = true; return false }
            return true
        }
        guard !failed, head.count == cut + 1, head.first == first,
              let raw = head.popLast() else { throw Failure.malformedStream }
        let chosen = emission(head, raw)
        var tail = 0
        try native(head, chosen, 64 - cut) { token in
            guard tail < 64 - cut, token < 151936, tail > 0 || token == chosen,
                  forward(token) else { failed = true; return false }
            tail += 1
            return true
        }
        guard !failed, head.count + tail == 64 else { throw Failure.malformedStream }
        return ["count": count, "width": width, "mode": mode,
                "calls": [cut + 1, 64 - cut], "prefix_ids": cut,
                "eligible": eligible(head, raw), "raw_id": raw,
                "selected_id": chosen, "replaced": raw != chosen]
    }
}

        // Invert using shape operations independent of the converter's
        // lane arithmetic. Complete blocks have a per-head panel axis.
        // A final incomplete block is still ordinary token-major data.
        func inverse(_ image: MLXArray, _ width: Int) throws -> MLXArray {
            guard image.shape == [1, end, 8, 128], image.dtype == .bfloat16,
                  width == 16 || width == 32 else { throw AttentionFailure("Wrong storage") }
            let full = end / 32 * 32
            let panels = image[0..., ..<full, 0..., 0...]
                .reshaped(full / 32, 8, 128 / width, 32, width)
                .transposed(0, 3, 1, 2, 4)
                .reshaped(1, full, 8, 128)
            let logical = end == full ? panels
                : concatenated([panels, image[0..., full..., 0..., 0...]], axis: 1)
            return logical.transposed(0, 2, 1, 3)
        }
        var inverseDiff = [Int]()
        try autoreleasepool {
            let expected = [dense(0, k), dense(3, v)]
            eval(expected)
            guard expected.allSatisfy({ isFinite($0).all().item(Bool.self) }),
                  let old = M5AttentionNext.convert("resident", state, k, v, start),
                  let changed = M5PanelAttention.convert("resident", state, k, v, start)
            else { throw AttentionFailure("Missing dense inputs") }
            eval(old, changed)
            for i in 0..<2 {
                let restored = try inverse(changed[i], i == 0 ? 16 : 32)
                let a = try differences(old[i].transposed(0, 2, 1, 3), expected[i])
                let b = try differences(restored, expected[i])
                guard a == 0, b == 0 else { throw AttentionFailure("Inverse BF16 mismatch") }
                inverseDiff += [a, b]
            }
        }
        guard M5PanelAttention.run("unknown", q, state, k, v, start, scale) == nil,
              M5PanelAttention.run("resident", q, state, k, v, capacity, scale) == nil,
              M5PanelAttention.run("resident", q, state, k, v, 0, scale) == nil,
              M5PanelAttention.run("resident", q, Array(state.dropLast()), k, v, start, scale) == nil,
              M5PanelAttention.run("resident", q, state, k, v, start, .nan) == nil,
              M5PanelAttention.run("resident", q.asType(.float32), state, k, v, start, scale) == nil
        else { throw AttentionFailure("Panel guard accepted an unsupported input") }

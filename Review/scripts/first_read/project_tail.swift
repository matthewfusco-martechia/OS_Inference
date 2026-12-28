    // Injected only into the isolated BalanceMeter. The final token uses
    // the ordinary MLX model. K/V at layer i consume every earlier hidden
    // state, so evaluating them bounds the preceding graph at four layers.
    static weak var terminal: BalanceMeter?
    private var finalOrigin: UInt64 = 0
    private var finalCount = 0
    private var finalRows = [[Int]]()

    private func snapshot(_ wait: UInt64) {
        let time = DispatchTime.now().uptimeNanoseconds - finalOrigin
        let live = Memory.activeMemory
        let cached = Memory.cacheMemory
        finalRows.append([finalCount, Int(time), Int(wait), live, cached, Memory.peakMemory])
    }

    func beginFinal(_ start: UInt64, _ remaining: Int) throws {
        guard valid, completed == 39 * (n / width), Self.current == nil, pending.isEmpty,
              Self.terminal == nil, finalOrigin == 0, remaining == 1,
              cache.allSatisfy({ $0.offset == n-1 })
        else { throw EngineError("Invalid last prompt token boundary") }
        finalOrigin = start
        Self.terminal = self
        snapshot(0)
    }

    func finalInput(_ owner: BaseKVCache, _ keys: MLXArray, _ values: MLXArray) {
        guard valid, finalCount < cache.count, owner === cache[finalCount], owner.offset == n-1,
              keys.shape == [1,8,1,128], values.shape == keys.shape,
              keys.dtype == .bfloat16, values.dtype == .bfloat16
        else { valid = false; return }
        if finalCount > 0 && finalCount % 4 == 0 {
            let t = DispatchTime.now().uptimeNanoseconds
            eval(keys, values)
            snapshot(DispatchTime.now().uptimeNanoseconds - t)
        }
        finalCount += 1
    }

    func endFinal() throws {
        defer { Self.terminal = nil }
        guard valid, Self.terminal === self, finalCount == 40, finalRows.count == 10,
              cache.allSatisfy({ $0.offset == n })
        else { throw EngineError("Missing final prompt token layers") }
        snapshot(0)
    }

    func emitFinal() throws {
        let data: [String:Any] = ["n": n, "layers": finalCount, "rows": finalRows]
        var record = Data("PROJECTTAIL ".utf8)
        record.append(try JSONSerialization.data(withJSONObject: data, options: [.sortedKeys]))
        record.append(10)
        FileHandle.standardError.write(record)
    }

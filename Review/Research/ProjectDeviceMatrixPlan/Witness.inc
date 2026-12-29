        func panelPreflight() throws {
            var rows = [[String:Any]]()
            var accepted = true
            for mode in 0...1 {
                var raw = [Float]()
                raw.reserveCapacity(64*192)
                let spikes: [Float] = [67108864, 1, -67108864, 1]
                for r in 0..<64 {
                    for c in 0..<192 {
                        if mode == 0 {
                            let term = 13*r + 17*c + (r*c)%23
                            raw.append(Float(term%31 + 1))
                        } else if r < 8 {
                            raw.append(c%16 == 0 ? spikes[(c/16)%4] : 0)
                        } else {
                            let term = 5*r + 7*c + (r*c)%41
                            let f = Float(term%251 - 125)
                            let shift = (17*r + 3*c)%21
                            raw.append(f * Float(1 << shift))
                        }
                    }
                }
                let lhs = MLXArray(raw).asType(.bfloat16)
                let modeBuffer = MLXArray([UInt32(mode)])
                func products(_ name: String, _ body: String) -> MLXArray {
                    let kernel = MLXFast.metalKernel(name: name,
                        inputNames: ["probeLeft","probeMode"], outputNames: ["probeRows"],
                        source: body, header: PlannedSource.vector, ensureRowContiguous: true)
                    return kernel([lhs,modeBuffer], grid:(128,1,1), threadGroup:(128,1,1),
                                  outputShapes:[[12288]],outputDTypes:[.float32])[0]
                }
                let ref = products("osc_plan_ordered16",PlannedWitness.k16)
                let alt = products("osc_plan_collective64",PlannedWitness.k64)
                eval(ref,alt)
                MLX.Stream.gpu.synchronize()
                let h = hash(ref), v = hash(alt)
                let finite = isFinite(ref).all().item(Bool.self)
                let changes = try diff(ref,alt)
                let casts = try diff(ref.asType(.bfloat16),alt.asType(.bfloat16))
                rows.append(["k16":h,"k64":v,"fp32":changes,"bf16":casts,"finite":finite])
                if !finite || changes != 0 || casts != 0 || h != v ||
                   (mode == 0 && h != "@BASIS") || (mode == 1 && h == "@BASIS") {
                    accepted = false
                }
            }
            try emit(["device":gpu.name, "ram_bytes":ProcessInfo.processInfo.physicalMemory,
                      "prefixes":rows])
            guard accepted else { throw Failure("Ordered panel identity failed") }
        }
        try panelPreflight()

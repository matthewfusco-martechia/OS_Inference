"""Stage the gate/up + SwiGLU trial from the two frozen unified builds.

    python3 -I -B -S "$SRC/m5_unified_fused.py" .
    bash buildm5fused.sh m5fused
    bash buildm5fuseddiag.sh m5fuseddiag
    OS_M5_UNIFIED=fused OS_M5_UNIFIED_STRICT=1 m5fused/oscilla probe ids.json --kv-bits 4 --max-tokens 64

The M5UNIFIED marker retains the seven-role CSV. Product and tail counts
refer to the five standalone kernels. The last field counts successful
combined gate/up/activation calls. Only the diagnostic build hashes the KV.
"""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys


HERE = Path(__file__).resolve().parent
PARENT = "a1d934fc6823d0145d73333145bcc2dfb146dfa1adf8a2ad7c302dda5863ebe4"
FULL = "a99caab5502c4441099a1c2e2afbc772c5b15233fd33dfa2a5bd9b0ff318dcf2"
MANIFEST = "d7092b32ae433732f5ffec09741599413a01d23cd3b216a29f1752d58641e7cf"
BUILD = {
    "": "a56fc7f057cc3086bc1f1aa1a8dad26be1b5b59135ca53d2d95eb510842ab027",
    "diag": "160c6cea59ed35c62fa5f590758d02478ac33ec8ec1dae8e49a2e5db24263bc3",
}
BRIDGES = {
    "M5UnifiedPair.swift": "ab1da695761c200df518a209a77cb827380d7ce0104c44953dce062310d04a6e",
    "M5UnifiedFusion.swift": "6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
}


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected source or result fingerprint for " + str(path))
    return data


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected unified source near " + old[:60])
    return text.replace(old, new)


def inputs(root):
    results = root.parent / "results"
    previous = results / "m5unified"
    plan = json.loads(checked(previous / "plan.json", PARENT))
    report = json.loads((previous / "verified.json").read_bytes())
    if (report["plan_sha256"] != PARENT or report["status"] != "verified" or report["trials"] != 30
            or not all(report["lengths"][n]["fidelity"] for n in ("8192", "32704"))):
        raise ValueError("Expected the verified unified study at both lengths")

    # Replay all 384 trials and warmups so the exactness requirement also
    # covers the two tails, each sampled layer and each baseline method.
    micro = results / "m5fusion"
    verify = runpy.run_path(str(HERE / "m5_unified_fusion_verify.py"))["fusion"]
    full = verify(micro / "full.jsonl", "full")
    if (full["sha256"] != FULL or full != json.loads((micro / "full.json").read_bytes())
            or full["trials"] != 384 or full["exact_shapes"] != 12 or not full["exact"]
            or not full["eligible"] or full["failures"]):
        raise ValueError("Expected exact gate/up fusion across all full micro cases")
    manifest = json.loads(checked(micro / "manifest.json", MANIFEST))
    if manifest["packedmore_sha256"] != plan["hashes"]["M5PackedSource.swift"]:
        raise ValueError("Different packed matrix header")
    extra = {name: checked(HERE / name, pin) for name, pin in BRIDGES.items()}
    source = "M5UnifiedFusionSource.swift"
    extra[source] = checked(root / "m5fusion" / source, manifest["output_sha256"])
    return plan["staged"], extra


FUSION = r'''            let gateProjection = block.products[Role.gate.rawValue]
            let upProjection = block.products[Role.up.rawValue]
            let active: MLXArray
            if let gb = gateProjection.biases, let ub = upProjection.biases,
               let result = M5UnifiedFusion.run(
                    post,
                    M5UnifiedPair.Product(weight: gateProjection.weight, scales: gateProjection.scales, biases: gb),
                    M5UnifiedPair.Product(weight: upProjection.weight, scales: upProjection.scales, biases: ub)) {
                active = result
                counts.fusionCalls[index] += 1
                if tail { counts.fusionTails[index] += 1 }
            } else {
                // A miss uses the original MLX projections and activation.
                // The per-layer checks below suppress the success marker
                // and fail a strict probe before any prediction is emitted.
                let gate = gateProjection(post)
                let up = upProjection(post)
                active = gate.dtype == up.dtype ? compiledSiluProduct(gate, up) : MLXNN.silu(gate) * up
            }
'''


def stage(text):
    text = change(text, 'Self.request == "on" || Self.request == "ffn"', 'Self.request == "fused"')
    text = change(text, """        var projections = [Int](repeating: 0, count: 39 * 7)
        var tails = [Int](repeating: 0, count: 39 * 7)
        var fused = 0""", """        var projections = [Int](repeating: 0, count: 39 * 5)
        var tails = [Int](repeating: 0, count: 39 * 5)
        var fusionCalls = [Int](repeating: 0, count: 39)
        var fusionTails = [Int](repeating: 0, count: 39)
        var fused: Int { fusionCalls.reduce(0, +) }""")
    text = change(text, "guard index < 39, input.dtype", "guard index < 39, i >= Role.down.rawValue, input.dtype")
    text = change(text, "let slot = index * 7 + i", "let slot = index * 5 + i - Role.down.rawValue")
    start = text.index("            let gate = project(.gate, post)")
    stop = text.index("            hidden = residual + project(.down, active)", start)
    text = change(text, text[start:stop], FUSION)
    text = change(text, "modes.count == 7, modes.allSatisfy",
                  'modes.count == 7, modes[0] == "naxlocal64", modes[1] == "naxlocal64",\n'
                  '              modes.allSatisfy')
    return change(text, 'counts.fused == (Self.request == "ffn" ? chunks * 39 : 0)',
                  """counts.fusionCalls.allSatisfy({ $0 == chunks }),
           counts.fusionTails.allSatisfy({ $0 == 1 }),
           calls == 195 * chunks, tails == 195, counts.fused == chunks * 39""")


def build(root):
    root = Path(root).resolve()
    staged, extra = inputs(root)
    jobs = []
    for suffix, pin in BUILD.items():
        old, new = "m5unified" + suffix, "m5fused" + suffix
        source = root / ("source" + old)
        dest, script = root / ("source" + new), root / ("build" + new + ".sh")
        if any(p.exists() for p in (dest, script, root / new)):
            raise FileExistsError("Expected a fresh scratch destination for " + new)
        files = {Path(path).name: checked(root / path, digest) for path, digest in staged.items()
                 if Path(path).parent == Path(source.name)}
        if len(files) != 8 or set(files) & set(extra):
            raise ValueError("Unexpected frozen Swift source set")
        files["M5Unified.swift"] = stage(files["M5Unified.swift"].decode()).encode()
        files.update(extra)
        original = checked(root / ("build" + old + ".sh"), pin).decode()
        command = change(original, 'test "$bin" = "' + old + '"', 'test "$bin" = "' + new + '"')
        command = change(command, source.name + "/*.swift", dest.name + "/*.swift")
        jobs.append((new, files, dest, script, command))
    for new, files, dest, script, command in jobs:
        dest.mkdir()
        for name, data in files.items():
            with (dest / name).open("xb") as f:
                f.write(data)
        with script.open("x") as f:
            f.write(command)
        print("bash", script.name, new)


if __name__ == "__main__":
    build(sys.argv[1])

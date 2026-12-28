"""Isolate a BF16 projection-plus-residual Metal store on the M5 bridge.

    python3 -I -B -S "$SRC/project_residual_stage.py"
    for b in m5residual m5residualdiag; do bash "build$b.sh" "$b"; done

Both lengths use the identical resident-fused parent. At 8192 also time
the installed m5extended arm separately to measure the bridge change.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE/"schedule_stage.py"))
check, digest, encode = (base[k] for k in ("check", "digest", "encode"))
PIN = "e5214960c3af109a000e9d1613897236b5ca6e253779b705ce17c9a2bf535bf4"
BUILD = "m5residual"
MARK = BUILD + "-stage.json"


def helper(source, change):
    # Both layouts must use exactly the same dot-product loop. Only
    # QuantizedBlockLoaderStaged, earlier in the header, is specialized.
    def body(text):
        signature = "METAL_FUNC void qmm_t_nax_staged_impl("
        check(text.count(signature) == 1, "Missing staged NAX helper")
        pos = text.index(signature)
        lo, hi = text.rindex("template <", 0, pos), text.index("\n}", pos) + 2
        return text[lo:hi]

    a, b = source.split('    static let vector = ###"""')
    control = body(a)
    check(body(b) == control, "Mismatched reduction implementations")
    epilogue = control.index("  y += (y_row + sm)")
    check("Dtile.store(y, N);" in control[epilogue:]
          and "Dtile.store_safe(y, N, short2(BN, rows));" in control[epilogue:], "Unexpected store")
    copied = change(control[:epilogue], "qmm_t_nax_staged_impl(", "oscilla_nax_residual(")
    copied = change(copied, "    device U* y,", "    const device U* residual,\n    device U* y,")
    metal = (HERE/"project_residual.metal").read_text()
    check(copied.count("BaseNAXFrag::mma(") == 1 and metal.endswith("}\n"), "Unexpected kernel")
    return ('enum ProjectResidualSource {\n    static let helper = ###"""\n\n'
            + copied + metal + '\n"""###\n}\n')


def bridge(text, change):
    text = change(text, "        var fused: Int", """        var adds = [Int](repeating: 0, count: 78)
        var addTails = [Int](repeating: 0, count: 78)
        var fused: Int""")
    anchor = "            // Only the final layer's K/V are consumers of this chunk."
    text = change(text, anchor, """            func add(_ role: Role, _ input: MLXArray, _ prior: MLXArray) -> MLXArray {
                let i = role.rawValue
                let p = block.products[i]
                guard index < 39, role == .output || role == .down,
                      Self.request == "resident-fused", let biases = p.biases,
                      let sum = ProjectResidual.run(modes[i], input, p.weight, p.scales, biases, prior)
                else { return prior + project(role, input) }
                let projection = index * 5 + i - Role.down.rawValue
                let addition = index * 2 + (role == .down ? 1 : 0)
                counts.projections[projection] += 1
                counts.adds[addition] += 1
                if tail {
                    counts.tails[projection] += 1
                    counts.addTails[addition] += 1
                }
                return sum
            }
""" + anchor)
    text = change(text, "hidden + project(.output, context)", "add(.output, context, hidden)")
    text = change(text, "residual + project(.down, active)", "add(.down, active, residual)")
    text = change(text, "        if counts.projections.allSatisfy", """        let adds = counts.adds.reduce(0, +)
        let addTails = counts.addTails.reduce(0, +)
        if counts.adds.allSatisfy({ $0 == chunks }), counts.addTails.allSatisfy({ $0 == 1 }),
           counts.projections.allSatisfy""")
    return change(text, r'\(historyTails) \(counts.fused)\n"',
                  r'\(historyTails) \(counts.fused) residual \(adds) \(addTails)\n"')


def generate(root):
    check(digest(HERE/"schedule_stage.py") == PIN, "Changed schedule stage")
    rows = {}
    for suffix in ("", "diag"):
        parent, script, files, change = base["parents"](root, 32704, suffix)
        pin = base["AUDIT"][32704] if suffix else base["controls"]()["32704"]["reference"]["binary"]
        check(digest(root/parent/"oscilla") == pin, "Changed parent executable")
        files["M5Unified.swift"] = bridge(files["M5Unified.swift"], change)
        files["ProjectResidual.swift"] = (HERE/"project_residual.swift").read_text()
        files["ProjectResidualSource.swift"] = helper(files["M5PackedSource.swift"], change)
        name = BUILD+suffix
        script = change(script, 'test "$bin" = "'+parent+'"', 'test "$bin" = "'+name+'"')
        script = change(script, "source"+parent+"/*.swift", "source"+name+"/*.swift")
        script = change(script, 'mkdir -p "$bin"', 'test ! -e "$bin" && test ! -L "$bin"\nmkdir "$bin"')
        rows["build"+name+".sh"] = script.encode()
        rows.update({"source"+name+"/"+k:v.encode() for k,v in files.items()})
    for k in ("M5Unified.swift", "ProjectResidual.swift", "ProjectResidualSource.swift"):
        check(rows["source"+BUILD+"/"+k] == rows["source"+BUILD+"diag/"+k], "Diagnostic drift")
    manifest = dict(sources={k:digest(HERE/k) for k in ("schedule_stage.py", "project_residual_stage.py",
                                                         "project_residual.metal", "project_residual.swift")},
                    staged={k:sha256(s).hexdigest() for k,s in rows.items()})
    rows[MARK] = encode(manifest)
    return rows


def stage(root, output):
    rows = generate(root)
    for k in [BUILD, BUILD + "diag", *{k.split("/")[0] for k in rows}]:
        check(not (output/k).exists() and not (output/k).is_symlink(), "Existing target " + k)
    for k, data in rows.items():
        path = output/k
        path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        with path.open("xb") as out:
            out.write(data)
    return digest(output/MARK)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, help="new scratch tree for CPU-only syntax review")
    args = p.parse_args()
    print(stage(args.root.resolve(), (args.output or args.root).resolve()))

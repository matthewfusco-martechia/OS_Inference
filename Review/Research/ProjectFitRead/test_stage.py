"""Only the original source tree and Apple Swift checks need the extra flags."""
import argparse
import json
from pathlib import Path
import runpy
import struct
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
STAGE = "fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8"
S = runpy.run_path(str(HERE / "stage.py"))
A = runpy.run_path(str(HERE.parent / "ProjectFitOperand/review.py"))
H,F = A["H"],A["F"]
SOURCE = None
SWIFT = False
TEMPLATE = S["read"](HERE / "Fit.swift.in").decode()


def case(frames,split):
    words = []
    stock = [[],[]]
    selected = [[],[]]
    results = [[],[],[],[]]
    for frame in frames:
        p,scale,bias,_ = H["oracle"](frame)
        (q,s,b),_ = F["fit"](frame,p,scale,bias,F["META"],"fit")
        if tuple(p) != q:
            raise ValueError("code change in oracle")
        words.extend(p)
        stock[0].append(scale)
        stock[1].append(bias)
        selected[0].append(s)
        selected[1].append(b)
        for offset,pair in enumerate(((scale,bias),(s,b))):
            v = F["reconstruct"](F["unpack"](p),*pair)
            results[offset].extend(map(F["bits"],v[0]))
            results[offset+2].extend(map(F["bf"],v[1+int(split)]))
    def pack(x,c):
        return list(struct.pack("<"+str(len(x))+c,*x))
    return [pack(words,"I"),*[pack(x,"H") for x in stock+selected]],results


class Fixture(unittest.TestCase):
    def test_bound(self):
        self.assertEqual(S["OPERAND"],A["STAGE"])
        self.assertEqual(S["digest"](TEMPLATE.encode()),
                         "58cde6026b2434cba52ba15c907178eefbc1328b1531c0acd1232a1165ec2e2b")
        self.assertEqual(S["digest"](S["read"](HERE / "stage.py")),
                         "d77c94d42da4e71c1c67bed565bdc7524c681ca87f0b3c645a74d4396f6db466")
        self.assertEqual(S["MODES"],["off","shadow","fit"])

    def test_scope(self):
        t = S["helper"](TEMPLATE)
        self.assertEqual(t.count(S["load"]("ProjectFitOperand/Fit.metal").read_text()),1)
        self.assertEqual(t.count("class FitBuffer {"),1)
        self.assertNotIn("@CHECKED_BUFFER@",t)
        self.assertIn('if n == 1 || (start > 0 && mode == "off")',t)
        self.assertIn('if mode != "fit" { return (s,b) }',t)
        self.assertIn("h & 0x7f80 != 0x7f80",t)
        self.assertIn("try fitRequire(words == t.chosenNative)",t)
        self.assertIn("if words != t.chosenPrefill",t)
        self.assertIn("guard let t = taps[layer], historical.insert(layer).inserted",t)

    def test_bad_anchors(self):
        for t in (TEMPLATE.replace("@CHECKED_BUFFER@",""), TEMPLATE+"@FITTER@"):
            with self.assertRaises(ValueError):
                S["helper"](t)
        metal = "constant float& scale [[buffer(12)]],\nfloat4 key = osc_unpack_narrow(kc, ks, kb, index, lane);\n"
        for count in (0,1,3):
            with self.assertRaises(ValueError):
                S["msl"](count*metal)
        observed = S["msl"](2*metal)
        self.assertEqual(observed.count("length == 32705 && index == 0"),2)
        self.assertEqual(observed.count("tid.y == 0"),1)
        self.assertEqual(observed.count("observed[lane] = key;"),2)

    def test_layout(self):
        steps = [min(2044,32703-start) for start in range(0,32703,2044)]+[1]
        self.assertEqual((len(steps),steps[-2:],sum(steps)),(17,[2043,1],32704))
        self.assertEqual(32*sum(steps[:-1])*40,41859840)
        self.assertEqual(len(steps[:-1])*40*7,4480)
        self.assertEqual(32768-(256+40*128*4),12032)
        self.assertEqual(len(A["S"]["corpus"]()),64)

    def test_cpu_oracle(self):
        frames = A["S"]["corpus"]()
        differences = [0]*3
        for i in range(0,len(frames),4):
            data,x = case(frames[i:i+4],False)
            other,y = case(frames[i:i+4],True)
            self.assertEqual(data,other)
            self.assertEqual([len(a) for a in data],[64,8,8,8,8])
            self.assertEqual(x[:2],y[:2])
            self.assertEqual([len(a) for a in x],[128]*4)
            differences[0] += int(x[0] != x[1])
            differences[1] += int(x[2] != x[3])
            differences[2] += int(x[3] != y[3])
        self.assertTrue(all(differences))

    def test_source(self):
        if SOURCE is None:
            self.skipTest("requires pinned source")
        files,m = S["render"](SOURCE)
        self.assertEqual(S["digest"](m),STAGE)
        receipt = json.loads(m)
        self.assertEqual(receipt["operand_stage"],S["OPERAND"])
        self.assertEqual(receipt["modes"],S["MODES"])
        self.assertEqual(receipt["witness_bytes"],32768)
        self.assertEqual(len(receipt["prompts"]),4)
        k = S["KIT"]+"PromptReader.swift"
        layer = files[k].decode()
        self.assertEqual(layer.count("trace.fields("),1)
        self.assertIn("let (scales,offsets) = base == 0",layer)
        self.assertIn("= part.wq",layer)
        self.assertIn("if width == 32 { trace.checkHistory",layer)
        self.assertIn("try trace.validate()",layer)
        self.assertIn("try trace.finish(audit.promptSHA)",layer)
        base = S["BASE"]
        original,_ = S["L"]["original"](SOURCE)
        self.assertEqual({p for p in files if files[p]!=original[p]},
              {k,S["KIT"]+"Oscilla.swift",S["order"]["COMMAND"]} |
              {base+s for s in ("Backend.hpp","Engine.cpp","include/OscillaEngine.h",
                                 "Metal/MetalBackend.mm","Metal/LongContext.hpp")})
        with tempfile.TemporaryDirectory() as d:
            out=Path(d).resolve()/".build"/"verify"
            self.assertEqual(S["stage"](SOURCE,out),STAGE)
            self.assertEqual(S["stage"](SOURCE,out,True),STAGE)
            with self.assertRaises(FileExistsError):
                S["stage"](SOURCE,out)
            (out/k).write_bytes(files[k]+b"\n")
            with self.assertRaises(ValueError):
                S["stage"](SOURCE,out,True)
            if SWIFT:
                for path in (k,S["KIT"]+"Oscilla.swift",S["order"]["COMMAND"]):
                    subprocess.run(["swiftc","-frontend","-parse","-"],input=files[path],check=True)

    def test_scalar_tap(self):
        if not SWIFT:
            self.skipTest("requires Swift")
        helper = TEMPLATE[TEMPLATE.index("private enum FitError:"):TEMPLATE.index("private final class FitLane")]
        program = "import Foundation\n"+helper.replace("@CHECKED_BUFFER@","")+'''
for row in try JSONDecoder().decode([[[UInt8]]].self,from: FileHandle.standardInput.readDataToEndOfFile()) {
    for split in [false,true] {
        let tap = try FitTap(codes:Data(row[0]),stock:(Data(row[1]),Data(row[2])),
                             used:(Data(row[3]),Data(row[4])),split:split)
        let words = [tap.originalNative,tap.chosenNative,tap.originalPrefill.map(UInt32.init),
                     tap.chosenPrefill.map(UInt32.init)]
        print(String(decoding:try JSONEncoder().encode(words), as:UTF8.self))
    }
}
do {
    let bad = Data(repeating:255,count:8)
    _ = try FitTap(codes:Data(repeating:0,count:64),stock:(bad,bad),used:(bad,bad),split:false)
    fatalError()
} catch FitError.invalid {}
'''
        frames = A["S"]["corpus"]()
        inputs,outputs = [],[]
        for i in range(0,len(frames),4):
            data,first = case(frames[i:i+4],False)
            _,second = case(frames[i:i+4],True)
            inputs.append(data)
            outputs.extend((first,second))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            main=root/"main.swift"
            main.write_text(program)
            subprocess.run(["swiftc","-module-cache-path",str(root/"cache"),"-O",
                            str(main),"-o",str(root/"tap")],check=True)
            answer=subprocess.check_output([str(root/"tap")],input=json.dumps(inputs).encode())
        self.assertTrue([json.loads(row) for row in answer.splitlines()]==outputs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    p.add_argument("--swift",action="store_true")
    opts,extra=p.parse_known_args()
    SOURCE=opts.source.resolve(strict=True) if opts.source else None
    SWIFT=opts.swift
    unittest.main(argv=["test_stage.py"]+extra)

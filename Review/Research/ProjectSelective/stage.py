"""Construct a fresh, single-turn, synthetic-only asymmetric affine4 profile."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    "ProjectG32Host/stage.py":"ea4d797dab2956c86fe779934454d9c66c41a3c52d3172ae1ea60a77b92dfc4f",
    "ProjectG32Host/Probe.swift.in":"dae0a9f539b8e79552a50c30074077d9dc109d4070f394b7d1f84952e0fd1e48",
    "ProjectG32Host/build.sh":"dcf2d06a5a8c6a1ed678de566548edba888797609ff1d6f83db1c9064d9d3f40",
    "ProjectG32Metal/stage.py":"8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64",
}
PANEL = "3063e6144e8d59468ca5bbd0259b25cbf3a9c892a46a5e991529d917f878accc"
CONTROL = "bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b"
LAYOUTS = {"k32":(32,64), "v32":(64,32)}


def digest(raw):
    return sha256(raw).hexdigest()


def check(value,msg):
    if not value:
        raise ValueError(msg)


def once(text,src,dst):
    check(text.count(src)==1,"unexpected source pattern "+src[:32])
    return text.replace(src,dst)


def source():
    paths = {name:ROOT/"Research"/name for name in SOURCES}
    for name,p in paths.items():
        check(p.resolve()==p and digest(p.read_bytes())==SOURCES[name],"changed generator")
    return (runpy.run_path(str(paths["ProjectG32Host/stage.py"])),
            runpy.run_path(str(paths["ProjectG32Metal/stage.py"])))


def prefill(text,kg,vg):
    # Use the pinned MLX primitive and preallocated planes. The original
    # QuantizedKVCache.updateQuantized assumes one group size for both tensors.
    text = once(text,"return row + row",
                """guard kvBits == 4 else { return row + row }
        let narrow: [(Int, DType)] = [(16, .uint32), (4, .bfloat16), (4, .bfloat16)]
        return """+("narrow + row" if kg==32 else "row + narrow"))
    text = once(text,"        let (k, v) = packed.updateQuantized(keys: keys, values: values)\n        offset = packed.offset",
                """        let planes = packed.innerState()
        let end = start + keys.dim(2)
        precondition(start == packed.offset && planes.count == 6 && end <= planes[0].dim(2))
        func write(_ x: MLXArray, _ base: Int, _ width: Int) {
            let part = quantized(x, groupSize: width, bits: 4)
            guard let biases = part.biases else { preconditionFailure("Expected affine coefficients") }
            planes[base][.ellipsis, start ..< end, 0...] = part.wq
            planes[base+1][.ellipsis, start ..< end, 0...] = part.scales
            planes[base+2][.ellipsis, start ..< end, 0...] = biases
        }
        write(keys, 0, K_WIDTH)
        write(values, 3, V_WIDTH)
        packed.offset = end
        offset = end
        guard let (k, v) = packed.getQuantizedState() else { preconditionFailure("Missing planes") }"""
                .replace("K_WIDTH",str(kg)).replace("V_WIDTH",str(vg)))
    text = once(text, "_ current: MLXArray) -> MLXArray {", "_ current: MLXArray, _ width: Int) -> MLXArray {")
    text = once(text, "groupSize: packed.groupSize", "groupSize: width")
    text = once(text,"attentionInput(k, keys), attentionInput(v, values)",
                f"attentionInput(k, keys, {kg}), attentionInput(v, values, {vg})")
    return once(text, "if extended && input.text.tokens.size > prefillStep {",
                """guard extended, reused == 0, !independent, prefillStep == 2048,
              input.text.tokens.size > prefillStep, splitCount == nil, cache.count == 40
        else { throw EngineError("Only a fresh, registered multi-chunk prompt is supported") }
        if extended && input.text.tokens.size > prefillStep {""")


def kernel(original,narrow,kg):
    # One group of 32 threads per coefficient pair. y=0,1 split the selected
    # 64 channels into consecutive halves. y=2 covers the other tensor.
    def append(text):
        a = text.index("    bool isValue = group.y != 0;")
        return text[a:text.index("\n}",a)]
    def unpack(text):
        a = text.index("inline float4 osc_unpack4(")
        return text[a:text.index("\n}",a)+2]
    fine = append(narrow).split("\n",1)[1].replace("group.x","tile")
    wide = append(original).split("\n",1)[1]
    is_value = "group.y == 2u" if kg==32 else "group.y != 2u"
    def branch(text):
        return "\n".join("    "+line for line in text.splitlines())
    body = (f"    const bool isValue = {is_value};\n"
            "    if (group.y < 2u) {\n"
            "        const uint tile = group.x * 2u + group.y;\n"+branch(fine)+
            "\n    } else {\n"+branch(wide)+"\n    }")
    out = once(original,append(original),body)
    out = once(out,unpack(original),unpack(original)+"\n\n"+
               unpack(narrow).replace("osc_unpack4(","osc_unpack_narrow("))
    role = "kc, ks, kb" if kg==32 else "vc, vs, vb"
    old = "osc_unpack4("+role+", index, lane)"
    check(out.count(old)==2,"both generic and grouped attention required")
    out = out.replace(old,old.replace("osc_unpack4","osc_unpack_narrow"))
    return once(out,"// One SIMD group per 64-value affine group. Each lane emits the two\n"
                "// adjacent nibbles consumed by MLX's packed uint32 cache layout.",
                "// Two 32-channel affine groups on one tensor for each 64-channel group on the other.")


def render(profile):
    kg,vg = LAYOUTS[profile]
    host,metal = source()
    files,receipt = host["render"](64)
    check(digest(receipt)==CONTROL,"stock stage drift")
    # Obtain the exact previously verified 32-channel append and unpack functions.
    fine = metal["transform"](files)
    def patch(name,func):
        files[name] = func(files[name].decode()).encode()
    patch(host["PROMPT"],lambda s:prefill(s,kg,vg))
    patch(metal["KERNEL"],lambda s:kernel(s,fine[metal["KERNEL"]].decode(),kg))
    patch(metal["BACKEND"],lambda s:once(s,"size(c.kv_heads*2,2),size(32)","size(c.kv_heads*2,3),size(32)"))
    patch(metal["ENGINE"],lambda s:once(s,"packed ? (i % 3 == 0 ? 64 : 4) : 256",
        f"packed ? (i % 3 == 0 ? 64 : (i % 6 < 3 ? {256//kg} : {256//vg})) : 256"))
    def command(s):
        s = once(s,"static let groupSize = 64",f'static let groupSize = ["key": {kg}, "value": {vg}]')
        return once(s,"40 * 8 * 2 * (64 + 4 * (128 / groupSize))",
                    f"40 * 8 * (128 + 4 * (128 / {kg} + 128 / {vg}))")
    patch(host["COMMAND"],command)
    manifest = json.loads(receipt)
    manifest.update(profile=profile,kv_group_size=dict(key=kg,value=vg),row_bytes=48640,
                    output=host["hashes"](files),parent=CONTROL,reserved_panel=PANEL,
                    generator={**SOURCES,"ProjectSelective/stage.py":digest(Path(__file__).read_bytes())})
    return files,(json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(profile,out):
    files,receipt = render(profile)
    if out is not None:
        out = out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve()==out,
              "new private directory under .build required")
        out.mkdir(parents=True,mode=0o700)
        for name,data in {**files,"stage.json":receipt}.items():
            path = out/name
            path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(),0o700 if name=="build.sh" else 0o600)
                f.write(data)
    return digest(receipt)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("profile",choices=LAYOUTS)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(stage(args.profile,args.out))

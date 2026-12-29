"""Compose a fresh K16/V64 experiment from the pinned, unmodified K32 reader."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = "3348a67f7d3383cc2f6bc8d9b082c47c6970f8be94d85906d4d3341ac3238567"
PINS = {"ProjectOrderRobustness/stage.py":"694681eb9b85308f3c6a44648b3f5b30fba1fe139847c6cee7b364711e315fff",
        "ProjectOrderRobustness/Scale.swift.in":"76227dbc715d347656b2b1bfa8f917f6c7bd65067134c6c908a413e200980c4f"}
for k,pin in PINS.items():
    path = HERE.parent/k
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Unexpected stager")
P = runpy.run_path(str(HERE.parent/"ProjectOrderRobustness/stage.py"))
L,BASE,KIT,check,read,once,digest = (P[k] for k in ("L","BASE","KIT","check","read","once","digest"))
MODES = ("stock","shadow","split")


def shader(s):
    s = once(s,"// Two 32-channel affine groups on one tensor for each 64-channel group on the other.",
             "// K32 stock, duplicated K32 coefficients or independent K16. Always V64.")
    a = "constant uint& position [[buffer(9)]],"
    s = once(s,a,a+"\n    constant uint& keyMode [[buffer(10)]],")
    s = once(s,"""    const bool isValue = group.y == 2u;
    if (group.y < 2u) {
        const uint tile = group.x * 2u + group.y;
        float x = (isValue ? value : key)[32 * tile + lane];""",
             """    const uint halves = keyMode == 0u ? 2u : 4u;
    const bool isValue = group.y == halves;
    if (!isValue) {
        const uint tile = group.x * halves + group.y;
        // In shadow each half sees all 32 values for the reduction, with
        // its own 16 channels first. In split the two lane halves agree.
        const uint source = keyMode == 0u ? 32u*tile + lane :
            keyMode == 1u ? 32u*(tile/2u) + (lane ^ (16u*(tile&1u))) :
                            16u*tile + (lane & 15u);
        float x = key[source];""")
    s = once(s,"uint dest = ((tile / 4) * capacity + position) * 4 + tile % 4;",
             """const uint groups = 2u*halves;
        uint dest = ((tile / groups) * capacity + position) * groups + tile % groups;""")
    s = once(s,"""        if ((lane & 1u) == 0)
            (isValue ? vc : kc)[dest * 16 + lane / 2]""",
             """        if ((lane & 1u) == 0 && (keyMode == 0u || lane < 16u))
            kc[dest * (keyMode == 0u ? 16u : 8u) + lane / 2]""")
    s = once(s,"""uint index, uint lane) {
    uint quarterHead = 4 * index + lane / 8;""",
             """uint index, uint lane, uint keyMode) {
    uint quarterHead = keyMode == 0u ? 4 * index + lane / 8 : 8 * index + lane / 4;""")
    arg = "constant float& scale [[buffer(12)]],"
    readkey = "float4 key = osc_unpack_narrow(kc, ks, kb, index, lane);"
    check(s.count(arg)==s.count(readkey)==2,"attention scope")
    s = s.replace(arg,arg+"\n    constant uint& keyMode [[buffer(13)]], device float4 *tap [[buffer(14)]],")
    a,b,c = s.split(readkey)
    def observe(guard):
        return ("float4 key = osc_unpack_narrow(kc, ks, kb, index, lane, keyMode);\n"
                "        if (length == 32705u && group.x == 0u && (t == 0u || t == 32704u)"+guard+")\n"
                "            tap[(t == 0u ? 0u : 32u) + lane] = key;")
    return a+observe(" && tid.y == 0u")+b+observe("")+c


def backend(s):
    # The parent supplies the blit for the 63 prompt-independent commands.
    s = once(s,"    float gain;","    float gain;\n    uint32_t keyMode;")
    s = once(s,"choices.bytes == 16384","choices.bytes == 65536")
    s = once(s,"scaled < 2 &&","scaled < 3 && append4.threadExecutionWidth == 32 &&")
    s = once(s,"if (scaled) p->scale = 0x1.164594p-4f;","p->keyMode = scaled;")
    s = once(s,"PARAM(position)},size(c.kv_heads*2,3),size(32));",
             "PARAM(position),PARAM(keyMode)},size(c.kv_heads*2,scaled ? 5 : 3),size(32));")
    s = once(s,"partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale)},",
             """partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                     PARAM(keyMode),Ref(scaleProof,16384 + 1024*i)},""")
    s = once(s,"        [b endEncoding];","""        [b copyFromBuffer:parameters sourceOffset:256*s+offsetof(Params,keyMode)
                 toBuffer:scaleProof destinationOffset:slot+40 size:4];
        [b endEncoding];""")
    return s.replace("scaleProof","recallProof").replace("scaled","keyTag")


def engine(s):
    a = "        const size_t rows = size_t(c.kv_heads) * capacity;"
    s = once(s,a,a+"""
        require(choices.data && choices.bytes == 65536, "K layout proof");
        const uint32_t tag = *static_cast<const uint32_t *>(choices.data);
        require(tag < 3, "K layout selector");""")
    s = once(s,"(i % 6 < 3 ? 8 : 4)","(i % 6 < 3 ? (tag ? 16 : 8) : 4)")
    return once(s,"Fresh scale study","Fresh key group study")


def reader(s,helper):
    start = "// A single page owned by this request"
    check(s.count(start)==1,"wrong marker")
    s = s[:s.index(start)]+helper
    s = once(s,"        let choice = try ScaleProof()\n","")
    s = once(s,"        let promptCache: [BaseKVCache]",
             "        let choice = try RecallProof()\n        let promptCache: [BaseKVCache]")
    s = once(s,"    init(_ packed: QuantizedKVCache) {","""    private let witness: RecallProof
    private let layer: Int
    init(_ packed: QuantizedKVCache, _ witness: RecallProof, _ layer: Int) {
        self.witness = witness
        self.layer = layer""")
    s = once(s,"packed.map { ChunkKVCache($0) }",
             "packed.enumerated().map { ChunkKVCache($0.element,choice,$0.offset) }")
    s = once(s,"        write(keys, 0, 32)","""        witness.visit(layer,start,end-start)
        if RecallLayout.width == 32 {
            write(keys, 0, 32)
        } else {
            let (codes,scales,biases) = RecallLayout.fields(keys)
            planes[0][.ellipsis, start ..< end, 0...] = codes
            planes[1][.ellipsis, start ..< end, 0...] = scales
            planes[2][.ellipsis, start ..< end, 0...] = biases
        }""")
    a = "        return (attentionInput(k, keys, 32), attentionInput(v, values, 64))"
    s = once(s,a,"""        let dense: MLXArray
        if RecallLayout.width == 32 {
            dense = attentionInput(k, keys, 32)
        } else {
            dense = RecallLayout.unpack(k,end)
            dense[.ellipsis, start ..< offset, 0...] = keys
        }
        if start == 2044 {
            witness.taps[layer] = dense[0,0,0,0...].asData(access:.copy).data
        }
        return (dense, attentionInput(v, values, 64))""")
    s = once(s,"[(16, .uint32), (4, .bfloat16), (4, .bfloat16)]",
             "[(16, .uint32), (128/RecallLayout.width, .bfloat16), (128/RecallLayout.width, .bfloat16)]")
    s = once(s,'let audit = try ActiveKV(profile: "k32",','let audit = try ActiveKV(profile: RecallLayout.profile,')
    s = once(s,"choiceProof = try choice.proof(audit.promptSHA)",
             "choiceProof = try withExtendedLifetime(tensors) { try choice.proof(audit.promptSHA,plane) }")
    # Keep each physical profile in a distinct logical hash domain.
    s = once(s,'["k32", "v32"].contains(profile)','["k32", "k16"].contains(profile)')
    s = once(s,'k = profile == "k32" ? 32 : 64','k = profile == "k32" ? 32 : 16')
    s = once(s,'v = profile == "k32" ? 64 : 32','v = 64')
    s = once(s,"let active: Int","let active, bytesPerRow: Int")
    s = once(s,"active * 48640","active * bytesPerRow")
    return once(s,"Mark(active: rows, planes:","Mark(active: rows, bytesPerRow: k == 16 ? 53760 : 48640, planes:")


def cli(s):
    s = once(s,'["key": 32, "value": 64]','["key": RecallLayout.width, "value": 64]')
    s = once(s,'let mode = env["OS_ORDER_SCALE"], ["stock","scaled"].contains(mode)',
             'env["OS_ORDER_SCALE"] == nil, let mode = env["OS_RECALL_KEYS"], RecallLayout.modes.contains(mode)')
    s = once(s,'proof["profile"] as? String == "k32"','proof["profile"] as? String == RecallLayout.profile')
    s = once(s,'output["scale_probe"]','output["recall_probe"]')
    return once(s,"128 / 32 + 128 / 64","128 / RecallLayout.width + 128 / 64")


def render(source):
    files,receipt = P["render"](source)
    check(digest(receipt)==PARENT,"prior stage")
    parent = json.loads(receipt)
    swift = read(HERE/"Recall.swift.in")
    edits = {BASE+"Metal/LongContext.hpp":shader, BASE+"Metal/MetalBackend.mm":backend,
             BASE+"Engine.cpp":engine, KIT+"PromptReader.swift":lambda s:reader(s,swift.decode()),
             L["order"]["COMMAND"]:cli}
    for k,fn in edits.items():
        files[k] = fn(files[k].decode()).encode()
    hashes = {k:digest(v) for k,v in files.items()}
    check({k for k in hashes if hashes[k]!=parent["output"][k]}==set(edits),"edit scope")
    del parent["scale_bits"]
    widths = {m:dict(key=32 if m=="stock" else 16, value=64) for m in MODES}
    gen = {**parent["generator"],**PINS,"ProjectRecallRepair/Recall.swift.in":digest(swift),
           "ProjectRecallRepair/stage.py":digest(read(HERE/"stage.py"))}
    receipt = dict(parent,profile="recall-key-groups",modes=MODES,layout_parent=PARENT,
                   kv_group_size=widths,row_bytes={"stock":48640,"shadow":53760,"split":53760},
                   witness_bytes=65536,output=hashes,generator=gen)
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


stage = L["bind"](L["stage"],render=render)
if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    print(stage(args.source,args.out,args.check))

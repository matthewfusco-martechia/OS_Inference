"""Create a disposable copy of the service pilot. No packages, linker or device calls."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
HELPER=HERE.parent/"ProjectDecodeYield/stage.py"
if HELPER.resolve()!=HELPER or sha256(HELPER.read_bytes()).hexdigest()!="de429d325c07049db4a68143d2cd24682f96843a9de9afd41590bab0a2648dbb":
    raise ValueError("wrong inventory helper")
D=runpy.run_path(str(HELPER))
inventory,digest,read,check=(D[k] for k in ("inventory","digest","READ","CHECK"))
BASE="0294c4338983308acc84a27981c862bd4e736c8511b63f848ffd9a282212a7a7"
SOURCE="01919d41e2a77d836b7d13ad3ce709acffc45cf73dde139297b306af7f0573a5"
SESSION="Research/ProjectSession/"
READER="Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
SERVICE=SESSION+"PrivateService.swift"
WARM=SESSION+"WarmControl.swift"
BUILD="scripts/project/build.sh"
DEPS={
    "mlx-swift-lm/Libraries/MLXLLM/Models/Qwen3.swift":"669a5bc17db782184758072d96fe6ce1a58c8eee1d2af548890ef6d415722c31",
    "mlx-swift-lm/Libraries/MLXLLM/LLMModel.swift":"bc55a8728aebd776441cd3619990b8e54d5a4d6bb6184d69e609a3e50245308d",
    "mlx-swift-lm/Libraries/MLXLMCommon/AttentionUtils.swift":"14ed7b12816ed83cb68c4c0f10c56d0f32c03ed780afc1a5dde6023a527247c3",
    "mlx-swift-lm/Libraries/MLXLMCommon/KVCache.swift":"52698df945620eb29763d97b80b75bba5bd9c1e763e817c5df99b63925532da8",
    "mlx-swift/Source/MLXNN/Quantized.swift":"ba8252d70aab7ecf93eb3d050abc6a59962e66ad5f96e61cfeeafd6c2a86ad5c",
    "mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp":"947e92b5d51134f329698b2497a8315b135a0012994af385ef296adb962b5850",
    "mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels/quantized_nax.h":"1af9bdcee1bf2e199f9846d4b7817ca6f1d4dc2286c654d6eef144c5b7aba2b9",
}
ORIGINAL="""        let output = withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
            model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
        }
        let prediction = argMax(output.logits[0, -1], axis: -1)"""
SELECT="""        #if OS_PROJECT_SERVICE
        let head = agent == 2 ? privateHead : nil
        let output: LMOutput
        if let head {
            guard foreground, limit == 64, spec.width == 0, shared == 0, matched == 0, !creating,
                  audit, !reuse, authorization != nil, mapping == nil, tail.capacity == 512,
                  reserved == 512 * 46080, prompt.count == rem.tokens.size,
                  (service != nil || (serviceChat == nil && liveInbox == nil))
            else { throw LiveError.boundary }
            output = try withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
                try head.project(rem[text: .newAxis], tail.layers, live: service != nil) {
                    model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
                }
            }
        } else {
            output = withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
                model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
            }
        }
        let finalRow = output.logits[0, -1]
        let prediction = argMax(finalRow, axis: -1)
        #else
"""+ORIGINAL+"""
        #endif"""


def generate(base):
    data=inventory(Path(base))
    check(digest(data)==BASE,"wrong service revision")
    def edit(key,old,new):
        text=data[key].decode()
        check(text.count(old)==1,"stale anchor "+key)
        data[key]=text.replace(old,new).encode()

    data[SERVICE]+=b"\n"+read(HERE,"ProjectionWords.swift.in")+b"\n"+read(HERE,"Projection.swift.in")
    at="    private(set) var measuredService: PrivateService?"
    edit(READER,at,at+"\n    private(set) var privateHead: PrivateProjection?")
    at='        guard model is Qwen3Model else { throw EngineError("Expected extended Qwen3-14B") }'
    edit(READER,at,at+"""
        #if OS_PROJECT_SERVICE
        if let arm = ProcessInfo.processInfo.environment["OS_PROJECT_PRIVATE_HEAD"] {
            guard authorization != nil else { throw LiveError.boundary }
            privateHead = try PrivateProjection(model, native, arm)
        }
        #endif""")
    edit(READER,ORIGINAL,SELECT)
    at="        let buffers = try tail.buffers(tensors)"
    edit(READER,at,"""        #if OS_PROJECT_SERVICE
        if let head {
            try checkpoint()
            try head.confirm(finalRow, first: first, live: service != nil)
        }
        #endif
"""+at)
    at='        var line = Data("PROJECT_SERVICE ".utf8)'
    edit(WARM,at,"""        var tag = "PROJECT_SERVICE "
        if let projection = source.privateHead {
            tag = "PROJECT_PRIVATE_HEAD "
            detail["projection"] = try projection.proof()
        }
        var line = Data(tag.utf8)""")
    # The source equation is bound to specific dependency implementations.
    # The launch driver pins the actual linked executable independently.
    lines=['if [[ "${3:-serial}" == service ]]; then']
    for key,pin in DEPS.items():
        lines.append(f'    [[ "$(shasum -a 256 "$dep/{key}" | cut -d" " -f1)" == "{pin}" ]] || exit 65')
    lines.append("fi")
    edit(BUILD,"for b in ", "\n".join(lines)+"\nfor b in ")
    return data


def stage(base,out=None,verify=False,xcode=None):
    files=generate(base)
    check(digest(files)==SOURCE,"changed overlay")
    if xcode is not None:
        for key,pin in DEPS.items():
            read(Path(xcode)/"SourcePackages/checkouts",key,pin)
    if out is None:
        check(not verify,"missing --out")
    else:
        out=Path(out).absolute()
        check(out.resolve()==out,"unsafe copy")
        if not verify:
            out.mkdir(mode=0o700,exist_ok=False)
            for key,content in files.items():
                target=out/key
                target.parent.mkdir(mode=0o700,exist_ok=True,parents=True)
                with target.open("xb") as f:
                    f.write(content)
        check(inventory(out)==files,"staged source drift")
    return SOURCE


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--xcode",type=Path)
    a=p.parse_args()
    print(stage(a.base,a.out,a.check,a.xcode))

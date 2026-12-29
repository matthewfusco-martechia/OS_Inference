"""Render an isolated 8192-token G64 reader in memory. No build, input or grant."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BRIDGE = "622be8c3f84b9ed18deb645ec167a26d8cb7fb5e597e6c5e2fcf192ddce7e2ed"
WAVE = "ac394d87ea3a42593f2e73cb494d99ba5b9146ad014ef8b0916ba19fa5c5f29a"
PARENTS = {
    "ReaderWave.swift":"f0f054874dc8ca24afb3a2f3a22adbfb719336c39cf8f6f736bd5f3e3e186dab",
    "WaveProjection.swift":"d9d6f698765229a9ed0b031ae2ed3558642865a9b027d493863887345d19ae5b",
    "WaveHeader.swift":"0a8d5675d944bd0bf6fbe23a16a28cbec6b46b81c2c98d8be58513ae419fd1e0",
    "WaveText.swift":"b9687c126fdc3df1a5bb9602fd26e43a3345c607609a322cc58727b2ee15be6b",
    "BandPacked.swift":"a6a41bb203ec0724f9ab14ac9494646e2ed768b93cdee2016efb4b422fe781ca",
    "M5Packed.swift":"2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f",
    "ShortSources.swift":"0d531c1fd77d13c2362c42fb738dca032aa167177bc51d94aabefec19cf2a675",
}
PACKED_HEADER = "af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b"
TIMED = "c41b48fca26d79f6c7469aab2a8d3511901ff6fcfc17201d9b56e975847da840"
FINAL = "eca250e114fa34d8d6828f3b7a805c33936efd242cbfacc9abeb3d390d155308"
SHADOW = "38f5d3f7d1212fd7a71292a8265ae01005c547156d716e00b57fc9cd7eab0535"
REGISTERED = "0c2d371d985f25da9f67689f49475e876b1271bbbc719e6cb8811447d494381f"
HISTORICAL = (36977, "e7b33e225ead86f24c99cad91d689a260247769f3eb596e287271e37396e16cc")
PUBLIC = "f079022dc7fcd4f35fd5b550538be99b8d962d5497529c400465630c768f5b56"
EXTRA = {
    **{k:PARENTS[k] for k in ("WaveProjection.swift","WaveHeader.swift","BandPacked.swift")},
    "ReaderWave.swift":"b364a65102e24203006ffe7437dd770a059cb2a4266ebefdf470221cb1f3c864",
    "WaveText.swift":"f26fda42513212457dcbf427e8a7482ae0d93c2339ec70094b6818666a01ddc3",
    "ShortSources.swift":"68dbceeb04060e3fb54e013eb93fdf388edd118bebbdf29633aa47e86b788411",
    "WaveCheck.swift":"6cd9f2e025d6b18417b1cdc94be4f75a40a15d28fe4119e8586198f4a5500719",
}
TEMPLATES = ("BridgeMethods.swift.in","WaveCheck.swift.in")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def check(file,pin):
    require(file.resolve()==file and file.is_file() and sha(file.read_bytes())==pin,"source drift")


def once(text,a,b,count=1):
    require(text.count(a)==count,"anchor "+a[:38])
    return text.replace(a,b)


def token_major(text, grid):
    """Transpose the rank-four Q view only. Swap the two addressing indices back."""
    def change(x,rev):
        require("qStrides[~]" not in x and x.count("qStrides[")==5,"unexpected Q stride")
        a,b=("2","1") if rev else ("1","2")
        x=once(x,"qStrides["+a+"]","qStrides[~]")
        x=once(x,"qStrides["+b+"]","qStrides["+a+"]",4)
        x=once(x,"qStrides[~]","qStrides["+b+"]")
        if grid:
            require(x.count("q_shape[")==9 and x.count("q_strides")==3,"unexpected Q shape")
            x=once(x,"q_shape["+b+"]","q_shape["+a+"]",9)
        return x
    result=change(text,False)
    require(change(result,True)==text,"inverse transpose")
    return result


def graph(text):
    # Use MLX's own contiguity conversion in both the alternative and cost
    # control. A token-major Q view is already contiguous at the tested pitch.
    for a,b,c in [
        ("osc_reader_8192_","osc_prompt_8192_tokens_",3),
        ("ensureRowContiguous: false","ensureRowContiguous: true",2),
        ("append: () throws -> (dense:[MLXArray],end:Int),","dense: [MLXArray], meter: WaveMeter,",1),
        ("let kv = try append()\n        guard kv.end == end, kv.dense.count == 2, kv.dense.allSatisfy",
         "try meter.enter(arm,layer,start)\n        guard dense.count == 2, dense.allSatisfy",1),
        ("let shared = [q] + kv.dense","let shared = [q.transposed(0,2,1,3)] + dense",1),
        ("_ rows: Int) -> MLXArray {","_ rows: Int) throws -> MLXArray {",1),
        ("return solo(args,","let y = solo(args,",1),
        ("outputDTypes:[.bfloat16])[0]","""outputDTypes:[.bfloat16])[0]
            try meter.record(0,rows)
            return y""",1),
        ("_ x: MLXArray) -> [MLXArray] {","_ x: MLXArray) throws -> [MLXArray] {",1),
        ("""if tap { return WaveTap.run(mode,x,p.codes,p.scales,p.biases) }
            return [BandPacked.run(mode,x,p.codes,p.scales,p.biases)]""",
         """let y = tap ? WaveTap.run(mode,x,p.codes,p.scales,p.biases) :
                [BandPacked.run(mode,x,p.codes,p.scales,p.biases)]
            try meter.record(i+1,x.dim(1))
            return y""",1),
        ("= project(","= try project(",4),
        ("context = attention(b,rows)","context = try attention(b,rows)",1),
        ("pending = (b+1,outputs[0])","try meter.record(5,next)\n                pending = (b+1,outputs[0])",1),
        ("return concatenated(parts,axis:1)","try meter.leave()\n        return concatenated(parts,axis:1)",1),
    ]:
        text=once(text,a,b,c)
    require("append()" not in text and "kv.dense" not in text and
            all(s not in text for s in ("eval(","asData(",".item(","synchronize(")), "hidden barrier")
    return text


def reader(base):
    require(sha(base) in (REGISTERED,SHADOW),"missing bridge")
    text=base.decode()
    seam="            let attention = MLXFast.scaledDotProductAttention(queries:q,"
    code="""            if start > 0, let arm = Self.selected {
                let source = hidden
                hidden = try autoreleasepool {
                    try substitute(arm,block,index,start,q,source,k,v,dk,dv)
                }
                history += 1
                continue
            }
"""
    scope="        if active { try schedule.finish(rem.tokens.size) }"
    methods=(HERE/TEMPLATES[0]).read_text()
    edits=[
        ('guard ["full","stride"].contains(mode),','guard permitted(),'),
        ("    private func forward(",methods+"\n    private func forward("),
        (seam,code+seam),
        ("""!owner.unexpected, owner.counts.allSatisfy({ $0 == chunk }),
                      owner.tails.allSatisfy({ $0 == (chunk == 4 ? 1 : 0) })""",
         "Self.scope(owner,chunk)"),
        ('let audit = Self.mode == "stride"','let audit = Self.mode == "stride" || Self.detached'),
        ("attentionCalls == 156, history == 117","attentionCalls == (Self.selected == nil ? 156 : 39), history == 117"),
        ("        return input.text[processed...]","""        if let arm = Self.selected { try complete(owner,arm) }
        return input.text[processed...]"""),
        ('    var proof: String {\n        "BRIDGE8 ','''    func proof() throws -> String {
        if Self.selected != nil {
            guard let receipt else { throw ReaderWave.Fault.witness }
            return receipt
        }
        return "BRIDGE8 '''),
        ("bridgeProof = bridge.proof","bridgeProof = try bridge.proof()"),
        (scope,"""        if active, Bridge8.selected != nil {
            guard Bridge8.scope(schedule,4), rem.tokens.size == 1, bridgeProof != nil
            else { throw ReaderWave.Fault.handoff }
            schedule.rows = 0
        } else if active { try schedule.finish(rem.tokens.size) }""")]
    for old,new in edits:
        text=once(text,old,new)
    require(text.count("cache.update(keys:k, values:v)")==1 and
            text.index("cache.update(keys:k, values:v)")<text.index("guard let query else")<text.index(code) and
            text.count("osc_generate(")==text.count("model.nextTokenLogits(")==1 and
            text.index("if active, Bridge8.selected")<text.index("model.nextTokenLogits("),"cache routing")
    restored=text
    for old,new in reversed(edits):
        restored=once(restored,new,old)
    require(restored.encode()==base,"inverse bridge")
    return text.encode()


def verify(files,historical):
    require(type(historical) is bool and set(files)==set(EXTRA)|{"PromptReader.swift"} and
            all(type(v) is bytes for v in files.values()),"isolated source set")
    p=files["PromptReader.swift"]
    if historical:
        require((len(p),sha(p))==HISTORICAL,"historical composition")
    else:
        require(sha(p)==PUBLIC,"structural composition")
    require(all(sha(files[k])==v for k,v in EXTRA.items()),"operator composition")


def compose(repo, original=None):
    """No path to a private source. The coordinator may pass original authenticated bytes."""
    b=repo/"Research/ReaderBridge/stage.py"
    check(b,BRIDGE)
    check(repo/"Research/ReaderWave/source.py",WAVE)
    B=runpy.run_path(str(b))
    W=B["W"]
    if original is None:
        src=B["inputs"](repo)
        base=B["_compose"](src,B["shadow"](src),False)
    else:
        base=B["historical"](repo,original)
    require(sha(base)==(SHADOW if original is None else REGISTERED),"parent")
    many=W["parents"](repo,8192)
    wave=W["render"](repo,8192)
    joined={**many,**wave}
    require(all(sha(joined[k])==p for k,p in PARENTS.items()),"operator source")
    files={**wave,"BandPacked.swift":many["BandPacked.swift"]}
    band=W["literal"](many["ShortSources.swift"].decode(),"band")
    short='enum ShortSources {\n    static let band = ###"""\n'+token_major(band,False)+'\n"""###\n}\n'
    files.update({"ShortSources.swift":short.encode(),
                  "WaveText.swift":token_major(wave["WaveText.swift"].decode(),True).encode(),
                  "ReaderWave.swift":graph(wave["ReaderWave.swift"].decode()).encode(),
                  "PromptReader.swift":reader(base),
                  "WaveCheck.swift":(HERE/TEMPLATES[1]).read_bytes()})
    verify(files,original is not None)
    meta=dict(schema=1,scope="public-topology" if original is None else "source-only",
              parent=sha(base),original=B["SHORT"],bridge=BRIDGE,wave=WAVE,
              expected_historical=dict(size=HISTORICAL[0],sha256=HISTORICAL[1]),
              expected_swift_sources=FINAL,
              required_parent_sources={"M5Packed.swift":PARENTS["M5Packed.swift"],
                                       "M5PackedSource.swift":PACKED_HEADER},
              required_predecessors=["ShortAttentionGate","SerialBands","LongBands","MixedBands",
                                     "MixedLongBands","GridContract","TimedState","ReaderBridge"],
              inputs=PARENTS,templates={k:sha((HERE/k).read_bytes()) for k in TEMPLATES},
              source={k:sha(v) for k,v in files.items()},dispatch=False,timing=False)
    return files,meta


def inventory(files):
    require(type(files) is dict and all(type(k) is str and type(v) is bytes
                                         for k,v in files.items()),"Swift files")
    # Match ProjectTimedState.stage.enc(hashes(create)), including the LF.
    hashes={k:sha(v) for k,v in files.items()}
    return sha((json.dumps(hashes,sort_keys=True,separators=(",",":"))+"\n").encode())


def verify_final(files):
    require(inventory(files)==FINAL and len(files)==13,"short recipe")


def integrate(repo, original, generated):
    """Take the *entire* returned ProjectTimedState.sources(...)[0] before recipes.
    Return a new, separate Swift source set and no commands or authority.
    """
    require(inventory(generated)==TIMED and type(original) is bytes,"TimedState source parent")
    files,meta=compose(repo,original)
    verify(files,True)
    parent={k.removeprefix("sourcets8/"):v for k,v in generated.items() if k.startswith("sourcets8/")}
    required=meta["required_parent_sources"]
    require(set(parent)==set(required)|{"PromptReader.swift","Oscilla.swift","TimedState.swift"} and
            all(sha(parent[k])==pin for k,pin in required.items()) and
            set(parent)&set(files)=={"PromptReader.swift"},"m5extended inventory")
    result={"sourceprompt8/"+k:v for k,v in {**parent,**files}.items()}
    result["oscilla/Command.swift"]=generated["oscilla/Command.swift"]
    verify_final(result)
    return result,dict(meta,timed_sources=TIMED,swift_sources=FINAL)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--repo",type=Path,default=ROOT)
    print(json.dumps(compose(cli.parse_args().repo.resolve(strict=True))[1],sort_keys=True,indent=2))

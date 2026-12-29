"""Pure source composition for the registered seven-question transfer. No launching."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ROOT=REPO/"Review/Research"
PARENT="fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8"
READER="Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
COMMAND="Apps/BaselineBench/Sources/oscilla/Command.swift"
PROFILE="fit-transfer-01"
STAGE="05be5b78f5c6e5c05aa70a1134f82335d242a2b6bdecde5be152d97c21b83d4f"
MAP="9e3b4b9ba68ef36bddf72740e6758bf6874714f5e297642eb7d44a32f2d88306"
# Provenance fields of the frozen registration. Neither is executed or read.
ORIGINAL_STAGER="c14c984fdb1483cafec4fe56dc17988d0258bae690fbd77803f32a719494046e"
ORIGINAL_RUNNER="121b5b680d429c0a29e33079946c4e57b87f11a6500056e9aae59dc321a284b3"
N=32704
ADDED=("agent_a","agent_b","baseline","chat","archive_dictionary","held_out_logbook")
NAMES=("sham",)+ADDED
LF=ADDED[:4]
MODES=("off","shadow","fit")
SCHEDULE=tuple((n,m) for n in NAMES for m in MODES)
AUTH={"ProjectFitRead/stage.py":"d77c94d42da4e71c1c67bed565bdc7524c681ca87f0b3c645a74d4396f6db466",
      "ProjectFitRead/Fit.swift.in":"58cde6026b2434cba52ba15c907178eefbc1328b1531c0acd1232a1165ec2e2b",
      "ProjectFitTrial/study.py":"a08adc512425fab1eb92d52d6c04a2ce37bfd16a9b2a32bc52de7d932b994d7e",
      "ProjectRecoveryPanels/check.py":"dff91431ca8726aa777c312ca6d45817d980cdd20a601494fd1277a2bcee3f81"}


def need(test,why):
    if not test:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def pin(obj):
    return digest(encode(obj))


def check(path,h):
    need(path.resolve(strict=True)==path and path.is_file() and digest(path.read_bytes())==h,"source changed")


for path,h in AUTH.items():
    check(ROOT/path,h)
FRONTIER=REPO/"Research/RecoveryFrontier/frontier.py"
check(FRONTIER,"b798d90c807378d17be4822157218310fad04a751a56c22f0dca2f3810f586f4")
F=runpy.run_path(str(FRONTIER))
S=runpy.run_path(str(ROOT/"ProjectFitTrial/study.py"))
P=runpy.run_path(str(ROOT/"ProjectRecoveryPanels/check.py"))
R=runpy.run_path(str(ROOT/"ProjectFitRead/stage.py"))
need(S["STAGE"]==PARENT and S["MODES"]==MODES,"parent")
ORDER=R["order"]
OLD={"32704/"+name:h for name,h in S["R"]["PROMPTS"].items()}


def prompts(controls):
    return {"32704/"+name:controls[name]["prompt"] for name in NAMES}


def _edit(files,controls):
    """Two framing-only replacements and one explicit opt-in."""
    once=R["once"]
    new=prompts(controls)
    cli=once(files[COMMAND].decode(),ORDER["table"](OLD).decode(),ORDER["table"](new).decode())
    cli=once(cli,'        guard env["OS_REQUIRE_POWER"] == "1",',
        '        guard env["OS_FIT_TRANSFER"] == "retention-01", env["OS_REQUIRE_POWER"] == "1",')
    # The outer command checked exact raw input bytes before parsing and
    # independently checks sha256(data) against the KV receipt after the run.
    h=lambda names:json.dumps([controls[n]["prompt"] for n in names])
    a='''        let encoded = try JSONEncoder().encode(prompt)
        let audit = try ActiveKV(profile: "k32", promptSHA: ActiveKV.hex(SHA256.hash(data: encoded)),'''
    b='''        let encoded = try JSONEncoder().encode(prompt)
        let plainSHA = ActiveKV.hex(SHA256.hash(data: encoded))
        let lineSHA = ActiveKV.hex(SHA256.hash(data: encoded + Data([10])))
        let plainPins: Set<String> = @PLAIN@
        let linePins: Set<String> = @LINE@
        guard plainPins.contains(plainSHA) != linePins.contains(lineSHA)
        else { throw ActiveKV.Failure.history }
        let audit = try ActiveKV(profile: "k32", promptSHA: linePins.contains(lineSHA) ? lineSHA : plainSHA,'''
    b=b.replace("@PLAIN@",h([n for n in NAMES if n not in LF])).replace("@LINE@",h(LF))
    return {**files,COMMAND:cli.encode(),READER:once(files[READER].decode(),a,b).encode()}


def verify_parent_sources(files,raw):
    need(digest(raw)==PARENT,"wrong fit stage")
    prior=json.loads(raw)
    need(encode(prior)==raw and prior["prompts"]==OLD and set(files)==set(prior["output"]) and
         len(files)==12 and all(digest(x)==prior["output"][k] for k,x in files.items()),"unverified parent output")
    return prior


def _extend(controls,source):
    files,raw=source
    prior=verify_parent_sources(files,raw)
    result=_edit(files,controls)
    output={k:digest(v) for k,v in result.items()}
    need({k for k,h in output.items() if h!=prior["output"][k]}=={COMMAND,READER},"scope drift")
    m=dict(prior,profile=PROFILE,transfer_parent=PARENT,parent_output=pin(prior["output"]),
           prompts=prompts(controls),linefeed=list(LF),output=output,
           transfer_source=ORIGINAL_STAGER,launch_allowed=False)
    need(pin(output)==MAP and pin(m)==STAGE,"transfer generation mismatch")
    return result,m

def inputs():
    host,_=R["L"]["select"]["source"]()
    need(len(host["STOCK"])==11,"stock inventory")
    return host["STOCK"]


def stock_status(source):
    """Read only the eleven registered names. A partial tree is fine for report replay."""
    source=Path(source).absolute()
    need(source.is_dir() and source.resolve(strict=True)==source,"source root")
    states={"matched":[], "changed":[], "missing":[]}
    for k,v in inputs().items():
        path=source/k
        if not path.is_file() or path.resolve(strict=True)!=path:
            key="missing"
        else:
            key="matched" if digest(path.read_bytes())==v else "changed"
        states[key].append(k)
    return states


def overlay(parent_files,parent_manifest):
    """Apply the framing changes to a fully authenticated FitRead source inventory."""
    need(type(parent_manifest) is bytes,"raw fit manifest")
    return _extend(F["controls"](),(parent_files,parent_manifest))


def compose(source):
    """No Git or build fallback. Use the unmodified public FitRead generator."""
    ready=stock_status(source)
    need(len(ready["matched"])==11,"required stock bytes unavailable")
    return overlay(*R["render"](source))


def describe():
    controls=F["controls"]()
    stock=stock_status(REPO/"Review")
    return dict(schema=1,profile=PROFILE,parent=PARENT,stage=STAGE,output=MAP,
                observed_stock={k:len(v) for k,v in stock.items()},
                local_source_sha256=digest(Path(__file__).read_bytes()),
                prompts=prompts(controls),linefeed=list(LF),cases=list(NAMES),
                slots=len(SCHEDULE),modes=list(MODES),launch_allowed=False)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,help="Require composition from the exact approved source tree")
    opt=p.parse_args()
    info=describe()
    if opt.source is not None:
        files,m=compose(opt.source)
        info.update(composed_files=len(files),composed_sha256=pin(m))
    print(json.dumps(info,sort_keys=True,indent=2))

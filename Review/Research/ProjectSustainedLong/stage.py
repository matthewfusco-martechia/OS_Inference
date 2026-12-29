"""Only a disposable 32K sibling of the 8K sustained host. No native compilation or launch."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "ProjectSustainedChat"
FROZEN = {
    "stage.py":"8e99b21d30d535b504714fbe0caa0914a2e94cfe13cedf0476708326fd9bfed5",
    "study.py":"2edff4416b675fea7bde9f70cbc439f0b78de2d07a869098ce25df229e226596",
    "Control.swift.in":"7fc99a4f699cebbe207ddeaa5e76e37d90834dd9de4dd117ee9be0a6dca000d7",
    "Inbox.swift.in":"59f80c0889d29fd5cbae336ccb9b6569030ba0d14f66a17745c08273fc30d8c6",
    "Reader.swift.in":"8f8deac014e9af89656a2b76ccf29dff8fddb9b7cb212cb48088d397c0433113",
    "Windows.swift.in":"daa1c2e991b5284b5ca65e9d2eb61702ecab483cfb6e961e1e8915895b875b03",
}
BASE = "0645178e3cd275335f8b8fb896e2cc992de248b2ff52cbdbea87b675026f4d1f"
SOURCE = "915f8ddebb9c301f9eba09554828180755e318759b9ac8d08a0120e9c44f55fd"
HOST = "Research/ProjectSession/InteractiveContract.swift"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
for name,pin in FROZEN.items():
    file = PARENT/name
    if file.resolve()!=file or sha256(file.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed parent component "+name)
T = runpy.run_path(str(PARENT/"stage.py"))
check,digest,encode = (T[k] for k in ("check","digest","encode"))


def overlay(files):
    check(digest(files)==BASE,"unrecognized sustained host")
    result = dict(files)
    def replace(name,old,new):
        check(result[name].count(old)==1,"ambiguous native guard")
        result[name] = result[name].replace(old,new)
    replace(HOST,b'args[4] == "sustained-8192-" + arm, n == 8192',
            b'args[4] == "sustained-32704-" + arm, n == 32704')
    replace(HOST,b'return ["schema": 1, "n": 8192, "run": label, "arm": arm,',
            b'return ["schema": 1, "n": 32704, "run": label, "arm": arm,')
    replace(HOST,b'try record(pass, outer, .served, 28)',
            b'try record(pass, outer, .served, slot == 0 ? 21 : 28)')
    replace(READER,b'prior.prefixUsed == 0, prior.privateRows == 134, prior.capacity == 512',
            b'prior.prefixUsed == 0, prior.privateRows == 166, prior.capacity == 512')
    return result


def generate(base):
    return overlay(T["generate"](base))


def render(base,out=None,verify=False):
    files = generate(base)
    check(digest(files)==SOURCE,"changed staged source")
    proof = dict(parent=BASE, revision=T["V"]["Veto"].revision, generated=SOURCE, inputs=FROZEN,
                 generator=T["V"]["digest"](T["V"]["read"](HERE,"stage.py")),
                 changed={k:sha256(files[k]).hexdigest() for k in (HOST,READER)})
    if out is not None:
        out = Path(out).absolute()
        check(out.resolve()==out,"redirected output")
        if not verify:
            out.mkdir(mode=0o700)
            for path,data in files.items():
                target=out/path
                target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                with target.open("xb") as fp:
                    fp.write(data)
                target.chmod(0o700 if path==T["BUILD"] else 0o600)
            with (out/"stage.json").open("xb") as fp:
                fp.write(encode(proof))
        check(T["inventory"](out)==files and T["V"]["read"](out,"stage.json")==encode(proof),
              "invalid staged tree")
    else:
        check(not verify,"missing stage")
    return proof


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    print(encode(render(args.base,args.out,args.check)).decode(),end="")

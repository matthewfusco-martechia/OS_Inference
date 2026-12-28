"""Exercise a scoped, opt-in Swift release on an extracted reader with data-free slots."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
KIT = Path("Apps/BaselineBench/Sources/OscillaSessionKit")
READERS = {
    "8af62a95190f8b72649b3b78383141aae9f31e2cdb155abd5452e5c0895fdb46":"combined",
    "5224902e809c0c4cd5707858a8c4c5de3f984c83fc440de50661ccb020ffdd4f":"reliable",
    "e86b7750198e8a548bb27a936e2731cab45788a74b876578aabe10014e7d4345":"warm",
}
STORAGE = "929b785cb45294d63e066016cd7259128324aeed77bc0cf034800a7d972c2d06"
FIELDS = """    private var project: ProjectMapping?
    private var branches: [Int: ProjectBranch] = [:]
"""
REVISION = """    #if OS_PROJECT_BACKGROUND_RELEASE
    private var backgroundEpoch = BackgroundEpoch()
    private var project: ProjectMapping? {
        didSet { backgroundEpoch = BackgroundEpoch() }
    }
    private var branches: [Int: ProjectBranch] = [:] {
        didSet { backgroundEpoch = BackgroundEpoch() }
    }
    #else
""" + FIELDS + "    #endif\n"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    check(p.is_file() and not p.is_symlink(), "expected regular source")
    return p.read_bytes()


def digest(raw):
    return sha256(raw).hexdigest()


def render(repo):
    kit=repo/KIT
    reader=read(kit/"ProjectReader.swift")
    storage=read(kit/"ProjectStorage.swift")
    key=digest(reader)
    check(key in READERS and digest(storage)==STORAGE, "reader or authorization source changed")
    source=reader.decode()
    check(source.count(FIELDS)==1 and "backgroundEpoch" not in source, "ambiguous state")
    extra=read(HERE/"Release.swift").decode()
    text=source.replace(FIELDS,REVISION)+"\n"+extra
    check(text.removesuffix("\n"+extra).replace(REVISION,FIELDS)==source, "unrelated change")
    return READERS[key],storage.decode(),text,dict(parent=key,storage=STORAGE,
                 experiment=digest(extra.encode()),staged=digest(text.encode()))


def section(text, left, right):
    check(text.count(left)==text.count(right)==1, "ambiguous reader extract")
    return text[text.index(left):text.index(right)]


def fixture(repo):
    kind,storage,text,manifest=render(repo)
    # Real stored state observers, execution lane, reset, revocation and grant checks.
    # The harness substitutes only slot payloads and the host authorization fixture.
    core=section(text,"    private func claimLane(","    package func auditBranch(")
    if kind=="combined":
        check("liveInbox" not in core, "unexpected inbox")
    else:
        check("if liveInbox != nil" in core, "missing inbox protection")
    model=read(HERE/"Fixture.swift").decode()
    scope=section(text,"    private let authorization: (any ProjectAuthorization)?",
                       "    private let prefill = ")
    check(scope.count("private let lane = NSLock()")==1,"missing original lock")
    for key,block in (("// INJECT SYNC",scope),("// INJECT FIELDS",REVISION),
                      ("// INJECT OPERATIONS",core)):
        check(model.count(key)==1, "invalid host substitute")
        model=model.replace(key,block)
    check(text.endswith(read(HERE/"Release.swift").decode()), "not the same release code")
    return kind,storage+"\n"+model+"\n"+read(HERE/"Release.swift").decode(),manifest


def verify(repos):
    with tempfile.TemporaryDirectory(prefix="background-release-") as cache:
        results=[]
        for repo in repos:
            kind,source,manifest=fixture(repo)
            flags=[] if kind=="combined" else ["-DOS_PROJECT_LIVE"]
            cmd=["swift","-swift-version","6","-package-name","ReleaseStudy",
                 "-module-cache-path",cache,"-DOS_PROJECT_BACKGROUND_RELEASE",*flags,"-"]
            run=subprocess.run(cmd,input=source,text=True,stdout=subprocess.PIPE,
                               timeout=60,check=True)
            expected="unbound passed" if not flags else "unbound and bound passed"
            check(run.stdout.strip()==expected,"fixture did not finish")
            results.append(dict(kind=kind,**manifest,fixture=digest(source.encode()),result=expected))
    return dict(form="data-free Swift fixture",readers=results,device_tested=False,eligible_for_release=False)


def compare(actual):
    data=read(HERE/"results.json")
    check(digest(data)=="22a025bee5db5445004634b184719cf9f6b795bbcdd0feb5b1ce6dd0456e586d",
          "changed Swift result")
    registered=json.loads(data)
    rows={r["kind"]:r for r in registered["readers"]}
    checked=set()
    for row in actual["readers"]:
        key=row["kind"]
        check(key not in checked and rows.get(key)==row, "unexpected reader result")
        checked.add(key)
    check(checked and actual==dict(registered,readers=actual["readers"]), "release status differs")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("repos",nargs="+",type=Path)
    p.add_argument("--verify",action="store_true")
    opts=p.parse_args()
    result=verify(opts.repos)
    if opts.verify:
        compare(result)
    print(json.dumps(result,indent=2,sort_keys=True))

"""Stage one isolated v9 serial host with an opt-in authenticated restore fit."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
REV = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
BASE = "e62e3a0fc7e9fb017ac7678bcf506f4974fd1ae09cde17fb3cf9e006004adfef"
SOURCE = "86ac00bc5ae3601088bd876d018cd92b9c67968c564b1b254509d7e4e3b466c2"
CHANGES = "ddd681114f83d99dd95d7f18e5b61af126793113ff64e8641bfa4f669b46ad1d"
PARTS = {
    "RestoreFit.cpp.in": "34cae8e89cb379da1d8127e6685463dbc055d5806a989a4416da8752eac2877d",
    "RestoreFit.swift.in": "8f48b5569ec53faca06fe448eeb1306e65b6d2bc7978a8def09df67451b27a69",
    "receipt.py": "adcf528bec5de06e9896e6a6a740dde7a94fc7b360fbb65a0f7735bb966644c4",
}
SESSION = "Research/ProjectSession/"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
BUILD,HELPER = "scripts/project/build.sh","scripts/project/FitReceipt.py"
ARCHIVE,HEADER,IO,HOST = (SESSION+n for n in ("AppleArchive.swift","ArchiveIO.h","ArchiveIO.cpp","Probe.swift"))
READER = KIT+"ProjectReader.swift"
MODIFIED = (BUILD,HELPER,ARCHIVE,HEADER,IO,HOST,READER)


def read(path):
    if path.resolve()!=path or not path.is_file() or path.stat().st_size>16<<20:
        raise ValueError("invalid source path")
    return path.read_bytes()


def part(name):
    raw = read(HERE/name)
    if sha256(raw).hexdigest()!=PARTS[name]:
        raise ValueError("changed overlay "+name)
    return raw


part("receipt.py")
R = runpy.run_path(str(HERE/"receipt.py"))
require,digest,encode = (R[k] for k in ("require","digest","encode"))


def tree(files):
    return digest(encode({k:digest(v) for k,v in files.items()}))


def inventory(folder,staged=False):
    root = Path(folder).resolve(strict=True)
    files = {BUILD:read(root/BUILD)}
    if staged:
        files[HELPER] = read(root/HELPER)
    for name in (SESSION,KIT,"Sources/OscillaEngine"):
        for item in (root/name).rglob("*"):
            require(not item.is_symlink(),"linked source")
            if item.is_file() and item.suffix in {".swift",".cpp",".mm",".h",".hpp",".metal"}:
                files[str(item.relative_to(root))] = read(item)
    return files


def compose(original):
    require(tree(original)==BASE,"wrong v9 parent")
    files = dict(original)
    def patch(name,old,new):
        text = files[name].decode()
        require(text.count(old)==1,"ambiguous source in "+name)
        files[name] = text.replace(old,new).encode()

    files[HELPER] = part("receipt.py")
    patch(BUILD,"umask 077",'''umask 077
[[ "$#" == 3 && "$2" == fit && "$3" == serial ]] || exit 64''')
    patch(BUILD,'mkdir -p "$out/headers"','''mkdir -p "$out/headers"
python3 -I -B -S scripts/project/FitReceipt.py "$xcode" before''')
    patch(BUILD,'shasum -a 256 "$out/project-probe"','''python3 -I -B -S scripts/project/FitReceipt.py "$xcode" after
shasum -a 256 "$out/project-probe"''')
    patch(HEADER,"size_t os_project_size(OSProjectFile *);",'''size_t os_project_size(OSProjectFile *);
bool os_project_fit_stable(OSProjectFile *);
bool os_project_fit_read(OSProjectFile *, size_t offset, void *, size_t);''')
    patch(IO,"    size_t size = 0, position = 0;","    size_t size = 0, position = 0;\n    struct stat fitOpened{};")
    patch(IO,"            f->size = size_t(st.st_size);",
          "            f->size = size_t(st.st_size);\n            f->fitOpened = st;")
    files[IO] += b"\n"+part("RestoreFit.cpp.in")

    patch(ARCHIVE,"    private var generation = Data()",'''    private var generation = Data()
    let fitRequested: Bool
    private var fitStarted = false, fitComplete = false
    private(set) var fitReadBytes = 0, fitRows = 0, fitSeconds = 0.0''')
    patch(ARCHIVE,"save: (width: Int, chunks: Int)? = nil) throws {",
          '''save: (width: Int, chunks: Int)? = nil, fitRestore: Bool = false) throws {
        guard !fitRestore || save == nil else { throw ArchiveError.invalid }
        fitRequested = fitRestore''')
    patch(ARCHIVE,"private func open(_ count: Int, index: Int) throws -> Data",
          "private func open(_ count: Int, index: Int, at offset: Int? = nil) throws -> Data")
    patch(ARCHIVE,'''        guard payload.withUnsafeMutableBytes({ os_project_read(file, $0.baseAddress, $0.count) })
        else { throw ArchiveError.incomplete }''','''        if let offset {
            guard fitRequested, fitStarted, !fitComplete, count == 32,
                  payload.withUnsafeMutableBytes({ os_project_fit_read(file, offset, $0.baseAddress, $0.count) })
            else { throw ArchiveError.incomplete }
            fitReadBytes += payload.count
        } else {
            guard payload.withUnsafeMutableBytes({ os_project_read(file, $0.baseAddress, $0.count) })
            else { throw ArchiveError.incomplete }
        }''')
    patch(ARCHIVE,"        guard !writer else { throw ArchiveError.invalid }",
          "        guard !writer, !fitRequested || fitComplete else { throw ArchiveError.invalid }")
    files[ARCHIVE] += b"\n"+part("RestoreFit.swift.in")

    patch(READER,'''        _ = try admit(OSC_KV_RESTORE, count: prompt.count, limit: 0, shared: 0, candidate: spec.authorized)''',
          '''        let fit = (records as? ProjectArchive).flatMap { $0.fitRequested ? $0 : nil }
        let rows = try fit?.fittedRows(prompt, width: spec.width, authorized: spec.authorized,
                                      lease: authorization, owner: owner) ?? spec.authorized
        guard (0...spec.authorized).contains(rows), rows % spec.width == 0 else { throw ArchiveError.invalid }
        // A miss keeps v9's original admission and sequential mismatch behavior. It allocates nothing.
        _ = try admit(OSC_KV_RESTORE, count: prompt.count, limit: 0, shared: 0,
                      candidate: rows == 0 ? spec.authorized : rows)''')
    patch(READER,"                guard let data = try records.read(chunk, ids, layer) else { break chunks }",
          '''                guard let data = try records.read(chunk, ids, layer) else { break chunks }
                guard complete < rows else { throw ArchiveError.invalid }''')
    patch(READER,"                        ids: Array(prompt.prefix(spec.authorized)), width: spec.width)",
          "                        ids: Array(prompt.prefix(rows)), width: spec.width)")
    patch(READER,"        if complete > 0, let p = candidate {",'''        try fit?.confirmFit(complete)
        if complete > 0, let p = candidate {''')
    patch(READER,"            afterSeal?()","            afterSeal?()\n            try fit?.confirmFit(complete)")

    patch(HOST,'        let planData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))',
          '''        let fitValue = env["OS_PROJECT_RESTORE_FIT"] ?? "0"
        let fit = fitValue == "1"
        try check(fitValue == "0" || (fit && mode == "restored"), "Invalid restore experiment")
        let planData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))''')
    patch(HOST,'''                                                         budget: budget, keys: key)''',
          '''                                                         budget: budget, keys: key, fitRestore: fit)''')
    patch(HOST,'                        result["archive_read_bytes"] = archive.transferred',
          '''                        result["archive_read_bytes"] = archive.transferred
                        if fit {
                            result["fit_read_bytes"] = archive.fitReadBytes
                            result["fit_rows"] = archive.fitRows
                            result["fit_s"] = archive.fitSeconds
                        }''')
    return files


def validate_stage(info):
    for name in PARTS:
        part(name)
    require(type(info) is dict and set(info)=={"schema","parent","base","source","generator","changed"}
            and type(info["changed"]) is dict and set(info["changed"])==set(MODIFIED)
            and digest(encode(info["changed"]))==CHANGES,"wrong overlay files")
    expected = dict(schema=1,parent=REV,base=BASE,source=SOURCE,generator=digest(read(HERE/"stage.py")),
                    changed=info["changed"])
    require(encode(info)==encode(expected),"wrong source receipt")
    return info


def validate_build(obj,info):
    return R["validate"](obj,validate_stage(info))


def receipt(files):
    require(tree(files)==SOURCE,"different staged source")
    return validate_stage(dict(schema=1,parent=REV,base=BASE,source=SOURCE,
                               generator=digest(read(HERE/"stage.py")),
                               changed={p:digest(files[p]) for p in MODIFIED}))


def check(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and root.is_dir(),"invalid build root")
    expected = compose(inventory(parent))
    require(inventory(root,True)==expected,"changed source")
    info = receipt(expected)
    require(read(root/"stage.json")==encode(info),"changed source receipt")
    return info


def build_receipt(parent,out):
    info = check(parent,out)
    root = Path(out).absolute()
    raw = read(root/"build-inputs.json")
    obj = validate_build(json.loads(raw),info)
    require(encode(obj)==raw and all(obj[k]==v for k,v in R["outputs"](root).items()),"binary drift")
    before = read(root/R["BIN"]/"release-before.json")
    require(before==encode({k:obj[k] for k in ("stage_sha256","release")}),"changed Release inputs")
    return obj


def stage(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and not root.exists(),"new private slot required")
    files = compose(inventory(parent))
    files["stage.json"] = encode(receipt(files))
    root.mkdir(mode=0o700,parents=True)
    for name,raw in files.items():
        path = root/name
        path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
        path.chmod(0o700 if name==BUILD else 0o600)
    return check(parent,root)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-build",action="store_true")
    args = p.parse_args()
    action = build_receipt if args.check_build else check if args.check else stage
    print(encode(action(args.parent,args.out)).decode(),end="")

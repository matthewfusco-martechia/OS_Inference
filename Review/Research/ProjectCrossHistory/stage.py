"""Create only the seven authorized question/history combinations from the K32 matched host."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "b1efaff68c85d68ebbb4c363eb60cbc6f7c568fb1989d2471acaa1aa0e712032"
PARENT = "c6c7341120658e833b8cf2dac891ab6aa7957f43c0eca895c44b8440f7c624e1"
O,S,E = "original","sham","exchange"
SCHEDULE = [(O,O,48),(S,S,42),(E,E,48),(O,S,42),(S,O,42),(E,O,48),(O,E,48)]
PROMPTS = {O:"229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
           S:"12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af",
           E:"72f8f8c00ef7c0a03bc0e7aa47fb6d9db2ee79955b79ae263f12fea897ca3ac1"}
# Compact array + LF, directly sliced from order-01 K32 predictions. No stop supplied.
PREFIXES = {(O,48):"0acdad9f0a682ec3c424153fcf5ba19ceabb648c1b1198b8b9c0671067c32e26",
            (O,42):"a4dad80a4aeca6ac5b6fc24e7dce95bf93104c4f619d41f90b09264cb6711760",
            (S,42):"65cb409465bfce45233115391354abcae06c9062bc5dca42e43631c0b17f0e20",
            (E,48):"ebb665fc83f565518b2c588dd0b34d9440d2a9e08e4aab98367eeec8c551cfa2"}
ALLOWED = {v:[PREFIXES[b,i] for a,b,i in SCHEDULE if a==k] for k,v in PROMPTS.items()}
CLI = "Apps/BaselineBench/Sources/oscilla/Command.swift"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"


def digest(data):
    return sha256(data).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def once(text,old,new):
    check(text.count(old)==1,"different source anchor")
    return text.replace(old,new)


def overlay(files,raw):
    check(digest(raw)==PARENT,"unexpected K32 source")
    manifest = json.loads(raw)
    hashes = lambda x:{k:digest(v) for k,v in x.items()}
    check(hashes(files)==manifest["output"],"unbound input")
    out = dict(files)
    out[READER] = once(files[READER].decode(),"supplied.count == 27 || supplied.count == 55",
                       "supplied.count == 42 || supplied.count == 48").encode()
    code = files[CLI].decode()
    old = code[code.index("    static let prompts:"):code.index("    static let metadata:")]
    prompts = "".join(f'        "{k}": 32704,\n' for k in ALLOWED)
    histories = "".join(f'        "{k}": {json.dumps(v)},\n' for k,v in ALLOWED.items())
    code = once(code,old,"    static let prompts: [String: Int] = [\n"+prompts+"    ]\n"
                "    static let histories: [String: [String]] = [\n"+histories+"    ]\n")
    for a,b in [("histories[sha256(data)] == teacherSHA","histories[sha256(data)]?.contains(teacherSHA) == true"),
                ("--matched-history","--cross-history"),("offline matched-history","offline crossed-history"),
                ('"mode": "matched"','"mode": "crossed"'),('Data("MATCHED ".utf8)','Data("CROSSED ".utf8)')]:
        code = once(code,a,b)
    out[CLI] = code.encode()
    check({k for k in files if files[k]!=out[k]}=={CLI,READER},"unexpected core edits")
    del manifest["teacher_sha256"]
    manifest.update(output=hashes(out),prompts=PROMPTS,cross_parent=PARENT,
                    mode="crossed_history",allowed=ALLOWED)
    manifest["generator"]["ProjectCrossHistory/stage.py"] = digest(Path(__file__).read_bytes())
    return out,(json.dumps(manifest,separators=(",",":"),sort_keys=True)+"\n").encode()


def render():
    path = HERE.parent/"ProjectMatchedHistory/stage.py"
    check(path.resolve()==path and digest(path.read_bytes())==BASE,"unexpected generator")
    return overlay(*runpy.run_path(str(path))["render"]("k32"))


def stage(out=None):
    files,receipt = render()
    if out is not None:
        dest = Path(out).absolute()
        check(".build" in dest.parent.parts and dest.resolve()==dest and ".." not in dest.parts,"use new .build slot")
        dest.mkdir(parents=True,mode=0o700)
        for key,raw in {**files,"stage.json":receipt}.items():
            path = dest/key
            path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(),0o700 if key=="build.sh" else 0o600)
                f.write(raw)
    return digest(receipt)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    print(stage(parser.parse_args().out))

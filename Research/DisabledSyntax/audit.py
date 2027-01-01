"""Replay a disabled syntax-only observation. This file cannot invoke a compiler."""
from hashlib import sha256
from pathlib import Path
import ast
import json
import re

D = Path(__file__).resolve().parent
F = D.parent / "FitTransferRetry"
H = "808909eb599216020f874183599ba3a3c95a13b524c10a62f4ce88635e9a88a4"
P = "db27198706420f7713a86dbb0ca30e1686a6249ad0473e4e1cdd61d4f3673f16"
PIN = "6ed3d655c028fe81325b0145473462c579a2f946c0862fc5a047e4affb34f393"
BASE = "9e3b4b9ba68ef36bddf72740e6758bf6874714f5e297642eb7d44a32f2d88306"
TARGET = "a9c4706ceeefb1fb338fa41a1f1eb12a0e18dcb297b1b80f4f5484037fe02244"
ARGS = "2101e5d765b98e22aaaabf2a857932276c4eda22051603927e7b366dc451e920"
NAMES = ["swift-parse", "clang-syntax"]


def need(ok, cause):
    if not ok:
        raise ValueError(cause)


def serialize(o):
    return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def same(a, b):
    return serialize(a) == serialize(b)


def digest(b):
    return sha256(b).hexdigest()


def get(path, h):
    raw = path.read_bytes()
    need(digest(raw) == h, "pinned file")
    return raw


def evidence():
    return json.loads(get(D/"observed.json", PIN))


def plan(manifest):
    # Extract the literal command pieces without importing the historical harness.
    src = get(F/"test_natural.py", H)
    natural = get(F/"natural.py", P)
    tree = ast.parse(src)
    fn, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "test_source"]
    runs = sorted([n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.run"],
                  key=lambda node:node.lineno)
    need(len(runs)==2 and all(len(c.args)==1 and isinstance(c.args[0], ast.List) and
         [(k.arg,ast.unparse(k.value)) for k in c.keywords] == [("cwd","tmp"),("check","True")] for c in runs), "calls")
    a,b = [c.args[0].elts for c in runs]
    need(isinstance(a[-1],ast.Starred) and isinstance(b[-1],ast.Subscript) and
         b'NATURAL_PHASE_DISABLED' in src and TARGET.encode() in natural, "historical template")
    need(type(manifest) is list and len(manifest)==12 and all(type(pair) is list and len(pair)==2
         and type(pair[0]) is str and type(pair[1]) is str and re.fullmatch("[a-f0-9]{64}",pair[1])
         for pair in manifest), "source entries")
    need(len(dict(manifest)) == 12 and digest(serialize(dict(manifest))+b"\n")==TARGET, "source map")
    swift = [k for k,_ in manifest if k.endswith(".swift")]
    engine, = [k for k,_ in manifest if k.endswith("/Engine.cpp")]
    cmds = [list(map(ast.literal_eval,a[:-1]))+swift, list(map(ast.literal_eval,b[:-1]))+[engine]]
    need(digest(serialize(cmds))==ARGS and all("build.sh" not in x for x in cmds), "source order")
    return cmds


def audit(d):
    need(same([d["schema"],d["device"],d["power"]],[1,"M5 Pro 48 GiB","AC"]), "device")
    need(same(d["discovery"],dict(missing="REPO",checks_started=0)), "discovery preserved")
    need(same([d[k] for k in ("original_sources","mirror_exact","staged_sources")],[11,6,12]), "source counts")
    need(d["base"]==BASE and d["disabled"]==TARGET and d["arguments"]==ARGS and
         d["tools"]=="f9b7f1c06f3b440b777efaa160b15bb7b3cf01091eacb93e37551cecc2112dc7", "inputs")
    need(same(d["first"],dict(compiler=[0,None],supervisor=1,wrapper=1,acceptance=None,
         decision="hold_module_timestamp",omitted=["clang-syntax"],guards=8,marker_count=1,
         marker_bytes=0,replay_exit=0)), "original stop")
    need(same(d["refused"],REFUSED) and len(REFUSED)>=1, "pre-submission refusal")
    for veto in d["refused"]:
        need(veto["phase"]=="pre-submit" and veto["submitted"] is False and
             veto["wrapper"]==1 and veto["replay"]==0 and
             veto["accepted"] is veto["child"] is veto["compiler"] is veto["supervisor"] is None and
             min(veto["delta"])>=0 and max(veto["delta"])>0 and
             veto["cause"]==[k for k,n in zip(("swapins","swapouts"),veto["delta"],strict=True) if n],
             "unspent output")
    cmds = plan(d["manifest"])
    need(same(d["commands"],[dict(role=n,argv=a,status=0,diagnostics=0)
                              for n,a in zip(NAMES,cmds,strict=True)]), "compiler outcome")
    need(same(d["exits"],dict(wrapper=0,supervisor=0,review=0)), "supervision")
    need(len(d["cpu"])==len(d["gpu"])==4 and
         all(len(x)==2 and all(type(i) is int and 65<=i<=100 for i in x) for x in d["cpu"]) and
         all(type(i) is int and 0<=i<=15 for i in d["gpu"]), "admission")
    need(type(d["guards"]) is int and d["guards"]>=11 and same(d["swaps_delta"],[0,0]) and
         same(d["survey"],SURVEY) and d["survey"]["stable_ns"]>=300_000_000_000, "guards")
    need(same(d["temporary_markers"],MARKERS) and same(d["module_markers"],MODULES), "temporary files")
    for group in (d["temporary_markers"],d["module_markers"]):
        need(same(group[0],[False,False]) and group[1][1] is False and group[1][0] is group[2][0], "marker sequence")
    need(same(d["claims"],dict.fromkeys(["typechecked","linked","launched","quality","timing","model","migration"],False))
         and same(d["coverage"], dict(fixed=0,natural=0)) and d["decision"]=="syntax_only", "scope")
    return dict(swift="parse", cpp="syntax", compiler_exits=[0,0], authorized=False, fixed=0, natural=0)


REFUSED = [{"accepted":None,"cause":["swapins"],"child":None,"compiler":None,"cpu":[[96,98],[99,97],[99,97]],"delta":[44,0],"gpu":[0,0,0],"phase":"pre-submit","replay":0,"submitted":False,"supervisor":None,"wrapper":1}]
SURVEY = {"count":61,"delta":[0,0],"limit":208531,"page_bytes":16384,"peak_gpu":1,"stable_ns":300038505958,"wired_pages":[216786,216954]}
MARKERS = [[False,False],[False,False],[False,False]]
MODULES = [[False,False],[True,False],[True,False]]


if __name__=="__main__":
    print(json.dumps(audit(evidence()),sort_keys=True))

"""CPU render only. The external owner must verify the predecessor before composition."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHORT = ROOT / "Research/ShortAttentionGate"
REVIEW = ROOT / "Review"
PARENT = "275f3d37690021a8e83a577c3863a4d99f8a1887348337f42cdae044bc3e0618"
SUPERVISOR = "749a46a7ad62811c424fca39ba3cc5e4b5190dff55a0bdc7089b48864fc2fd6b"
KIT = "ced5147b57bf01ef23db89a271f52a7dfcd9b6629118e6bd0ee27fa5c26e2e64"
ORIGIN = "sourcem5fused/"
PUBLIC = {
    "stage.py":"41686a9d3a9af3e6d5583903b60c4c69863dd1d2b29f837750eea335c5666c09",
    "Probe.swift.in":"4576d1c38ecaee5727d6d842b93ea76a0b095a6d9f3ed8d1202ec1d63b2a0672",
    "build.sh.in":"86314e4ee2010cecbf95e898415ad862f82b2345ba8d82c32ddb5ba7eb17ba06",
    "check.py":"baa0863ef9e920cabb94d605fe365c36dcd933a96f5d9edcba26fef64d3b8b26",
}
SCRIPT = "scripts/first_read/"
BASE, MORE = SCRIPT+"M5Packed.swift", SCRIPT+"m5_more.py"
CONTROL = "Research/ProjectDeviceMatrix/probe.py"
PINS = {
    BASE:"85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367",
    MORE:"c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a",
    CONTROL:"8d3bb437b03b56b943034ffeefc602645aedf76e47449dc7bc95c90500cc0176",
    SCRIPT+"m5_extended.py":"20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    SCRIPT+"M5Unified.swift":"db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    "Research/ProjectPanelLocality/Panel.swift":"8a021a72fd74c9f0d98d24024ce36d8ec03a9ec4b35dd54fc248110def16318d",
}
SOURCE = "M5PackedSource.swift"
HEADER = "af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b"
WIDTH = "m == 2043 || m == 2044 || m == 2047 || m == 2048"
CASES = ((6144,2047),(2048,2048),(4096,2048))
BF = (5120,5120,5120,5120,17408,17408,17408,5120,5120)
FP = (5120,17408,17408,5120)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def read(path, expected):
    need(path.is_file() and path.resolve() == path, "source path")
    raw = path.read_bytes()
    need(digest(raw) == expected, "source drift "+path.name)
    return raw


def swap(text, old, new):
    need(text.count(old) == 1, "source anchor")
    return text.replace(old,new)


def specialize(text, totals):
    """The serial BF16 wrapper changes no Metal math. Float stores are separate calls."""
    name = "BandTotals" if totals else "BandPacked"
    width = "m == 511 || m == 512"
    if totals:
        width += " || m == 2047 || m == 2048"
    edits = [("enum M5Packed {", "enum "+name+" {"),
             ('name: "oscilla_m5_gate_"','name: "osc_band_'+name.lower()+'_"'),
             ("precondition("+WIDTH+')','precondition(mode == "naxlocal64" && ('+width+'))')]
    if totals:
        edits += [("qmm_t_nax_staged_impl<bfloat16_t, 64, 4, bfloat16_t,",
                   "qmm_t_nax_staged_impl<bfloat16_t, 64, 4, float,"),
                  ("outputDTypes: [.bfloat16]", "outputDTypes: [.float32]")]
    original = text
    for a,b in edits:
        text = swap(text,a,b)
    result = text
    for a,b in reversed(edits):
        text = swap(text,b,a)
    need(text == original, "inverse transform")
    return result.encode()


def probe(old, parent_id, chain):
    methods, body = chain.split("    // @RUN\n")
    setup = old[:old.index("        // Reject at the first 511-row")]
    band = old[old.index("                let first = band*512"):old.index("                let trace =")]
    main = old[old.index("    static func main()"):]
    setup = swap(setup, "import MLX\n","import MLX\nimport MLXLMCommon\n")
    setup = swap(setup, "    static func measure(_ start: Int) throws {",
                 methods+"    private static func measure(_ start: Int, _ weights: [Pack]) throws {")
    body = swap(body, "                // @BAND\n",band)
    main = swap(main,"OS_SHORT_ATTENTION_GATE","OS_SERIAL_BAND_GATE")
    main = swap(main, "            for start in [6144,2048,4096]",
                "            let weights = try fixture()\n            for start in [6144,2048,4096]")
    main = swap(main,"try measure(start)","try measure(start,weights)")
    return swap(setup+body+"\n"+main,parent_id,"@SOURCE@")


def render():
    """Compute the full source identity without obtaining the non-public generated header."""
    for name,pin in PUBLIC.items():
        read(SHORT/name,pin)
    parent = runpy.run_path(str(SHORT/"stage.py"))
    prior = parent["render"]()
    need(digest(prior["manifest.json"]) == PARENT,"attention stage")
    meta = json.loads(prior["manifest.json"])
    src = {k:read(REVIEW/k,pin) for k,pin in PINS.items()}
    control, = [ast.literal_eval(n.value) for n in ast.parse(src[CONTROL]).body
                if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="CONTROL"]
    wrapper = runpy.run_path(str(REVIEW/MORE))["kernel"](src[BASE].decode())
    need(digest(wrapper.encode()) == control["M5Packed.swift"] and control[SOURCE] == HEADER,
         "full-size control identity")
    modes, = re.findall(r'private static let short = "([^"]+)"',src[SCRIPT+"M5Unified.swift"].decode())
    need([modes.split(",")[j] for j in (4,0,1,2)]==["naxlocal64"]*4
         and b"return M5Packed.run(variant, x, weight, scales, offset)" in src[SCRIPT+"m5_extended.py"],
         "short route")
    files = {n:prior[n] for n in ("M5AttentionNext.swift","M5AttentionNextSource.swift",
                                  "ShortSources.swift")}
    files["M5Packed.swift"] = wrapper.encode()
    files["BandPacked.swift"] = specialize(wrapper,False)
    files["BandTotals.swift"] = specialize(wrapper,True)
    chain = (HERE/"Chain.swift.in").read_bytes()
    body = probe(prior["Probe.swift"].decode(),meta["source"],chain.decode())
    hashes = {SOURCE:HEADER, **{n:digest(raw) for n,raw in files.items()}}
    identity = digest(encode(dict(inputs=hashes,template=digest(body.encode()),parent=PARENT)))
    files["Probe.swift"] = swap(body,"@SOURCE@",identity).encode()
    hashes["Probe.swift"] = digest(files["Probe.swift"])
    # Preserve every compiler flag, object hash, include path and package argument.
    build = prior["build.sh"].decode()
    old = {n:h for n,h in meta["sources"].items() if n.endswith(".swift")}
    check = lambda d: "\n".join(h+"  "+n for n,h in sorted(d.items()))
    build = swap(build,check(old),check(hashes))
    build = swap(build,"ShortAudit.swift","M5PackedSource.swift M5Packed.swift BandPacked.swift BandTotals.swift")
    files["build.sh"] = build.encode()
    hashes["build.sh"] = digest(files["build.sh"])
    files["manifest.json"] = encode(dict(
        schema=1,source=identity,parent=PARENT,supervisor=SUPERVISOR,kit=KIT,
        origin="original-pbench",external={ORIGIN+SOURCE:HEADER},
        inputs=PINS,parent_files=PUBLIC,objects=meta["objects"],sources=hashes,
        local={name:digest((HERE/name).read_bytes()) for name in ("stage.py","Chain.swift.in","check.py")},
        starts=CASES,bands=[0,1,2,3],bf16=BF,fp32=FP,mode="naxlocal64",
        control="full MLX causal SDPA + unchanged M5Packed",candidate="four serial bands",
        timing=False,reader_allowed=False))
    return files


def is_pin(x):
    return type(x) is str and x != "0"*64 and re.fullmatch("[0-9a-f]{64}",x)


def approved(pin,terminal,outer,verify_short):
    """Caller supplies the trusted predecessor replay function, never a self-reported bool."""
    need(is_pin(pin) and is_pin(terminal) and pin != terminal and type(outer) is int
         and outer == 0 and callable(verify_short),"short predecessor")
    a = verify_short(pin,terminal,outer)
    need(type(a) is dict and not a.get("failures") and type(a.get("numerical")) is dict,"short failure")
    ok = dict(verified=True,spent=True,timing=False,reader_allowed=False,plan=pin,
              terminal=terminal,outer_code=0,phase="checked",exit_code=0,status=0,
              interrupt=False,reason=None)
    n = a["numerical"]
    fixed = dict(decision="synthetic_numerical_pass",failures=[],checked_events=32,expected_events=32,
                 output_bf16=31452160,fp32=92998656,stage=PARENT,
                 child_code=0,outer_code=0,timing=False,reader_allowed=False)
    need(all(k in a and encode(a[k])==encode(v) for k,v in ok.items())
         and is_pin(n.get("sha256")) and encode(n)==encode(dict(fixed,sha256=n["sha256"]))
         and type(a.get("samples")) is int and a["samples"]>0
         and type(a.get("sampled_peak")) is int and 0<a["sampled_peak"]<12<<30,
         "unverified short result")
    files = a.get("files")
    need(type(files) is dict and set(files)=={"events.private","stderr.private"}
         and files["stderr.private"]==dict(size=0,sha256=digest(b""))
         and type(files["events.private"]) is dict
         and files["events.private"].get("sha256")==n["sha256"]
         and type(files["events.private"].get("size")) is int
         and 0<files["events.private"]["size"]<=65536, "parent stream")


def compose(stage_pin, pin, terminal, outer, verify_short, read_pbench):
    """The owner binds the original pbench root and supplies checked copies by relative name."""
    files = render()
    need(digest(files["manifest.json"]) == stage_pin, "unregistered band stage")
    approved(pin,terminal,outer,verify_short)
    raw = read_pbench(ORIGIN+SOURCE)
    need(type(raw) is bytes and digest(raw) == HEADER,"missing or changed packed source")
    files[SOURCE] = raw
    need({n:digest(b) for n,b in files.items() if n!="manifest.json"}
         == json.loads(files["manifest.json"])["sources"],"composition")
    return files


if __name__ == "__main__":
    print(digest(render()["manifest.json"]))

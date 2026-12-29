"""Pure Swift transformation of an existing pinned source set. No CLI or writes."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
BASE = "c6c7341120658e833b8cf2dac891ab6aa7957f43c0eca895c44b8440f7c624e1"
DESIGN = "886f55be0dbf5d6f9fb43763e0e75af01957314712cabeaf71a66b2ca633d592"
PINS = {
    "ProjectMissTrial/Feedback.swift":"ecb2480fd257c9856d0b9fc737ea7a8268d0e4219f0830c811ba6026546f75d7",
    "ProjectActiveKV/stage.py":"3275f56aa4448b873abdd338f2ac11b0abfba39e74add1f5d9f1db19c06889a5",
    "ProjectActiveKV/ActiveKV.swift":"bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6"}
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
SESSION,READER,CLI = KIT+"Oscilla.swift",KIT+"PromptReader.swift","Apps/BaselineBench/Sources/oscilla/Command.swift"


def digest(data):
    return sha256(data).hexdigest()


def encode(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def require(ok,label):
    if not ok:
        raise ValueError(label)


def once(s,a,b):
    require(s.count(a)==1,"Swift anchor changed")
    return s.replace(a,b)


def sources():
    for name,h in PINS.items():
        p = HERE.parent/name
        require(p.resolve()==p and digest(p.read_bytes())==h,"helper drift")
    return runpy.run_path(str(HERE.parent/"ProjectActiveKV/stage.py"))


def reader(s,active,old):
    # The parent keeps the same limit-two osc_generate call and osc_reusable check.
    changes = (HERE/"Feedback.swift").read_text()
    audit = (HERE.parent/"ProjectActiveKV/ActiveKV.swift").read_text()
    s = once(s,old,changes+"\n"+audit)
    a = "final class PromptReader {"
    s = once(s,a,a+active["HEADER"])
    # Exactly the archived compact station bytes, without a trailing newline.
    before = once(active["BEFORE"],"        encoded.append(10)\n","").replace("@PROFILE@","k32")
    a = "        checkedHistory = try withExtendedLifetime((tensors, sink))"
    s = once(s,a,once(before,"var encoded","let encoded")+a)
    a = "            }, record: sink.push)\n        }\n"
    return "import CryptoKit\n"+once(s,a,a+active["AFTER"])


def session(s):
    a = "    package var kvAllocatedBytes: Int"
    s = once(s,a,"    package var freshKVAudit: [String: Any]? { reader.freshKVAudit }\n"+a)
    return once(s,"observed.count == teacher.count + 1, echoed == teacher",
                "observed.count == 64, echoed.count == 63, cursors.count == 63,\n"
                "              Array(echoed[42..<(42 + teacher.count)]) == teacher")


def cli(s,allowed):
    a = s[s.index("    static let prompts:"):s.index("    static let metadata:")]
    prompts = "".join(f'        "{h}": 32704,\n' for h in allowed)
    histories = "".join(f'        "{h}": {json.dumps(values)},\n' for h,values in allowed.items())
    s = once(s,a,"    static let prompts: [String: Int] = [\n"+prompts+"    ]\n"
                 "    static let histories: [String: [String]] = [\n"+histories+"    ]\n")
    for old,new in (
        ('guard env["OS_CORE_QUEUE"]','guard env["OS_REQUIRE_POWER"] == "1", env["OS_CORE_QUEUE"]'),
        ("--matched-history","--feedback-window"),
        ("offline matched-history","offline feedback"),
        ("histories[sha256(data)] == teacherSHA","histories[sha256(data)]?.contains(teacherSHA) == true"),
        ("guard sha256(encoded) == teacherSHA, result.cursors.count == teacher.count",
         """guard result.echoed.count == 63, result.cursors == Array(32705...32767),
              let proof = session.freshKVAudit, proof["prompt_sha256"] as? String == sha256(data),
              proof["profile"] as? String == "k32" """.rstrip()),
        ('"mode": "matched"','"mode": "feedback"'),
        ('"native_calls": teacher.count','"native_calls": 63, "width": teacher.count'),
        ('Data("MATCHED ".utf8)','Data("FEEDBACK ".utf8)'),
        ('"kind": "conditional_next_id"','"kind": "conditional_feedback", "consumed": result.echoed, "active_kv": proof')):
        s = once(s,old,new)
    return s


def compose(files,raw,design,matched):
    require(digest(raw)==BASE and digest(encode(design))==DESIGN,"source or design changed")
    record = json.loads(raw)
    hashes = lambda x:{k:digest(v) for k,v in x.items()}
    require(hashes(files)==record["output"] and record["profile"]=="k32","unbound sources")
    active = sources()
    old = matched["read"](matched["HERE"]/"Matched.swift",matched["SWIFT"]).decode()
    allowed = {}
    for j in design["jobs"]:
        allowed.setdefault(j["prompt_sha256"],[]).append(j["donor_sha256"] or digest(encode([])))
    updated = dict(files)
    updated[READER] = reader(files[READER].decode(),active,old).encode()
    updated[SESSION] = session(files[SESSION].decode()).encode()
    updated[CLI] = cli(files[CLI].decode(),allowed).encode()
    require({k for k in files if files[k]!=updated[k]}=={READER,SESSION,CLI},"unexpected source change")
    del record["teacher_sha256"]
    record.update(output=hashes(updated),prompts={k:v["prompt_sha256"] for k,v in design["refs"].items()},
                  feedback_parent=BASE,design=DESIGN,allowed=allowed,mode="conditional_feedback",
                  audit_format="oscilla-kv-v1",start=42,steps=63)
    record["generator"].update(PINS)
    record["generator"]["ProjectMissTrial/overlay.py"] = digest(Path(__file__).read_bytes())
    return updated,encode(record)

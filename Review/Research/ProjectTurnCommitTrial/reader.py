"""Disposable two-turn reader. Importing and rendering public files are CPU only."""
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WINDOW = HERE.parent/"ProjectTurnCommit/window.py"
WINDOW_PIN = "4daa10ffa8b4bf26525a1b5c52845f74494218f44cb344bedb7aa76d600bd4cd"
STAGE = "3d81e3f5c9e77c47001a0ebe508d98d602b9c0a616ff4634111c6b9bb96933d3"
NATIVE = ["Checkpoint.mm","Engine.cpp","ProjectBudget.cpp","ProjectPrefix.cpp","Metal/MetalBackend.mm"]
OBJECTS = [Path(k).name+".o" for k in NATIVE]
EXE = "turn-probe"
TARGET = ["-target","arm64-apple-macos14.0"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return sha256(b).hexdigest()


def ordinary(p):
    return p.is_file() and not p.is_symlink() and p.resolve()==p


check(ordinary(WINDOW) and sha(WINDOW.read_bytes())==WINDOW_PIN, "window code drift")
W = runpy.run_path(str(WINDOW))
S = W["original"]()
digest, compact, once = S["digest"], S["compact"], S["once"]
P,_ = W["parent"]()
_,REFERENCE,HOST = P["archives"]()
C,POWER = P["C"],P["P"]
LINKS = {name:S["LIB"]/name for name in S["BUNDLES"]}
for name in ("yyjson","_NumericsShims"):
    src=S["HEADERS"][name]
    LINKS["headers/"+src.name]=src
RELEASE = [k+".o" for k in S["OBJECTS"] if k!="OscillaEngine"]


def compose(native):
    """Retain the ordinary paths and add one separately flagged audit-only challenge."""
    files = W["compose"](native)
    h,c = W["HEADER"],W["ENGINE"]
    files[h] = once(files[h].decode(), "uint32_t requested, eligible, initial,",
                   "uint32_t requested, eligible, challenge, initial,").encode()
    files[c] = once(files[c].decode(),
        "        const bool narrow = m->issue.eligible && m->issue.requested;",
        '''        auto enabled = [](const char *name) {
            const char *value = std::getenv(name);
            return value && std::strcmp(value, "1") == 0;
        };
        m->issue.challenge = enabled("OS_TURN_PARENT_CHECK") && enabled("OS_TURN_AUDIT") &&
            m->issue.requested && !project && !packed && c.layers == 40 && c.hidden == 5120 &&
            c.kv_heads == 8 && c.vocab == 151936 && count == 16384 && limit == 64 &&
            capacity == 17664 && m->prefix.empty();
        const bool narrow = (m->issue.eligible && m->issue.requested) || m->issue.challenge;''').encode()
    files["PromptReader.swift"] = once(files["PromptReader.swift"].decode(),
        '["requested": issue.requested,','["challenge": issue.challenge, "requested": issue.requested,').encode()
    # Retain the exact borrowed views and owning tensors until the post-return check.
    # No captured reader or pointer escapes the serial process.
    reader=once(files["PromptReader.swift"].decode(),"    var window: [String: Any] = [:]",
                "    var window: [String: Any] = [:]\n    var readPost: (() throws -> [String])?")
    start=reader.index('        var state = ""')
    finish=reader.index('        probe.window = ',start)
    reader=once(reader,reader[start:finish],'''        if reused > 0 {
            let pitch = capacity
            probe.readPost = {
                try activeDigests(tensors, buffers, pitch, [reused, active])
            }
        }
        var state = ""
        if probe.audit {
            state = try activeDigests(tensors, buffers, capacity, [active])[0]
        }
''')
    # Reborrow through each MLX owner at the original address for both audits.
    files["PromptReader.swift"]=(reader+'''
private func activeDigests(_ owners: [MLXArray], _ buffers: [OscBuffer],
                           _ pitch: Int, _ rows: [Int]) throws -> [String] {
    guard pitch == 17664, owners.count == 80, buffers.count == 80,
          rows.allSatisfy({ $0 > 0 && $0 <= pitch }) else {
        throw EngineError("Invalid active bounds")
    }
    var seen: [Range<UInt>] = []
    var hashes = rows.map { _ in SHA256() }
    for (i, owner) in owners.enumerated() {
        let view = owner.asData(access: .noCopy)
        try view.data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            guard let src = bytes.baseAddress, let p = buffers[i].data,
                  owner.dtype == .bfloat16, view.shape == [1,8,pitch,128],
                  Array(view.strides.suffix(3)) == [pitch * 128,128,1],
                  UnsafeRawPointer(p) == src, bytes.count == pitch * 8 * 256,
                  bytes.count == buffers[i].bytes else {
                throw EngineError("Changed active storage")
            }
            let lo = UInt(bitPattern: src)
            let (hi, overflow) = lo.addingReportingOverflow(UInt(bytes.count))
            guard !overflow, !seen.contains(where: { $0.overlaps(lo..<hi) }) else {
                throw EngineError("Overlapping active storage")
            }
            seen.append(lo..<hi)
            for head in 0..<8 {
                let start = head * pitch * 256
                for j in rows.indices {
                    let end = start + rows[j] * 256
                    hashes[j].update(bufferPointer: UnsafeRawBufferPointer(rebasing: bytes[start..<end]))
                }
            }
        }
    }
    return hashes.map { $0.finalize().map { String(format: "%02x", $0) }.joined() }
}
''').encode()
    files["Command.swift"] = once(files["Command.swift"].decode(),
        'guard ["0","1"].contains(env["OS_TURN_WINDOW"] ?? ""),',
        '''guard ["0","1"].contains(env["OS_TURN_PARENT_CHECK"] ?? ""),
              (env["OS_TURN_PARENT_CHECK"] == "0" ||
               (env["OS_TURN_AUDIT"] == "1" && env["OS_TURN_WINDOW"] == "1")),
              ["0","1"].contains(env["OS_TURN_WINDOW"] ?? ""),''').encode()
    cmd=once(files["Command.swift"].decode(),"import Foundation","import Foundation\nimport Darwin")
    cmd=once(cmd,"            var firstStart: UInt64 = 0","""            var firstStart: UInt64 = 0
            var firstMono: UInt64 = 0""")
    cmd=once(cmd,"                if firstStart == 0 { firstStart = start }",
             """                if firstStart == 0 {
                    firstStart = start
                    firstMono = clock_gettime_nsec_np(CLOCK_MONOTONIC)
                }""")
    files["Command.swift"]=once(cmd,
        "                let memory = ProcessMemorySnapshot.take()",'''                if let readPost = session.probe.readPost {
                    let begin = DispatchTime.now().uptimeNanoseconds - start
                    let roots = try readPost()
                    session.probe.readPost = nil
                    receipt["post_roots"] = roots
                    receipt["post_begin_ns"] = begin
                    receipt["post_end_ns"] = DispatchTime.now().uptimeNanoseconds - start
                    receipt["entry_mono_ns"] = firstMono
                    receipt["post_mono_ns"] = clock_gettime_nsec_np(CLOCK_MONOTONIC)
                }
                let memory = ProcessMemorySnapshot.take()''').encode()
    files["headers/module.modulemap"]=b'''module OscillaEngine {header "../src/include/OscillaEngine.h" export *}
module yyjson {header "yyjson.h" export *}
module _NumericsShims {header "_NumericsShims.h" export *}
'''
    return files


def stage(native):
    files=compose(native)
    check(W["inventory"](files)==STAGE,"unregistered trial sources")
    return files


def release():
    # Same Release objects, vendor headers, Swift modules and bundles as follow16-01.
    check(sha(compact(S["inventory"]()))==S["INPUTS_PIN"],"original Release inputs changed")
    for k,h in (("STOCK","STOCK_PIN"),("FIXTURE","FIXTURE_PIN")):
        check(ordinary(S[k]) and digest(S[k])==S[h],"stock command or input changed")
    return stage(S["NATIVE"])


def validate(receipt):
    check(type(receipt) is dict and set(receipt)=={"stage","inputs","objects","binary"}
          and receipt["stage"]==STAGE and receipt["inputs"]==S["INPUTS_PIN"]
          and type(receipt["objects"]) is dict and set(receipt["objects"])==set(OBJECTS),
          "different build")
    values=[receipt["binary"],*receipt["objects"].values()]
    check(all(type(x) is str and re.fullmatch(r"[a-f0-9]{64}",x) and x!="0"*64 for x in values)
          and S["STOCK_PIN"] not in values and len(set(values))==len(values),"invalid build identities")
    return receipt


def identity(slot):
    files=release()
    expected=set(files)|set(LINKS)|{EXE}|{"objects/"+o for o in OBJECTS}
    actual={str(p.relative_to(slot)) for p in slot.rglob("*") if p.is_symlink() or not p.is_dir()}
    check(expected==actual and slot.resolve()==slot,"unexpected slot inventory")
    for k,b in files.items():
        check(ordinary(slot/k) and (slot/k).read_bytes()==b,"staged file changed")
    for k,p in LINKS.items():
        dst=slot/k
        check(dst.is_symlink() and dst.parent.resolve()==dst.parent and
              dst.resolve(strict=True)==p.resolve(strict=True),"wrong link")
    check(all(ordinary(slot/"objects"/k) for k in OBJECTS) and ordinary(slot/EXE)
          and os.access(slot/EXE,os.X_OK),"missing output")
    return validate(dict(stage=STAGE,inputs=S["INPUTS_PIN"],binary=digest(slot/EXE),
                         objects={k:digest(slot/"objects"/k) for k in OBJECTS}))


def build(slot):
    """Coordinator only. Caller owns lock and fresh slot. No writes to the parent."""
    P["locked"](HOST)
    files=release()
    slot.mkdir(mode=0o700)
    for k,b in files.items():
        dst=slot/k
        dst.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with dst.open("xb") as out:
            out.write(b)
    for k,p in LINKS.items():
        (slot/k).symlink_to(p)
    (slot/"objects").mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=slot) as cache:
        env={k:v for k,v in os.environ.items() if k in ("HOME","PATH","LANG","DEVELOPER_DIR")}
        env.update(TMPDIR=cache,CLANG_MODULE_CACHE_PATH=cache)
        def compile_one(command,seconds):
            P["locked"](HOST)
            subprocess.run(command,stdin=subprocess.DEVNULL,env=env,cwd=slot,check=True,timeout=seconds)
        for name,obj in zip(NATIVE,OBJECTS):
            arc=["-fobjc-arc","-fblocks"] if name.endswith(".mm") else []
            compile_one(["/usr/bin/clang++",*TARGET,"-std=c++17","-DNDEBUG","-O3","-fvisibility=hidden",
                         *arc,"-I",slot/"src/include","-c",slot/"src"/name,"-o",slot/"objects"/obj],120)
        compile_one(["/usr/bin/swiftc",*TARGET,"-parse-as-library","-swift-version","5","-O",
                     "-whole-module-optimization","-package-name","BaselineBench","-module-name","FollowProbe",
                     "-module-cache-path",cache,"-I",slot/"headers","-I",S["LIB"],"-Xcc","-I"+str(S["CMLX"]),
                     *(slot/k for k in files if k.endswith(".swift")),
                     *(slot/"objects"/o for o in OBJECTS),*(S["LIB"]/o for o in RELEASE),
                     "-Xlinker","-dead_strip","-Xlinker","-rpath","-Xlinker","/usr/lib/swift","-lc++",
                     "-framework","Foundation","-framework","Metal","-framework","Accelerate","-o",slot/EXE],180)
    P["locked"](HOST)
    return identity(slot)

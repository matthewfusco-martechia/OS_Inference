"""One optional, source-only 16K follow-up worker. No build or launch API."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true_batch_0"
STAGE = "2a0d0c8de3933e4b10935cc4d5363859e5ded5efb55fc68a985f03a7794d8542"
PINS = {
    "ProjectFollowUpSubmission/bound.py":"0acb60f6482d6794f9cf65c5b8be96e8b61e56fab0decac401cee24712a432dd",
    "ProjectFollowUpSubmission/report.json":"6ce6bdfb7002bf10f7121fadea278cdd5ee1ae406830dade6068a43943a9a9a9",
    "ProjectTurnCommitTrial/review.py":"40dedee1017f914b21ac26d25903f8d2f63ace65f293d7026e6b7652682d604e",
    "ProjectTurnCommitTrial/pilot.py":"e41aa983206a0f4861ebad40b5f2d509405a55a404747bc84b52bc5a99ef9be1",
    "ProjectFirstTurnReady/Builder.inc":"aa4eae4e747635ddb04282b4b7691c838775b82f7dc73b3a46e0e4476fffba85",
    "ProjectFirstTurnReady/Ready.h":"1ffd6fce6fa0b306f50932c4b1e3a4ae060c50b4527cca3937f0b8691bcfe045",
}
VENDOR = {
    "quantized.cpp":"947e92b5d51134f329698b2497a8315b135a0012994af385ef296adb962b5850",
    "device.h":"74f52636ec2c3639f88e3261cf70ad76390780aa97b34842b43e8d415dba47ff",
    "jit_kernels.cpp":"ca1bb384d25625fb73e25e5e0782df13a3e5de7177f603b09843b8cdb502b9c9",
}
REQUESTS = [[0]*7,[4138,0,0,0,2200,312,281],[446,200,200,81,0,40,0]]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(b):
    return sha256(b).hexdigest()


def load(name):
    p=HERE.parent/name
    require(p.is_file() and p.resolve()==p,"noncanonical source")
    data=p.read_bytes()
    require(sha(data)==PINS[name],"changed source")
    return data


for name in PINS:
    load(name)
A=runpy.run_path(str(HERE.parent/"ProjectTurnCommitTrial/review.py"))
B=runpy.run_path(str(HERE.parent/"ProjectFollowUpSubmission/bound.py"))
T=B["P"]["T"]
R=A["R"]
S=T.S
once=T.once
QUANT=T.DEVICE.replace("device.cpp","quantized.cpp")


def context():
    """Consume only public records. Preserve the missing GPU verdict."""
    evidence=B["replay"]()
    require(evidence==json.loads(load("ProjectFollowUpSubmission/report.json")) and
            evidence["original_threshold_crossed"] is None and not evidence["priming_eligible"],
            "different parent")
    result=[]
    rows=list(map(json.loads,B["checked"](B["PUBLISHED"]/"data/rows.jsonl",B["SEAL"]).splitlines()))
    for row,name in zip(rows[::2],("first","last")):
        observed=evidence[name]
        t=row["result"]
        end=t["phase"]["elapsed_ns"]["native_return"]
        visible=round(t["first_text_s"]*10**9)
        require(row["trace"]["requests"]==REQUESTS and 0<visible<end,"different callback or geometry")
        result.append(dict(after_visible_native_ns=end-visible,
                           until_follow_ns=row["trace"]["between_ns"]-visible,
                           direct_nax32_ns=observed["direct_by_family_ns"]["qmm32"],
                           follow_visible_ns=observed["visible_ns"]))
    return dict(parent=B["PIN"],evidence=B["SEAL"],diagnostics=result,
                stock_visible_ns=evidence["stock_visible_ns"],missing_ns=evidence["original_gap_ns"],
                gpu_overlap_ns=None,original_threshold_crossed=None,priming_eligible=False,
                dispatch=False,release=False,fresh_credit=False)


def options(enabled,audit):
    require(type(enabled) is type(audit) is bool,"explicit flags only")
    return dict(OS_FIRST_READY=str(int(enabled)),OS_TURN_WINDOW="0",OS_TURN_PARENT_CHECK="0",
                OS_TURN_AUDIT=str(int(audit)),OS_FOLLOW_PHASE="1")


def host(files):
    files=T.bridge(dict(files))
    files["headers/TraceAPI.h"]+=b"""
void osc_first_entry(void);
void osc_first_offer(int enable);
int osc_first_join(void);
void osc_first_close(void);
const char* osc_first_report(void);
"""
    cmd=files["Command.swift"].decode()
    def add(before,after):
        nonlocal cmd
        cmd=once(cmd,before,before+after)
    add("static func main() async {","\n        osc_first_entry()")
    add("let env = ProcessInfo.processInfo.environment",'''
        guard let ready = env["OS_FIRST_READY"], ["0","1"].contains(ready),
              env["OS_TURN_WINDOW"] == "0", env["OS_TURN_PARENT_CHECK"] == "0",
              env["OS_FOLLOW_PRIME"] == nil else { throw Usage("Unexpected ready profile") }
        defer { osc_first_close() }''')
    add("let ids = try JSONDecoder().decode([UInt32].self, from: data)",'''
            guard ids.count == 16384, kvBits == 16, limit == 64, stopAtEOS, follow != nil
            else { throw Usage("Unsupported conversation") }''')
    # The join MUST follow turn two's clock start and precede its template and MLX call.
    cmd=once(cmd,"                osc_follow_turn(start)",'''                let firstTurn = firstStart == 0
                try Task.checkCancellation()
                if !firstTurn {
                    guard osc_first_join() == 1 else { throw Usage("No retained pipeline") }
                    try Task.checkCancellation()
                }
                osc_follow_turn(start)''')
    add("                        visible = elapsed()",'''
                        if firstTurn && !Task.isCancelled {
                            osc_first_offer(ready == "1" ? 1 : 0)
                        }''')
    cmd=once(cmd,"guard let trace = osc_follow_report(),",'''try Task.checkCancellation()
            guard let readyTrace = osc_first_report(), let trace = osc_follow_report(),''')
    add('fields["metal"] = try JSONSerialization.jsonObject(with: Data(String(cString: trace).utf8))','''
            fields["ready"] = try JSONSerialization.jsonObject(with: Data(String(cString: readyTrace).utf8))''')
    files["Command.swift"]=cmd.encode()
    return files


def cmlx(files):
    for name,h in VENDOR.items():
        require(sha(files[T.DEVICE.replace("device.cpp",name)])==h,"vendor source drift")
    inject=lambda n:once(load("ProjectFirstTurnReady/"+n).decode(),"@KEY@",KEY)
    code=files[T.DEVICE].decode()
    point='extern "C" void osc_follow_turn(uint64_t start) {'
    code=once(code,point,inject("Ready.h")+"\n"+point)
    code=once(code,"starts[i] = start;",'''starts[i] = start;
  if (i == 0) osc_first::cpu[1] = osc_first::usage();''')
    code=once(code,"osc_follow::request(kname);",'''osc_follow::request(kname);
  osc_first::request(kname);''')
    code=once(code,"return kernel_it->second.get();",'''osc_first::hit(kname, kernel_it->second.get());
        return kernel_it->second.get();''')
    code=once(code,"buffer_->commit();",'''if (osc_first::isolated.load()) ++osc_first::stray;
  buffer_->commit();''')
    # clear_library acquires only library_mtx_ before erasing library_kernels_.
    # This private diagnostic allows no erasure, even from another thread.
    clear="void Device::clear_library(const std::string& name) {"
    code=once(code,clear,clear+"\n  _exit(79);")
    return dict(files,**{T.DEVICE:code.encode(),QUANT:files[QUANT]+b"\n"+inject("Builder.inc").encode()})


def sources():
    """Dry source assembly in memory. No readers, build products, or model files."""
    parent=context()
    original=S.render({k:(S.BENCH/"Sources"/k).read_bytes() for k in S.SOURCE})
    _,vendor,base=T.rendered(original)
    native=R["stage"](S.NATIVE)
    swift,metal=host(native),cmlx(vendor)
    # Namespace each root to prevent a path collision in the digest.
    tree=T.tree({**swift,**{"package/"+k:v for k,v in metal.items()}})
    require(tree==STAGE,"unregistered source "+tree)
    return swift,metal,dict(source=tree,swift_native_files=len(swift),package_files=len(metal),
        compiler_overlay=base,original=T.SOURCE,native=R["STAGE"],release_inputs=S.INPUTS_PIN,
        parent=parent,key_sha256=sha(KEY.encode()),launch=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",action="store_true",help="also require the pinned local public sources")
    args=p.parse_args()
    print(json.dumps(sources()[2] if args.source else context(),sort_keys=True,indent=2))

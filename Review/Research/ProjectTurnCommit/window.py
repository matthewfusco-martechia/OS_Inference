"""Follow-up completion experiment. Render public source in memory only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLLOW = HERE.parent/"ProjectFollowUpReview"
BASE = "de95e4a892a7806b62c144ca9e8360a0ec5f797d0295a2f5c5c2cf69f9fbb36c"
CORE = "87fe782de7ac3beb452e5dcfcedd46b3d8d97760041b9bdad1b69f8a10dab466"
CORE_PATH = "Sources/OscillaEngine/"
ENGINE = "src/Engine.cpp"
HEADER = "src/include/OscillaEngine.h"
PLAN = "3a4ab57ba73c07bee8b42f0d622c103ad336eb796a76e31001b774aa68fe30a1"
DATA = "6aa8a9ea376b68d7bec417651f69c044cf74dde1af83fc4b5b44803ac407768f"
STAGE = "c30f35d692af3a9a0bbf85e57935107156f8cf5236daa2349d12c0e86b16f39c"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return sha256(b).hexdigest()


def checked(p, expected=None):
    require(not p.is_symlink() and p.is_file(), "expected regular file")
    b = p.read_bytes()
    require(expected is None or digest(b)==expected, "source or archive changed")
    return b


def compact(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def original():
    checked(FOLLOW/"stage.py", BASE)
    return runpy.run_path(str(FOLLOW/"stage.py"))


def inventory(files):
    return digest(compact({k:digest(b) for k,b in files.items()}))


def overlay(core, swift):
    """Input keys are native-root-relative for core and session source-relative for Swift."""
    require(inventory(core)==CORE, "native tree drift")
    source = original()
    once = source["once"]
    files = source["render"](swift)
    files.update({"src/"+k[len(CORE_PATH):]:v for k,v in core.items()})
    # Query actual submissions, waits and published prefix after the successful drain.
    files[HEADER] = once(files[HEADER].decode(), "typedef struct OscModel OscModel;", """
typedef struct OscModel OscModel;
typedef struct {
    uint32_t requested, eligible, initial, submitted, waited, active;
} OscTurnIssue;
OscTurnIssue osc_turn_issue(const OscModel *m);
""").encode()
    cpp = once(files[ENGINE].decode(), '#include "Backend.hpp"', '''#include "Backend.hpp"
#include <cstdlib>
#if defined(OS_PROJECT_COMBINED) || defined(OS_PROJECT_DYNAMIC)
#error Not a project lane
#endif''')
    cpp = once(cpp,"    Checkpoint weights;", "    OscTurnIssue issue{};\n    Checkpoint weights;")
    cpp = once(cpp,"static thread_local std::string error;", """static thread_local std::string error;
OscTurnIssue osc_turn_issue(const OscModel *m) { return m->issue; }""")
    cpp = once(cpp,"        if (!project) m->prefix.assign(prompt, prompt + count);","""        const char *opt = std::getenv("OS_TURN_WINDOW");
        m->issue = {};
        m->issue.requested = opt && std::strcmp(opt, "1") == 0;
        m->issue.eligible = !project && !packed && c.layers == 40 && c.hidden == 5120 &&
            c.kv_heads == 8 && c.vocab == 151936 && count == 16414 && limit == 64 &&
            capacity == 17664 && m->prefix.size() == 16388 &&
            osc_reusable(m, prompt, count) == 16388;
        const bool narrow = m->issue.eligible && m->issue.requested;
        if (!project) m->prefix.assign(prompt, prompt + count);""")
    cpp = once(cpp,"while (queued < limit - 1 && queued < i + 2) {",
               "while (queued < limit - 1 && queued < i + (narrow && i == 0 ? 1u : 2u)) {")
    cpp = once(cpp,"            uint32_t token = gpu.wait(i);","""            if (i == 0) m->issue.initial = queued;
            uint32_t token = gpu.wait(i);
            ++m->issue.waited;""")
    cpp = once(cpp,"        gpu.finish();\n        return true;","""        gpu.finish();
        m->issue.submitted = queued;
        m->issue.active = uint32_t(m->prefix.size());
        return true;""")
    files[ENGINE] = cpp.encode()

    osc = once(files["Oscilla.swift"].decode(),"        let sink = TokenSink { token in","""        let clock = reader.probe
        clock.stop = 0
        clock.stopID = 0
        let sink = TokenSink { token in""")
    osc = once(osc,"if !fixed && (token == 151645 || token == 151643) { return false }",
               """if !fixed && (token == 151645 || token == 151643) {
                clock.stop = DispatchTime.now().uptimeNanoseconds
                clock.stopID = token
                return false
            }""")
    files["Oscilla.swift"]=osc.encode()

    reader = once(files["PromptReader.swift"].decode(),"import Foundation","import Foundation\nimport CryptoKit")
    reader = once(reader,"final class FollowClock {","""final class FollowClock {
    var stop: UInt64 = 0
    var stopID: UInt32 = 0
    var window: [String: Any] = [:]
    let audit = ProcessInfo.processInfo.environment["OS_TURN_AUDIT"] == "1"
""")
    reader = once(reader,"        guard ok else { throw EngineError() }","""        guard ok else { throw EngineError() }
        let issue = osc_turn_issue(native)
        let active = Int(issue.active)
        guard probe.stop != 0, probe.stop <= probe.native_return, kvBits == 16,
              (prompt.count == 16384 && reused == 0 && active == 16388 ||
               prompt.count == 16414 && reused == 16388 && active == 16415),
              active == prompt.count + Int(issue.waited),
              buffers.count == 80, capacity == 17664 else {
            throw EngineError("Unregistered completion")
        }
        var state = ""
        if probe.audit {
            state = try withExtendedLifetime(tensors) {
                var hash = SHA256()
                for buffer in buffers {
                    guard let p = buffer.data, buffer.bytes == capacity * 8 * 256 else {
                        throw EngineError("Unverified BF16 buffer")
                    }
                    for h in 0..<8 {
                        let plane = UnsafeRawBufferPointer(start: p.advanced(by: h * capacity * 256),
                                                           count: active * 256)
                        hash.update(bufferPointer: plane)
                    }
                }
                return hash.finalize().map { String(format: "%02x", $0) }.joined()
            }
        }
        probe.window = ["requested": issue.requested, "eligible": issue.eligible, "initial": issue.initial,
                        "submitted": issue.submitted, "waited": issue.waited, "active": issue.active,
                        "stop_id": probe.stopID, "active_sha256": state]
""")
    files["PromptReader.swift"]=reader.encode()
    cmd = once(files["Command.swift"].decode(),"import Foundation","import Foundation\nimport CryptoKit")
    cmd = once(cmd,'guard env["OS_FOLLOW_PHASE"] == "1",','''guard ["0","1"].contains(env["OS_TURN_WINDOW"] ?? ""),
              ["0","1"].contains(env["OS_TURN_AUDIT"] ?? ""),
              env["OS_FOLLOW_PHASE"] == "1",''')
    cmd = once(cmd, "let ids = try JSONDecoder()", '''guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() ==
                  "''' + source["FIXTURE_PIN"] + '''" else { throw Usage("Unregistered input") }
            let ids = try JSONDecoder()''')
    cmd = once(cmd,"            func runTurn(", "            var firstStart: UInt64 = 0\n            func runTurn(")
    cmd = once(cmd,"                func elapsed()", "                if firstStart == 0 { firstStart = start }\n                func elapsed()")
    cmd = once(cmd,"                let memory = ProcessMemorySnapshot.take()", """                let returned = DispatchTime.now().uptimeNanoseconds - start
                var receipt = session.probe.window
                receipt["start_offset_ns"] = start - firstStart
                receipt["stop_ns"] = session.probe.stop - start
                receipt["api_return_ns"] = returned
                let memory = ProcessMemorySnapshot.take()""")
    files["Command.swift"] = once(cmd,'"phase": session.probe.read(start)',
                                  '"window": receipt, "phase": session.probe.read(start)').encode()
    return files


def sources(native):
    source = original()
    base = Path(native)
    core = {str(p.relative_to(base)):checked(p) for p in (base/CORE_PATH).rglob("*") if p.is_file()}
    swift = {k:checked(base/"Apps/BaselineBench/Sources"/k,h) for k,h in source["SOURCE"].items()}
    return core,swift


def compose(native):
    files = overlay(*sources(native))
    require(inventory(files)==STAGE,"unregistered overlay")
    return files


def parent():
    for file,pin in [("stage.py",BASE),
                     ("probe.py","7a0a2fc7271729ff7c56cfb27760fb7694577e75e704904ec6109142c104aa3b"),
                     ("replay.py","1184a6b2fbc2f330d3b365a5587fbf42d746ca02111650a1b628219a389aa8a4")]:
        checked(FOLLOW/file,pin)
    helper = runpy.run_path(str(FOLLOW/"replay.py"))
    folder = ROOT/"docs/prefill/project-cycle2/evidence/follow16-01"
    result = helper["replay"](folder/"data",PLAN,DATA)
    require(result == json.loads(checked(folder/"verified.json",
            "bc171b936aa272963da27876f07d26a537dc12a0dcf460465edd8f54d4b46a91")), "wrong parent")
    return helper["P"], folder


def archived():
    _,folder = parent()
    table=[]
    for row in map(json.loads,(folder/"data/rows.jsonl").read_bytes().splitlines()):
        turn = row["result"]["warm"]
        first = round(turn["first_text_s"]*1e9)
        end = turn.get("phase",{}).get("elapsed_ns",{}).get("native_return")
        require(turn["token_ids"]==[15221] and turn["reused_tokens"]==16388,"answer or prefix")
        table.append(dict(index=row["index"],arm=row["arm"],visible_correct_ns=first,
                          stop_ns=None,native_return_ns=end,api_return_ns=None,
                          post_visible_ns=end-first if end else None))
    return dict(archived=table,original_gate_pass=False,measured_saving_ns=None)


def paths(narrow, limit, keep):
    """Toy ring. Unique position numbers stand in for predictions including the stop.

    keep is the number of accepted IDs, not counting the natural stop. keep==limit
    models a forced or length-capped request. Never supplied to the issue decision.
    """
    require(type(narrow) is bool and type(keep) is type(limit) is int and
            0 <= keep <= limit <= 64 and limit > 0, "bad toy request")
    committed,callbacks,consumed,waiting = [],[0],[],[]
    # Include the initial MLX token in callbacks. Commands only follow a true callback.
    if keep > 0:
        for i in range(limit-1):
            window = 1 if narrow and i==0 else 2
            while len(committed) < min(i+window, limit-1):
                step = len(committed)
                require(step%3 not in waiting and (step+1)%3 not in waiting,"ring alias")
                committed.append(step)
                waiting.append(step%3)
            require(waiting.pop(0)==i%3,"wait order")
            callbacks.append(i+1)
            consumed.append(i)
            if i+1==keep:
                break
    return dict(callbacks=callbacks,active_rows=consumed,physical_writes=committed,
                drained=len(waiting))


def inspect_turn(issue, *, warm, requested, audit, visible_ns, native_ns):
    """Check a disposable command's additional receipt after ordinary answer verification."""
    import re
    require(all(type(v) is bool for v in (warm,requested,audit)), "mode")
    deferred = warm and requested
    check = dict(requested=int(requested),eligible=int(warm),initial=1 if deferred else 2,
                 submitted=(1 if deferred else 2) if warm else 5,waited=1 if warm else 4,
                 active=16415 if warm else 16388)
    more = {"active_sha256","stop_id","start_offset_ns","stop_ns","api_return_ns"}
    require(type(issue) is dict and set(issue)==set(check)|more and
            all(type(issue[k]) is int and issue[k]==v for k,v in check.items()), "issue count")
    offset,stop,returned=issue["start_offset_ns"],issue["stop_ns"],issue["api_return_ns"]
    require(type(offset) is int and (offset>0 if warm else offset==0)
            and type(returned) is int and offset+returned<=120_000_000_000,"session duration")
    require(type(issue["stop_id"]) is int and issue["stop_id"] in (151643,151645)
            and all(type(v) is int for v in (visible_ns,stop,native_ns,returned))
            and 0 < visible_ns <= stop <= native_ns <= returned <= 120_000_000_000,"stop chronology")
    state=issue["active_sha256"]
    require(type(state) is str and ((re.fullmatch("[0-9a-f]{64}",state) and state!="0"*64)
                                  if audit else state==""),"state receipt")
    return dict(start_offset_ns=offset,visible_ns=visible_ns,stop_ns=stop,post_stop_ns=native_ns-stop,
                series_stop_ns=offset+stop, series_api_ns=offset+returned,
                native_ns=native_ns,api_ns=returned,stop_id=issue["stop_id"],
                active_sha256=state)


def inspect_pair_of_turns(result, requested, audit):
    """One previously authenticated, sanitized two-turn process with window fields."""
    p,_=parent()
    ref=p["archives"]()[1]
    turns=[dict(result),dict(result["warm"])]
    turns[0]["warm"]=turns[1]
    issues=[turn.pop("window") for turn in turns]
    p["validate"](turns[0],ref,"phase")
    observed=[inspect_turn(issue, warm=bool(i), requested=requested, audit=audit,
                         visible_ns=round(turn["first_text_s"]*1e9),
                         native_ns=turn["phase"]["elapsed_ns"]["native_return"])
            for i,(turn,issue) in enumerate(zip(turns,issues))]
    require(observed[0]["api_ns"] <= observed[1]["start_offset_ns"], "overlapping turns")
    return observed


ORDER = [(False,True),(True,True)] + [(b,False) for b in [False,True,True,False]*3]


def screen(results):
    """Secondary service gate, only after independent order, custody and resource review."""
    require(type(results) is list and len(results)==len(ORDER), "incomplete trial")
    rows = [inspect_pair_of_turns(r,*settings) for r,settings in zip(results,ORDER)]
    for i in (0,1):
        require(len({r[i]["stop_id"] for r in rows})==1,"different natural stop")
        require(rows[0][i]["active_sha256"]==rows[1][i]["active_sha256"],"active bytes differ")
    metrics=("visible_ns","stop_ns","post_stop_ns","native_ns","api_ns","series_stop_ns","series_api_ns")
    pairs=[]
    for i in range(2,len(rows),2):
        first_on=ORDER[i][0]
        ref,trial=rows[i+first_on][1],rows[i+1-first_on][1]
        pairs.append(dict(candidate_first=first_on,
                          saved_ns={k:ref[k]-trial[k] for k in metrics},stock_api_ns=ref["api_ns"]))
    def gate(group):
        saved={k:sum(p["saved_ns"][k] for p in group) for k in metrics}
        return (min(saved.values())>=0 and
                min(saved["api_ns"],saved["post_stop_ns"]) >= len(group)*20_000_000 and
                saved["api_ns"]*20 >= sum(p["stock_api_ns"] for p in group))
    directions=all(gate([p for p in pairs if p["candidate_first"]==b]) for b in (False,True))
    wins=sum(p["saved_ns"]["api_ns"]>0 for p in pairs)
    return dict(turns=rows,pairs=pairs,api_wins=wins,service_signal=wins>=5 and directions,
                visible_misses_by_arm=[sum(r[1]["visible_ns"]>=300_000_000 for r,(b,audit)
                                           in zip(rows,ORDER) if b==arm and not audit)
                                       for arm in (False,True)],
                original_gate_pass=False,eligible_for_release=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    outcome=archived()
    if args.source:
        outcome["in_memory_stage_sha256"]=inventory(compose(args.source))
    print(json.dumps(outcome,indent=2,sort_keys=True))

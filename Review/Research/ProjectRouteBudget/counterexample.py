"""Exercise the pinned CPU policy and real Python launch boundary without a process."""
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
B = runpy.run_path(str(HERE/"budget.py"))
require = B["require"]
M = B["FLOOR"]
B["versions"]()  # FixtureOwner imports the installed launch.py.
FIX = B["module"]("ProjectAdaptiveLaunch/replay.py",
                  "ce8107635e1e0fcbd097d482aecfb930aecdb46b29bfd5b5f3beae3b0bb6fa6f")
HOST = FIX["L"]


@contextmanager
def cpu_policies():
    """Use native.py and its exact pins for each source without editing an installed file."""
    sources = B["versions"]()
    base = B["RESEARCH"]
    with ExitStack() as scope:
        policies = []
        for variant in (0,1):
            work = Path(scope.enter_context(TemporaryDirectory(dir=HERE)))
            copy = work/"Policy.cpp"
            copy.write_bytes(sources[B["POLICY"]][variant].encode())
            path = str(base/B["NATIVE"])
            native = dict(__file__=path,__name__="offline_policy")
            exec(compile(sources[B["NATIVE"]][variant],path,"exec"),native)
            # Resolve precisely one pinned unit in our disposable directory.
            # The original compiler entry point still verifies every byte.
            native["PINS"] = {copy if k==base/B["POLICY"] else k: v
                              for k,v in native["PINS"].items()}
            require(native["PINS"][copy]==B["digest"](copy.read_bytes()),"selector pin")
            native["HERE"] = work
            policies.append(scope.enter_context(native["policy"]()))
        yield policies


class Stop:
    fixture = True
    entered = False

    def run(self,job,spawn):
        self.entered = True
        raise RuntimeError("stop before preparing any files or calling spawn")


def fixture(data,index,amount):
    """Move bytes inside the same process total and preserve outside reservations."""
    owner = FIX["FixtureOwner"](data,index)
    g = owner.grant
    for a in ("original","current"):
        c = g[a]["costs"]
        require([r[2] for r in c]==[1,2,16,32] and c[0][1]==8<<30,"fixture drift")
        c[3][1] += c[0][1] - amount
        c[0][1] = amount
        c.append([55,64<<20,4])  # independent OTHER, plus existing FOREGROUND scratch
        g[a]["zero"] &= ~4
    return owner


def attempt(data,policy,index,amount,edit=None,enabled=True):
    owner = fixture(data,index,amount)
    if edit:
        edit(owner.grant)
    stop = Stop()
    response = HOST["attempt"](data,policy,index,opt_in=enabled,owner=owner,driver=stop)
    require(not response["spawn_attempts"] and not owner.active and not owner.spent
            and not response["accepted_predictions"] and not response["live_eligible"]
            and not response["release"] and not response["observed"], "crossed stop")
    require(stop.entered == (response["action"]=="Compare"), "unexpected host decision")
    if stop.entered:
        require(response.get("error_type")=="RuntimeError" and response["reason"]=="prepare",
                "wrong stop")
    return response


def demonstrate(data,policies,index):
    # The process total is *identical* in four calls. The low charge is page aligned.
    out = [attempt(data,policy,index,m) for policy in policies for m in (M, M-B["PAGE"])]
    require([r["action"] for r in out]==["Compare"]*3+["Denied"] and
            out[-1]["reason"]=="InsufficientBound","class veto not demonstrated")
    values = {}
    for a in ("original","current"):
        limits = out[0]["decision"][a]
        require(all(r["decision"][a]==limits for r in out), "aggregate changed")
        require(limits["total"]==limits["process"]+(128<<20)+2560*B["ROW"]
                and limits["total"] < 12<<30 and limits["kv"] <= 2560<<20,
                "unexpected external reservations")
        values[a] = {k:limits[k] for k in ("kv","total","process")}
    return values


def replay():
    proof,data = B["evidence"]()
    with cpu_policies() as policies:
        limits = {}
        for key,t in proof["slots"].items():
            observed = demonstrate(data,policies,int(key))
            n = str(t["n"])
            require(limits.setdefault(n,observed)==observed, "different geometry within length")
    return dict(proof={k:v for k,v in proof.items() if k!="slots"}, synthetic_ledger=True,
                slots=len(proof["slots"]),mapping_charge=M,short_charge=M-B["PAGE"],
                before_at_floor="Compare", before_short="Compare",
                proposed_at_floor="Compare", proposed_short="Denied/InsufficientBound",
                process_attempts=0,consumed=0,identical_limits=limits,
                candidate_policy_sha256=B["digest"](B["versions"]()[B["POLICY"]][1].encode()),
                patch_sha256=B["digest"](B["proposed"]().encode()))


if __name__=="__main__":
    print(json.dumps(replay(),sort_keys=True,indent=2))

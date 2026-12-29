"""Three isolated admission observations using the frozen warm sender and ACK protocol."""
from hashlib import sha256
from pathlib import Path
import runpy
import stat
from types import FunctionType

HERE = Path(__file__).resolve().parent
PATH = HERE.parent/"ProjectPathCheck"
STAGER = "151d879daa8e1c48d99a3629bd677f131241cbdfadd2040d7fd8ada855d3aa7a"
WARM = "720bd11690ce4979f7721440aec679bb0cb933f3916a2767bd413036504fb255"
SENDER = "8faf3413f1c24b88fafc4662a537143a577f87979b912149299d0b0b29149649"
for path,pin in ((HERE/"stage.py",STAGER),(PATH/"warm.py",WARM),(PATH/"sender_study.py",SENDER)):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed registration dependency")
G = runpy.run_path(str(HERE/"stage.py"))
Q = runpy.run_path(str(HERE/"check.py"))
W = runpy.run_path(str(PATH/"warm.py"))
L,Warm = W["L"],W["Warm"]
read,check,digest = (L[k] for k in ("read","check","digest"))
check((G["BASE"],G["REV"])==(Warm.source,Warm.revision), "wrong parent")
check(G["MODES"]==Q["CASES"], "checker schedule mismatch")


class Probe:
    name,profiles,repo = "admission",("observe",),HERE.parents[1]/".build/admission-probe-01"
    source,revision,marker = G["SOURCE"],G["REV"],Warm.marker
    purpose = ("Observe stock KV decisions, mapped extents and MLX counters at fixed warm boundaries. "
               "No allocation guarantee, performance qualification or adaptive dispatch.")

    @staticmethod
    def files():
        read(HERE,"stage.py",STAGER)
        read(HERE,"AdmissionProbe.swift.in",G["TEMPLATE"])
        return dict(stage=STAGER,template=G["TEMPLATE"],parent=G["BASE"],warm=Warm.files(),
                    policy=digest(read(HERE,"study.py")),checker=digest(read(HERE,"check.py")))

    @staticmethod
    def schedule(n,profile):
        check(profile=="observe","unregistered profile")
        return G["commands"](n),["two"]*3

    @staticmethod
    def options(arm):
        check(arm=="two","depth two only")
        return dict(Warm.options(arm),OS_PROJECT_ADMISSION_PROBE="1",OS_REQUIRE_POWER="1")

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        check(arm=="two" and command in G["commands"](p["n"]),"unregistered command")
        observations = Q["verify"](event,p["controls"],command[1],marker,p["additional"]["shard_bytes"])
        warm = {k:v for k,v in marker.items() if k!="metrics"}
        result = Warm.verify(ctx,p,event,warm,command,arm,ack)
        return dict(result,observation=observations)

    @staticmethod
    def outcome(rows,p):
        check([r["command"] for r in rows]==p["commands"][:len(rows)],"unexpected order")
        totals = L["summary_common"](rows,p["n"],p["profile"])
        obs = [r["observation"] for r in rows]
        complete = len(rows)==3
        routes = all(x["route_observed"] for x in obs)
        ceiling = all(max(r["lifetime_footprint_bytes"],r["lifetime_rss_bytes"])<12<<30 for r in rows)
        clean = totals.pop("eligible") and ceiling
        aligned = all(x["private_delta_equal"] for x in obs)
        totals.update(complete=complete,safety_checks=clean,requested_routes=routes,
                      final_deltas_match_private_kv=aligned,
                      clean_observation=clean and complete and routes and aligned,
                      samples=sum(x["samples"] for x in obs),
                      kv_required_max_bytes=max(x["kv_required_max_bytes"] for x in obs),
                      lifetime_rss_max_bytes=max(r["lifetime_rss_bytes"] for r in rows),
                      lifetime_footprint_max_bytes=max(r["lifetime_footprint_bytes"] for r in rows),
                      allocation_bound_bytes=None,eligible=False,paired_p95_established=False)
        return totals


def shard_stamps(model):
    """Match the two regular files or the registered 128K profile's paired references.

    Keep both identities local. The full ten-file registration still checks every byte.
    """
    model = model.absolute()
    check(model.resolve(strict=True)==model, "indirect model directory")
    result = []
    for i in (1,2):
        path = model/f"model-{i:05}-of-00002.safetensors"
        entry = path.lstat()
        reference = None
        if stat.S_ISLNK(entry.st_mode):
            peer = "Qwen3-14B-4bit-aligned"
            check(model.name=="Qwen3-14B-4bit-128K" and
                  path.readlink()==Path("..")/peer/path.name and
                  path.resolve(strict=True)==model.parent/peer/path.name,
                  "unregistered model reference")
            reference = (entry.st_dev,entry.st_ino,entry.st_mtime_ns,entry.st_ctime_ns)
            info = (model.parent/peer/path.name).lstat()
        else:
            info = entry
        check(stat.S_ISREG(info.st_mode) and info.st_size>0 and path.stat()==info,"unexpected model entry")
        result.append((info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns,reference))
    check((result[0][-1] is None)==(result[1][-1] is None),"mixed model layout")
    check(result[0][:2]!=result[1][:2],"aliased model entries")
    return result


class Study(L["Study"]):
    def __init__(self,ctx,policy=Probe):
        super().__init__(ctx,policy)
        self.shards = None

    def attest(self,args):
        check(args.binary.absolute()==args.binary.resolve()==
              args.native.absolute()/".build/project/admission/project-probe","wrong build slot")
        G["check"](args.native)
        stamps = shard_stamps(args.model)
        binary = super().attest(args)  # Full lease, executable, inputs and source tree.
        check(stamps==shard_stamps(args.model),"model changed during verification")
        self.bind([s[2] for s in stamps])
        return binary

    def bind(self,sizes):
        values = Q["sizes"](sizes)
        check(self.shards is None or self.shards==values,"changed shard lengths")
        self.shards = list(values)

    def plan(self,binary,n,profile):
        plan = super().plan(binary,n,profile)
        plan["additional"]["shard_bytes"] = list(Q["sizes"](self.shards))
        return plan

    def load(self,root,pin):
        check(type(pin) is str and L["H"]["receipt"](pin),"missing registration")
        plan = self.parse(read(root,"plan.json",pin))
        self.bind(plan["additional"]["shard_bytes"])
        return super().load(root,pin)

    def collect(self,args):
        check(0<=args.index<3,"invalid observation index")
        if args.index:
            review,_ = self.done(args.root,args.pin,args.index)
            check(review["summary"]["safety_checks"],"hold after failed memory or sampling guard")
        return super().collect(args)

    def replay(self,root,stamp):
        report = super().replay(root,stamp)
        Q["replay"](root,report["pin"],stamp)
        return report


if __name__=="__main__":
    # Bind only the additional attestation to the original runner's argument parser.
    cli = L["cli"]
    FunctionType(cli.__code__,dict(cli.__globals__,Study=Study))(Probe)

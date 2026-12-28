"""Measure only the second agent's already authorized 32K hit. Never count it as a cold win."""
from pathlib import Path
from statistics import mean
from types import FunctionType
import runpy

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"sender_study.py"))
read,digest,check = (L[k] for k in ("read","digest","check"))
VENDOR = "668779e93e5213940ae0968d796464174eac8dbc9aeb0313b6fe2c9ebf85991f"
STAGER = "b33ac4ff02e9e6071ef1b9dd8bc40a6b869114928a59519a8d6616e56560643b"
MANIFEST = "388d72d46ef3948177f1c9534f84ede6799a43e34a42e8d798f0474a7dcc050a"
STAGE = "prefix-01"
read(HERE,"prefix_verify.py",VENDOR)
V = runpy.run_path(str(HERE/"prefix_verify.py"))


class PrefixStudy(L["Study"]):
    def attest(self,args):
        repo = args.native.resolve()
        src = repo/"Research/ProjectPrefixAttention"
        read(src,"stage.py",STAGER)
        read(src,"verify.py",VENDOR)
        check(args.binary.resolve()==repo/".build/project"/STAGE/"project-probe","wrong test host")
        check(runpy.run_path(str(src/"stage.py"))["stage"](STAGE)["manifest"]==MANIFEST,"changed stage")
        return super().attest(args)


def metric(rows,key):
    pairs = []
    for i in range(0,12,2):
        u,v = rows[i:i+2]
        check(u["value"]==v["value"] and {u["arm"],v["arm"]}=={"stock","resident"},"mismatched arms")
        a,b = (u,v) if u["arm"]=="stock" else (v,u)
        check(min(a[key],b[key])>0,"invalid duration")
        pairs.append((a[key]*1e-6,b[key]*1e-6,u["arm"]))
    def saving(subset):
        return 100*(1-mean(y for _,y,_ in subset)/mean(x for x,_,_ in subset))
    omit = [saving(pairs[:i]+pairs[i+1:]) for i in range(len(pairs))]
    return dict(original_ms=mean(x for x,_,_ in pairs),resident_ms=mean(y for _,y,_ in pairs),
                saved_pct=saving(pairs),wins=sum(x>y for x,y,_ in pairs),
                stock_first=saving([q for q in pairs if q[2]=="stock"]),
                resident_first=saving([q for q in pairs if q[2]=="resident"]),
                omission_pct=[min(omit),max(omit)])


class Prefix:
    name = "prefix"
    repo = "project-prefix-attention"
    profiles = ("audit","screen")
    revision = "b57e65250a9781a417e0c9c75bb682ded8d4d2d4"
    source = "e6c43d12eb89116a99e3f28fd76c6e90c22dfab0fde297c3160d03319f3de784"
    purpose = ("Audit every B word with 30660 shared rows and 2043 private rows at each of 39 layers. "
               "Time six B pairs without audit, charging first dispatch. A and chat are stock.")
    marker = V["MARKER"]
    schedule = staticmethod(V["schedule"])
    options = staticmethod(V["options"])

    @staticmethod
    def files():
        read(HERE,"prefix_verify.py",VENDOR)
        return dict(verifier=VENDOR,policy=digest(read(HERE,"prefix.py")),
                    generator=STAGER,stage=STAGE,manifest=MANIFEST)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        def validate(row,refs,label):
            return V["verify"](row,refs,label,marker,arm)
        out = L["original"](ctx,p,event,command,validate)
        a,b = event["agent_a"],event["agent_b"]
        check(a["first_ns"]<=event["submit_ns"] and b["reused"]==30660,"interrupted A or wrong B")
        return dict(out,words=marker["b"]["audit_words"],a_ns=a["first_ns"]-a["begin_ns"],
                    b_ns=b["first_ns"]-b["begin_ns"],visible_ns=b["visible_ns"]-b["begin_ns"],
                    enqueued_ns=b["visible_ns"]-b["enqueued_ns"],completion_ns=b["last_ns"]-b["begin_ns"],
                    predicted_ns=marker["b"]["prediction_ns"]-b["begin_ns"])

    @staticmethod
    def outcome(rows,p):
        profile = p["profile"]
        commands,arms = Prefix.schedule(p["n"],profile)
        check(rows and len(rows)<=len(commands) and [x["arm"] for x in rows]==arms[:len(rows)]
              and [x["command"] for x in rows]==commands[:len(rows)],"wrong order")
        complete = len(rows)==len(commands)
        ok = all(x["on_time_service"] and x["phase"]=="decode" and x["native_resumed"] for x in rows)
        out = L["summary_common"](rows,p["n"],profile)
        out.update(complete=complete,advance=False,on_time=ok,matched_words=sum(sum(r["words"]) for r in rows))
        if profile=="audit":
            check(rows[0]["words"]==V["WORDS"],"incomplete BF16 audit")
            return dict(out,screen_allowed=ok and out["eligible"])
        check(all(r["words"]==[0,0,0] for r in rows),"audit leaked into timings")
        if complete:
            for field in ("b_ns","visible_ns","enqueued_ns","completion_ns","a_ns","predicted_ns",
                          "intended_ns","finish_ns"):
                out[field[:-3]]=metric(rows,field)
            b = out["b"]
            out["advance"] = (ok and out["eligible"] and b["wins"]>=5 and b["saved_pct"]>=3 and
                min(b["stock_first"],b["resident_first"],b["omission_pct"][0],out["visible"]["saved_pct"],
                    out["completion"]["saved_pct"],out["finish"]["saved_pct"])>0 and
                out["a"]["saved_pct"]>=-3 and out["intended"]["saved_pct"]>=-10)
        return out


if __name__=="__main__":
    entry = L["cli"]
    FunctionType(entry.__code__,dict(entry.__globals__,Study=PrefixStudy))(Prefix)

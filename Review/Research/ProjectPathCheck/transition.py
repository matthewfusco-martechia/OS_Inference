"""Audit the one-shot continuation policy without changing the registered earlier experiment."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "006018c8d1228636c1c7926c1b567252ee105ac0c1c455cd0be6fd8f1d0c2c1e"
CHECKER = "e46d9f5278aa87d85de0ed1ed8fdcd2b071a3104b6c05060fe2450db64dc03c8"
if sha256((HERE/"handoff.py").read_bytes()).hexdigest()!=BASE:
    raise ValueError("unexpected handoff control")
H = runpy.run_path(str(HERE/"handoff.py"))
L = H["L"]
LIVE,read,digest,check = (H[k] for k in ("LIVE","read","digest","check"))


@lru_cache(maxsize=1)
def validator():
    read(LIVE,"check_transition.py",CHECKER)
    return runpy.run_path(str(LIVE/"check_transition.py"))["verify"]


class Transition(H["Handoff"]):
    name = "transition"
    repo = "project-safe-transition"
    revision = "3e51caaa6cb02ba5a5416d4cb3b7f8c5c8bd5396"
    source = "9c1da3245ad1fede6f5e149a682fced2d4172b8b2d9708f4b1eafdb86f9b9a66"
    purpose = ("Repeat the original late trigger comparison with a single-use retry permission. "
               "Require the original receipt and B's first layer on all candidate gap admissions.")

    @staticmethod
    def files():
        read(LIVE,"check_transition.py",CHECKER)
        return dict(verifier=CHECKER,policy=digest(read(HERE,"transition.py")),base_policy=BASE)

    @staticmethod
    def verify(ctx,p,event,marker,command,arm,ack):
        check(arm in ("new","old"),"unexpected policy")
        # The stricter verifier is additive. Every trial still has to satisfy the older policy too.
        result = H["Handoff"].verify(ctx,p,event,marker,command,arm,ack)
        if arm=="new":
            independent = L["original"](ctx,p,event,command,validator())
            check(all(v==result[k] for k,v in independent.items()),"disagreement in handoff replay")
            a,b = event["agent_a"],event["agent_b"]
            last = a["polls"][-1]
            arrival = event["received_ns"]
            crosses = last["layer"]==0 and last["at_ns"]<=arrival<b["opened_ns"]
            check(result["crossed"]==crosses,"missing receipt crossing")
        return result


if __name__=="__main__":
    L["cli"](Transition)

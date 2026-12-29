"""Deterministic byte ledger for the edited 32K shape. No admission or allocator API."""
from pathlib import Path
from hashlib import sha256
import json
import runpy

PITCH = Path(__file__).resolve().parent.parent/"ProjectRestorePitch/pitch.py"
if (PITCH.resolve()!=PITCH or sha256(PITCH.read_bytes()).hexdigest()!=
    "4834d16132006cf12fce82ffc090434d915283bef6e4ab0b08f61bd93371cad5"):
    raise ValueError("wrong geometry source")
G = runpy.run_path(str(PITCH))
PAGE, WIDTHS, LIMIT = G["PAGE"], G["widths"](), G["LIMIT"]
PLANES = 40*6
CAPACITY = {"stock":2560, "tight":2304, "copies":2304}
ACTIVE = 2048+256-1
ROW = 40*8*sum(WIDTHS)
MAP = G["bank"](16384)
RESERVE = G["bank"](2560)
AGENT = G["bank"](16896)
SLACK = PAGE*PLANES
COPIES = G["bank"](2304, G["V_META"])
MAX = (1<<64)-1


def need(value, reason):
    if not value:
        raise ValueError(reason)


def integer(value):
    need(type(value) is int and 0 <= value <= MAX, "non-uint64")
    return value


def sizes(pitch):
    need(integer(pitch) in (2304,2560,16896),"unsupported private pitch")
    return tuple((pitch*8*w+PAGE-1)//PAGE*PAGE for w in WIDTHS)*40


def owned(pitch, observed):
    """One extent per plane in layer order. Scope, identity and disjointness are native checks."""
    root = sizes(pitch)
    need(type(observed) in (list,tuple) and len(observed)==PLANES,"partial bank")
    for v,n in zip(observed,root):
        need(integer(v) in (n,n+PAGE),"unexpected backing")
    return sum(observed)


def threshold(required, extra=0, ceiling=LIMIT):
    integer(required)
    integer(ceiling)
    need(required and 0 < ceiling <= LIMIT,"invalid request")
    total = integer(required+integer(extra))
    return dict(bytes=total,remaining=ceiling-total,within_kv_only=total<=ceiling)


def bill(method, *, future, a=None, b=None, ticket=None, extra=0, ceiling=LIMIT,
         matched=16352):
    """No observed sizes means pessimistic one-page slack on every MLX plane.
    Supplying b models a post-drain audit, never a pre-B observation.
    """
    need(method in CAPACITY and future in ("reserve","stock_max") and
         integer(matched) in (16352,30660), "unknown contract")
    mapping = MAP if matched==16352 else G["bank"](30720)
    tail = 16896 if matched==16352 else 2560
    def consumer(pitch, observed):
        return (sum(sizes(pitch))+SLACK if observed is None else owned(pitch,observed))
    agent_a = consumer(tail,a)
    agent_b = consumer(tail,b)
    held = consumer(CAPACITY[method],ticket)
    duplicate = COPIES if method=="copies" else 0
    # Reserve once, even when the held ticket is below the protected charge.
    # Future stock_max covers a distinct 2,560-row bank with one extra page/plane.
    protected = RESERVE + (SLACK if future=="stock_max" else 0)
    paid = mapping + agent_a + agent_b + held + duplicate + protected
    out = threshold(paid,extra,ceiling)
    out.update(mapping=mapping, a=agent_a, b=agent_b, ticket=held, copies=duplicate,
               future=protected, extra=extra, b_known=b is not None)
    return out


def report():
    methods={}
    for name,pitch in CAPACITY.items():
        rows = {}
        for future in ("reserve","stock_max"):
            exact = dict(a=sizes(16896),ticket=sizes(pitch))
            def at(**kwargs):
                return bill(name,future=future,**kwargs)["bytes"]
            rows[future] = dict(exact_all=at(**exact,b=sizes(16896)),
                                exact_held_before_b=at(**exact), unknown_all=at(),
                                held_allowance=LIMIT-at(**exact))
        methods[name]=rows
    return dict(unit="bytes", scenario="32704-midpoint-only", cap=LIMIT, future_minimum=RESERVE,
                mapped_rows=16384,authorized=30660, reused=16352,agent_capacity=16896,
                active_ticket_bytes=ROW*ACTIVE,allocation_slack_per_bank=SLACK,
                methods=methods, release_credit=False, process_bound=None, live_admission=False)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))

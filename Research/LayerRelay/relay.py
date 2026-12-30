"""Offline two-chunk flow shop. Keep all decision clocks rational in ns."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys

helper = Path(__file__).resolve().parents[1] / "ProjectionFloor" / "floor.py"
if sha256(helper.read_bytes()).hexdigest() != "75a5df4650f0b136a3a87017600e6e96f49401899fbdf27435491dddd240f0c0":
    raise ValueError("projection accounting changed")
sys.path.insert(0, str(helper.parent))
import floor as f


def schedule(pre, post, attention, barrier):
    """FIFO attention. Return events in dependency order, including initial QKV."""
    if len(pre) != 2 or len(post) != 2 or not attention or any(len(a) != 2 for a in attention):
        raise ValueError("incomplete pair")
    p = a = 0
    events = []
    for start in range(0, len(attention), 1 if barrier else len(attention)):
        end = start + 1 if barrier else len(attention)
        ready = []
        for j in range(2):
            events.append(("q", start, j, p, p + pre[j]))
            p += pre[j]
            ready.append(p)
        for layer in range(start, end):
            for j in range(2):
                t = max(a, ready[j])
                a = t + attention[layer][j]
                events.append(("a", layer, j, t, a))
                t = max(p, a)
                p = t + post[j]
                events.append(("p", layer, j, t, p))
                if layer + 1 < end:
                    events.append(("q", layer+1, j, p, p + pre[j]))
                    p += pre[j]
                    ready[j] = p
    return events


def evaluate(data, n):
    summary = f.report(data, n)
    ac = data[f.AC]["lengths"][str(n)]["mean_s"]
    original, current = (ac[k]*f.NS for k in ("original", "current"))
    rows, profile, projection, att, _ = f.measured(data, n)
    scale = current / profile
    fixed = current - scale*(projection + sum(att.values()))
    gates = {str(g):original*(100-g)/100 for g in (30,60)}
    hot = data[f.HOT]["fastest_by_class"]

    def service(k, work):
        return F(work * hot[k]["median_gpu_ns"], hot[k]["ops_per_dispatch"])

    down = 2*f.ROLES["down"]
    q = service("proj5120", f.PRE)
    p = service("proj5120", f.POST-down) + service("down17408", down)
    payload = f.L*sum(rows)*2*(f.D+2*f.KV+f.D)
    stress = (2*payload+199)//200 + 2*f.L*len(rows)*50_000
    scenarios = {}
    for multiple in (1,2):
        serial = (q+p)*sum(rows)*f.L/multiple + scale*sum(att.values())
        floor = max((q+p)*sum(rows)*f.L/multiple, scale*sum(att.values()))
        costs = []
        for barrier in (True, False):
            elapsed = 0
            for i in range(0,len(rows),2):
                pair = rows[i:i+2]
                a = [[scale*att[layer,j] for j in (i,i+1)] for layer in range(f.L)]
                events = schedule([q*m/multiple for m in pair], [p*m/multiple for m in pair], a, barrier)
                elapsed += events[-1][-1]
            costs.append(elapsed)
        baseline, relay = costs
        f.check(floor <= relay <= serial and floor <= baseline <= serial, "owner budget")
        scenarios[multiple] = dict(
            serial_s=float((fixed+serial)/f.NS),
            perfect_overlap_floor_s=float((fixed+floor)/f.NS),
            paired_barrier_s=float((fixed+baseline)/f.NS),
            paired_relay_s=float((fixed+relay)/f.NS),
            barrier_saving_ms=float((baseline-relay)/10**6),
            margin_s={g:float((target-fixed-relay)/f.NS) for g,target in gates.items()},
            stress_margin_s={g:float((target-fixed-relay-stress)/f.NS) for g,target in gates.items()},
            clears_stress={g:fixed+relay+stress <= target for g,target in gates.items()},
            clears_model={g:fixed+relay <= target for g,target in gates.items()})
    return dict(controls_s=summary["ac_seconds"], targets_ns={g:str(v) for g,v in gates.items()},
                scenarios=scenarios, eligible=False)


if __name__ == "__main__":
    data = f.inputs()
    print(json.dumps({n:evaluate(data,n) for n in f.WIDTH},sort_keys=True,indent=2))

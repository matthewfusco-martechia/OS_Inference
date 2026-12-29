"""Source-level simulation and AC-02 sensitivity. This does not predict device cycles."""
import json
from pathlib import Path
import runpy


def need(ok, why):
    if not ok:
        raise ValueError(why)


def walk(k, after=2, final_read=False):
    """Simulate one scalar in each vector slot. Every lane uses these same K bases."""
    need(k in (5120,17408), "Unknown reduction")
    slots = [0,16,32,48]
    calls, refresh_clock, lead = [], [None]*4, []
    panels = [0,None]
    for step in range(k//64):
        block = step*64
        need(panels[step%2]==block, "Wrong B panel")
        more = block+64 < k
        for s in range(4):
            for j in range(2):
                if j==0 and refresh_clock[s] is not None:
                    lead.append(len(calls)-refresh_clock[s])
                calls.append((slots[s],panels[step%2]+s*16,j*2))
                if j+1==after and (more or final_read):
                    slots[s] = block+64+s*16
                    need(0 <= slots[s] <= k-16,"Read past K")
                    refresh_clock[s] = len(calls)
        if more:
            panels[(step+1)%2] = block+64
    reference = [(q,q,j) for q in range(0,k,16) for j in (0,2)]
    need(calls==reference, "Overwrote a live slot or changed FP32 consume order")
    need(set(lead)=={6}, "Wrong load distance")
    return len(calls)


def coverage(m):
    """Enumerate all 32 row tiles and 128 lanes, for a symbolic K16 section."""
    need(m in (2043,2044,2047,2048), "Unregistered width")
    writes = bytearray(m*16)
    clamped = 0
    for start in range(0,m,64):
        for lane in range(128):
            group,q = divmod(lane,32)
            y = ((q>>2)&4) | ((q>>1)&3)
            x = (((q>>2)&2) | (q&1))*4
            for h in (0,8):
                dst = start+16*group+y+h
                src = min(dst,m-1)
                need(x%4==0 and 0<=x<=12 and 0<=src<m, "Bad vector address")
                if dst>=m:
                    need(src==m-1,"Tail clamp")
                    clamped += 4
                    continue
                for c in range(4):
                    writes[dst*16+x+c] += 1
    need(min(writes)==max(writes)==1, "Missing or duplicate output")
    return clamped


def report():
    kernel = runpy.run_path(str(Path(__file__).with_name("probe.py")))
    budget = kernel["prior"]["budget"]
    roles, ac = budget["roles"](), budget["report"]()["lengths"]
    # A fused 32-column gate/up panel counts twice the 64-column tiles of
    # one product, exactly the sum of both unfolded gate and up tile counts.
    per_pass = sum(n//64 for k,n in roles.values())*32
    sections = sum(n//64*(k//64) for k,n in roles.values())*32
    need(per_pass==26112 and sections==2580480,"Unexpected projection shapes")
    read_fraction = per_pass/(sections+per_pass)
    result = {}
    for n, (width,full) in kernel["base"]["SPECS"].items():
        entry = ac[str(n)]
        current = entry["current_s"]
        multipliers = {}
        for scenario, info in entry["all_projections"]["cases"].items():
            assigned = info["transferred_s"]
            cuts = {}
            for goal, saving in ((3,.03*current),(30,entry["need_30_s"]),(60,entry["need_60_s"])):
                cuts[str(goal)] = dict(needed_s=saving, projection_cut_pct=100*saving/assigned,
                                       speedup=assigned/(assigned-saving) if assigned>saving else None)
            multipliers[scenario] = dict(projection_proxy_s=assigned,targets=cuts,
                read_only_max_pct_if_uniform=100*assigned*read_fraction/current,
                prior_hot_proxy_saved_pct=info["free_pack_proxy_saved_pct"])
        groups = per_pass*39*(full+1)
        result[str(n)] = dict(current_s=current,groups=groups,
            logical_final_load_bytes=groups*8192,clamped_words_per_k16_width_and_tail=[
                coverage(width),coverage(width-1)],scenarios=multipliers)
    return dict(lengths=result, updates_per_simdgroup={str(k):walk(k) for k in (5120,17408)},
                bf16_slots_per_lane_before_after=[64,32],shared_rhs_bytes=18432,
                intervening_ordered_updates=6, source_read_reduction_pct=100*read_fraction,
                scope="Source schedule and scaled command intervals. Allocation, physical memory "
                      "traffic, latency hiding and actual speed require measurement.")


if __name__ == "__main__":
    print(json.dumps(report(),indent=2,allow_nan=False))

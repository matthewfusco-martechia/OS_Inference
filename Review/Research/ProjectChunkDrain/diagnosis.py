"""Read the published tight-01 only. No request, model, clock or device access."""
from pathlib import Path
import json
import runpy

D = runpy.run_path(str(Path(__file__).resolve().with_name("study.py")))
WINDOWS = ((-8.0,-4.2),(-4.2,0),(.7,2.7))


def maxima(samples, anchor):
    # The child's entry clock has no absolute phase in the parent's process
    # timer. These windows are descriptive and do not identify the chunk.
    return [max(s["rows"]["TOTAL"]["dirty_bytes"] for s in samples
                if a<s["seconds"]-anchor<b) for a,b in WINDOWS]


def inspect():
    plan, files, d = D["P"]["review"](D["FROZEN"],D["PLAN"])
    D["check"](d["complete"] and d["verified"]==8 and d["evidence"]==D["STAMP"],"prior")
    observed = []
    for j in plan["jobs"][4:]:
        key = f'{j["index"]:02}.json'
        e = json.loads(D["T"]["bounded"](D["FROZEN"]/key, files[key]))["event"]
        samples = e["process"]["samples"]
        values = maxima(samples,e["ttft_s"]+e["state"]["turn_ns"]*1e-9)
        observed.append(dict(index=j["index"],job=j["archive"],pitch=j["pitch"],
              peak_dirty_windows_bytes=values,late_minus_earlier_bytes=values[1]-values[0],
              same_windows_without_turn_offset=values==maxima(samples,e["ttft_s"]),
              measured_sampled_peak_bytes=e["process"]["sampled_peak_bytes"]))
    chunks = []
    for c in range(1,17):
        m = 2044-int(c==16)
        end = (c-1)*2044+m
        chunks.append(dict(chunk=c,query_rows=m,end=end,
               dense_kv_bytes=0 if c==1 else end*2*8*128*2,
               current_kv_bytes=m*2*8*128*2,one_hidden_bytes=m*5120*2,
               one_activation_bytes=m*17408*2))
    return dict(parent_plan=D["PLAN"],parent_evidence=D["STAMP"],
                assumed_anchor="entry through first callback, ignoring startup",windows_s=WINDOWS,
                observed=observed,nominal_bytes_per_layer=chunks,
                physical_kv_bytes=D["P"]["limits"](32704,1)["allocated"],
                allocation_bound_bytes=None,causal_attribution=False)


if __name__=="__main__":
    print(D["enc"](inspect()).decode().strip())

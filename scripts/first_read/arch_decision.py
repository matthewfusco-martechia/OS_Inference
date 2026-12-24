"""Generate a research recommendation and a dense-work estimate from verified measurements.

Run after arch_check.py. The output describes the tested M4 shapes only. It
does not change application defaults or dispatch on unmeasured prompts.
"""
import json
from pathlib import Path
import runpy
import sys
from statistics import mean
from math import prod

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here/"ff_verify.py"), init_globals={"study":"arch"})
load, check = api["load"], api["check"]


def dense_work(n):
    # Approximate 39 full layers, plus K and V in the last. Count 2 FLOPs
    # per multiply-add. Omit the final token, vocabulary projection, memory
    # movement, dequantization, softmax, norms, rotary and elementwise ops.
    rows = n - 1
    width, kv, hidden = 5120, 1024, 17408
    mlp = 39 * 2 * rows * 3 * width * hidden
    q_o = 39 * 2 * rows * 2 * width * width
    k_v = 40 * 2 * rows * 2 * width * kv
    causal = 39 * 4 * width * (rows * (rows + 1) // 2)
    return {k:v/1e12 for k,v in dict(mlp=mlp, query_output=q_o, key_value=k_v, attention=causal).items()}


def decision(folder, matrix, pin):
    report = api["archive"](folder, pin)
    check(report == load(folder/"verified.json") and report["status"] == "verified", "Incomplete")
    other = load(folder/"independent.json")
    check(other["plans_sha256"] == pin and other["matched_predictions"] == 2048, "Independent check")
    diagnostics = load(matrix/"diagnostics.json")
    result = {}
    for key, section in report["lengths"].items():
        n = int(key)
        ref, prior, new = section["methods"]
        data = section["paired"]
        metrics = data["metrics"]
        check(data["documents"] == 4 and data["positions"] == 1024, "Coverage")
        check([metrics[m]["mean_ttft_s"] for m in section["methods"]] == other["lengths"][key]["ttft_s"],
              "Timing disagreement")
        candidate_ok = data["faster_than_incumbent"] == 4 and section["gates"]["under_12_gib"]
        choice = new if candidate_ok else prior
        if metrics[choice]["max_peak_gib"] >= 12:
            choice = ref
        work = dense_work(n)
        target = metrics[ref]["mean_ttft_s"] * .40
        duration = metrics[choice]["mean_ttft_s"]
        # Earlier standalone GEMMs, never an observed joint hardware ceiling.
        case = "short_gate_up" if n == 8192 else "tail_pair"
        cpu = next(x for x in diagnostics["cpu"] if x["shape"] == case and x["layout"] == "NT")
        gpu = next(x for x in diagnostics["builds"]["daymm"]["probes"]
                   if x["workload"] == ("gate8" if n == 8192 else "pair32"))
        result[key] = dict(research_choice=choice, new_wins=data["faster_than_incumbent"],
                           measured_s=duration, target_s=target, gap_s=duration-target,
                           dense_tflop=work, effective_tflops=sum(work.values())/duration,
                           required_tflops=sum(work.values())/target,
                           required_rate_ratio=duration/target,
                           standalone_cpu_tflops=2*cpu["m"]*cpu["n"]*cpu["k"]/cpu["median_ms"]/1e9,
                           standalone_gpu_tflops=2*sum(prod(z) for z in gpu["mnk"])/mean(gpu["old_ms"])/1e9)
    return result


if __name__ == "__main__":
    print(json.dumps(decision(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]), indent=2, allow_nan=False))

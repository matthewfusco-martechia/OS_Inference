"""Reconcile the public aggregate. This code cannot approve a measurement."""
from hashlib import sha256
from pathlib import Path
import json

OBSERVED = "076ea5fdea3764dd18d89307b5914297dfa61879d12ba4c2c0d1737756da380a"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def unsigned(x):
    return type(x) is int and x >= 0


def summary(d):
    require(d["decision"] == "hold" and d["guard"] == "sampling" and
            d["postflight"] == "postflight", "wrong decision")
    require(d["event"] is False and d["fallback"] == "unrun" and
            d["phases"] == [0, 1, 2, 3, 12, 13], "no accepted answer")
    for key, expected in (("child_exit", 0), ("supervisor_exit", 1), ("wrapper_exit", 1)):
        require(unsigned(d[key]) and d[key] == expected, "process status")
    require(d["schema"] == 1 and d["ac"] is True and d["swap_delta"] == [0, 0], "scope")
    require(len(d["idle_gpu"]) == 4, "admission")
    for cpu, gpu in d["idle_gpu"] + [d["poststamp_load"]]:
        require(len(cpu) == 2 and all(unsigned(n) and 65 <= n <= 100 for n in cpu)
                and unsigned(gpu) and gpu <= 15, "load")
    before = 0
    peak = 0
    gaps = []
    for t, resident, wired, mapped_resident, mapped_wired, saved in d["samples"]:
        require(all(unsigned(x) for x in (t, resident, wired, mapped_resident,
                                          mapped_wired, saved)), "integer")
        require(mapped_resident <= resident and mapped_wired <= wired, "mapped")
        require(0 < t - before <= 1_500_000, "sample spacing")
        gaps.append(t - before)
        before = t
        estimate = max(wired, resident + max(0, mapped_wired - mapped_resident))
        require(0 < estimate == saved < 12 << 30, "memory estimate")
        peak = max(peak, estimate)
    require(peak == d["observed_peak_bytes"] and len(gaps) == 12 and
            len(d["missed_us"]) == 1 and d["attempted"] == 13, "coverage")
    missed = d["missed_us"][0]
    end = d["reaped_us"]
    require(unsigned(end) and unsigned(missed) and before < missed <= end, "chronology")
    require(d["compiler"] == dict(first_supervisor=1, second_supervisor=0,
            first_commands=13, second_commands=13, repeated_native_objects=6,
            same_program_bytes=True, empty_text_modules=70), "build lineage")
    # A short interval to the later reap never changes the original poll result.
    return dict(decision="hold", valid_samples=len(gaps), maximum_observed_bytes=peak,
                longest_valid_gap_us=max(gaps), last_sample_to_reap_us=end-before,
                miss_to_reap_us=end-missed, verified_answers=0, timing_eligible=False)


def load():
    data = Path(__file__).with_name("observed.json").read_bytes()
    require(sha256(data).hexdigest() == OBSERVED, "changed observation")
    return json.loads(data)


if __name__ == "__main__":
    print(json.dumps(summary(load()), sort_keys=True))

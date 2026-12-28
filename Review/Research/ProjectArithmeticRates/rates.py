"""A deliberately favorable arithmetic sensitivity using recorded GPU medians."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


DOCS = Path(__file__).resolve().parents[2] / "docs/prefill"
AC = "project-cycle2/evidence/ac-02/verified.json"
AC_PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
PINS = {
    AC: "5949a3f609fa9a44cdb68d84d50999c2856ae08508865abe5427e71c825ed246",
    "project-cycle/evidence/hot-01/records/plan.json": "597a29fd1c5bb1539d33f23aa376c83887c9c0559c2f3ecd897de91ec81f45a2",
    "project-cycle/evidence/hot-01/records/trials.jsonl": "42f81032dd5bf0c02a4748e38061c09214ff152dec67caa94fcc354950c75ce8",
    "project-cycle/evidence/collective-01/records/plan.json": "290bca4323a2fc3d09b6866406ac78bfddedf51208698a17a688d5209beb1a6c",
    "project-cycle/evidence/collective-01/records/trials.jsonl": "d9b4faca9743efcd924371d7f4a9c31e4fe3a196f945b0776da3172c33c074e0",
    "project-cycle/evidence/square-01/records/plan.json": "947c025f9d8a583b1e26b6af9632262a2f9c919e053761b888aded02f62d4b3d",
    "project-cycle/evidence/square-01/records/trials.jsonl": "5cc4addee21d6ad6aae0e8b69686925653decb9088b3657fcbd0e5d80e81f2ca",
}
METHODS = {"hot-01": ["helper", "persistent"], "collective-01": ["helper", "collective"],
           "square-01": ["rect", "square"]}
ORDER = [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0]
TRILLION = 10**12


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(key):
    path = DOCS/key
    check(path.is_file() and not path.is_symlink(), "Missing ordinary evidence file")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == PINS[key], "Evidence digest changed")
    return data


def work(n):
    check(n in (8192, 32704), "Unregistered input")
    rows = n-1
    factor = 2*39*rows*5120
    pairs = rows*(rows+1)//2
    attention = 2*39*pairs*40*128
    return dict(proj5120=factor*(2*5120+2*1024+2*17408), down17408=factor*17408,
                qk_chain4096=attention, pv_chain4096=attention)


def trials(study):
    folder = f"project-cycle/evidence/{study}/records/"
    plan = json.loads(read(folder+"plan.json"))
    rows = [json.loads(line) for line in read(folder+"trials.jsonl").splitlines()]
    return plan, rows


def medians(study, plan, rows):
    settings = plan["settings"]
    methods = METHODS[study]
    square = study == "square-01"
    source = plan["msl" if study == "collective-01" else "metal"]
    check(settings["order"] == ORDER and settings["methods"] == methods,
          "Wrong arm mapping or schedule")
    check(len(rows) == len(settings["shapes"]) == (2 if square else 6), "Wrong shape count")
    for row, shape in zip(rows, settings["shapes"]):
        key = shape["name"]
        check(row["device"] == plan["device"] == "Apple M5 Pro"
              and row["ram_bytes"] == plan["ram_bytes"] == 48 << 30
              and row["source"] == source and row["name"] == key, "Changed source or shape")
        outputs = 4096*shape["groups"] if square else shape["tiles"]*shape["m"]*shape["n"]
        ops = 2*outputs*shape["k"]
        check(ops == shape["useful_ops_per_dispatch"]
              and row["checked_words"] == outputs*(22 if square else 20), "Different coverage")
        samples = row["trials"]
        check(len(samples) == 16 and all(len(t) == 3 and all(type(i) is int for i in t)
              and t[0] == arm and 0 < t[1] <= t[2] for t, arm in zip(samples, ORDER)),
              "Missing or reordered GPU times")
        for i, name in enumerate(methods):
            times = sorted(gpu for arm, gpu, _ in samples if arm == i)
            median_ns = Fraction(times[3]+times[4], 2)
            yield key, Fraction(ops, 1000)/median_ns, dict(
                study=study, method=name, source_sha256=source,
                median_gpu_ns=float(median_ns), ops_per_dispatch=ops)


def choose():
    best = {}
    for study in METHODS:
        plan, rows = trials(study)
        if study == "collective-01":
            check(plan["decision"]["ops"] == {str(n): work(n) for n in (8192, 32704)},
                  "Registered prompt counts changed")
        for key, rate, info in medians(study, plan, rows):
            if key in work(8192) and (key not in best or rate > best[key][0]):
                best[key] = (rate, info)
    check(set(best) == set(work(8192)), "Missing rate")
    return best


def estimate(n, controls, rates):
    counts = work(n)
    # Cost is additive. Rates are useful trillion operations per second.
    costs = {k: Fraction(v, TRILLION)/rates[k] for k, v in counts.items()}
    total = sum(costs.values())
    optimistic = Fraction(sum(counts.values()), TRILLION)/max(rates.values())
    means = {}
    for arm in ("original", "current"):
        times = controls["per_document_s"][arm]
        check(len(times) == 4, "Incomplete AC panel")
        means[arm] = sum(Fraction(str(x)) for x in times.values())/4
        check(abs(float(means[arm])-controls["mean_s"][arm]) < 1e-10, "AC mean changed")
    targets = {}
    for pct in (30, 60):
        target = means["original"]*(100-pct)/100
        check(abs(float(target)-controls[f"target{pct}_s"]) < 1e-10, "AC target changed")
        targets[str(pct)] = dict(target_s=float(target), excess_s=float(total-target),
                                 single_fastest_excess_s=float(optimistic-target))
    return dict(useful_ops=counts, by_class_s={k: float(v) for k,v in costs.items()},
                cumulative_s=float(total), single_fastest_s=float(optimistic),
                ac_means_s={k: float(t) for k,t in means.items()}, targets=targets)


def report():
    ac = json.loads(read(AC))
    check(ac["plan"] == AC_PLAN and ac["cache_audits"] == 4 and ac["timed_predictions"] == 1024,
          "Different AC reference")
    chosen = choose()
    rates = {k: r for k,(r,_) in chosen.items()}
    return dict(schema=1, inputs=PINS, ac_plan=AC_PLAN,
                fastest_by_class={k: dict(meta, useful_tops=float(r)) for k,(r,meta) in chosen.items()},
                lengths={str(n): estimate(n, ac["lengths"][str(n)], rates) for n in (8192, 32704)},
                scope="Sum valid work divided by the fastest GPU median rate in each class. "
                      "All other costs free. Neither measured TTFT nor a device limit.")


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))

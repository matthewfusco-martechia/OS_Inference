"""Choose one eligible screen per length and freeze the joint plan before fresh documents.

Run in qwen with the exclusive lock after all screen registrations. Selection
uses only the screening inputs. A slower candidate can enter confirmation to
measure its effect. Promotion always requires the separate held-out results.
"""
from pathlib import Path
import runpy

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here / "ff_run.py"), init_globals={"study": "sync"})
root, require, audit = api["out"], api["require"], api["audit"]


def main():
    require(not any(root.glob("holdout-*.json")), "Holdouts already started")
    require(not any(root.glob("audit-*.json")), "Audits already started")
    report = audit["archive"](root)
    plans = api["read"](root / "plans.json")
    actions = []
    for p in plans:
        n = p["n"]
        group = report["lengths"][str(n)]["screens"]
        prior = p["methods"][1]
        require(group[prior]["status"] == "match", "Control disagrees")
        choices = p["methods"][2:] + p["screens"]
        require(len(choices) == (2 if n == 8192 else 6), "Unexpected number of candidates")
        require(all(group[k]["status"] in ("match", "mismatch") for k in choices), "Incomplete screen")
        valid = [k for k in choices if group[k]["status"] == "match" and group[k]["peak_gib"] < 12
                 and p["env"][k] == p["env"][prior]]
        require(valid, "No eligible candidate")
        chosen = min(valid, key=lambda k: (group[k]["ttft_s"], group[k]["peak_gib"], k))
        if len(p["methods"]) == 3:
            require(p["methods"][2] == chosen, "Changed selection")
        else:
            actions.append(f"select:{n}:{chosen}")
    api["run"](actions + ["export"])
    digest = audit["digest"](api["read"](root / "plans.json"))
    ready = root / "selection.json"
    if ready.exists():
        require(api["read"](ready) == {"pin": digest}, "Plan changed")
    else:
        api["base"].atomic(ready, {"pin": digest})
    api["publish"](ready)
    print("Selected plan digest", digest, flush=True)


if __name__ == "__main__":
    main()

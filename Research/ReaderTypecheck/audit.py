"""Check a redacted reader typecheck against the prior veto and the frozen inventory rules."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

D = Path(__file__).resolve().parent
OLD = D.parent / "ReaderScratch"
PIN = "38839d4c68152a1913bcdf0724b0fa9e99c8247f6cfdcae8dd76755c6da79b19"
BEFORE = "671189f7eee262b00cec7258713d0492469c2b98e9f0d50cf916d7b39d6b12fc"
PROTOCOL = "71173e595f2fc9c4975622bdffaf59c1222e7905ed732a090e28d9d15e4e7fc4"
ROLES = ["untouched", "sham", "cap"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def get(path, pin):
    b = path.read_bytes()
    require(sha256(b).hexdigest() == pin, "public evidence")
    return b


def evidence():
    return json.loads(get(D/"observed.json", PIN))


def integer(n, low=1, high=10**15):
    return type(n) is int and low <= n <= high


def frames(history, scratch):
    require(len(history) == 4, "inventory length")
    if scratch:
        get(OLD/"inventory.py", PROTOCOL)
        original = runpy.run_path(str(OLD/"inventory.py"))
    seen = set()
    for index, frame in enumerate(history):
        keys = {"index", "root", "bases", "seals"}
        require(set(frame) == keys | ({"markers"} if scratch else {"counts", "by_kind"}), "inventory fields")
        root, bases, seals = (frame[k] for k in ("root","bases","seals"))
        require(same(index, frame["index"]) and len(bases) == len(seals) == 3, "position")
        require(all(integer(v) for v in [root]+bases+seals) and len(set([root]+bases+seals)) == 7, "identity")
        if index:
            require(root == before["root"] and bases == before["bases"], "slot identities")
            require([i for i in range(3) if before["seals"][i] != seals[i]] == [index-1]
                    and seals[index-1] not in seen, "inactive slot changed")
        seen.update([root]+bases+seals)
        if scratch:
            require(len(frame["markers"]) == 3, "markers")
            # Opaque ordinal labels preserve equality of the private seals.
            current = dict(version=191, root=f"{root:064x}", completed=index, roles={
                k:dict(base=f"{bases[j]:064x}", seal=f"{seals[j]:064x}", marker=frame["markers"][j])
                for j,k in enumerate(ROLES)})
            original["valid"](current)
            if index:
                original["transition"](prior, current)
            prior = current
        else:
            require(len(frame["by_kind"]) == len(frame["counts"]) == 3, "module rows")
            for i, kinds in enumerate(frame["by_kind"]):
                count = frame["counts"][i]
                require(integer(count,0) and sum(kinds.values()) == count, "module count")
                require(set(kinds) <= {"arm64-clang-ast", "swift-interface-record", "timestamp"}
                        and all(integer(q) for q in kinds.values()), "module class")
                require(("arm64-clang-ast" in kinds) if i < index else not kinds, "population")
                if index and i != index-1:
                    require(before["by_kind"][i] == kinds, "inactive contents")
        before = frame
    if not scratch:
        require(same(history[-1]["by_kind"], [{"arm64-clang-ast":67, "swift-interface-record":38,
                                               "timestamp":1}]*3), "observed inventory")
    return seen


def audit(row):
    veto = json.loads(get(OLD/"observed.json", BEFORE))
    require(not veto["accepted"] and row["previous"] == veto["decision"] == "hold_tmp_inventory", "prior")
    require(same(row["schema"],1) and row["power"] == "AC" and row["hardware"] == "M5 Pro 48 GiB", "device")
    require(row["source_digest"] == veto["source_digest"] and same(row["sources"],7), "sources")
    require(row["roles"] == veto["roles"] == ROLES and row["job"] == "Swift typecheck", "roles")
    require(same(row["commands"],[[role,0,0] for role in ROLES]) and
            same(row["exits"],dict(supervisor=0,wrapper=0,review=0)), "status or diagnostics")
    require(same(row["claims"],dict.fromkeys(
        ["launch","link","model","reuse","timing","stock_acceptance"],False)), "scope")
    require(row["decision"] == "typecheck_only" and same(row["swaps_delta"],[0,0]) and
            integer(row["guards"],14), "in-trial guards")
    require(len(row["cpu"]) == len(row["gpu"]) == 4 and all(integer(g,0,15) for g in row["gpu"]) and
            all(len(t) == 2 and all(integer(v,65,100) for v in t) for t in row["cpu"]), "load")
    w = row["survey"]
    require(same(w, FROZEN_SURVEY) and w["stable_ns"] >= 300_000_000_000 and
            w["wired_pages"][0] > w["limit"] and w["qualifies_for_model"] is False, "model refusal")
    modules = frames(row["module_transitions"], False)
    scratch = frames(row["scratch_transitions"], True)
    require(not modules.intersection(scratch), "overlapping labels")
    return dict(decision=row["decision"], module_files=row["module_transitions"][-1]["counts"],
                roles=ROLES, model=False, permission=False)


FROZEN_SURVEY = {"count":70,"delta":[4,0],"limit":208531,"page_bytes":16384,"peak_gpu":38,"qualifies_for_model":False,"stable_ns":304977671209,"wired_pages":[215973,224346]}


if __name__ == "__main__":
    print(json.dumps(audit(evidence()),sort_keys=True))

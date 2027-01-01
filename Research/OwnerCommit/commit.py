"""Synthetic slot 0 only. No owner installation, artifacts, tokenizer or real reader."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "Research"


def need(ok):
    if not ok:
        raise ValueError("synthetic owner refused")


def read(path, pin):
    data = path.read_bytes()
    need(path.resolve(strict=True) == path and sha256(data).hexdigest() == pin)
    return data


def definitions(path, pin, names, **deps):
    # Import only the selected pinned definitions. No module initialization or data readers.
    tree = ast.parse(read(path, pin), filename=path.name)
    def name(node):
        if isinstance(node, ast.FunctionDef):
            return node.name
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            return node.targets[0].id
    tree.body = [node for node in tree.body if name(node) in names]
    need([name(node) for node in tree.body] == names)
    exec(compile(tree, path.name, "exec"), deps)
    return deps


H = definitions(RESEARCH/"ControlRecovery/history.py",
    "1027654dcb084683e91ef9ca089e771e89bcd0efc24f21f60f7dd9308d36fc2a",
    ["SUMMARY","RULES","MODES","ROW","require","_canonical","_cost"], json=json)
P = definitions(RESEARCH/"ControlRecovery/policy.py", H["RULES"], ["COMPARATOR","ASSESSOR"])
V = definitions(ROOT/"scripts/project/verify.py", P["COMPARATOR"], ["STOPS","score"],
                re=re, workload={"SECRETS":{"other":"987654"}})
assess = definitions(RESEARCH/"PrefixWorker/review.py", P["ASSESSOR"],
                     ["need","digest","assess"], re=re, V=V)["assess"]
raw = read(RESEARCH/"ControlRecovery/observed.json", H["SUMMARY"])
record = json.loads(raw)
control = record["historical"]
cost = H["_cost"](0)
need(control["control"] == 6 and control["natural_stop"] is control["exact"] is True
     and control["historical_state_matched"] is True and control["foreign_detected"] is False
     and control["processed"] == control["length"] == cost["processed"]
     and control["reused"] == cost["reused"] == 0 and control["predictions"] == 28
     and control["active_rows"] == control["length"]+control["predictions"]-1
     and record["reserved_including_donor_and_chat_bytes"][0] == cost["reserved"])
interface = read(RESEARCH/"ScoringBridge/Interface.swift.in",
    "0c8965d87f164623a4f82114e2cf1c8f7e0c1be67e1464bc9907c83db50b5629")
fields = [key.strip() for line in re.findall(r"let (.*?):", interface.decode().split("struct OrchardBScoreInput {")[1].split("}")[0])
          for key in line.split(",")]
wire = H["_canonical"]


def synthetic():
    rows = control["active_rows"]
    active = rows * H["ROW"]
    # Invent every unreported identity, including all tokens and all four hashes.
    x = dict(slot=0, project="orchard", session="agent_b", role="agent_b", prompt="a"*64,
             lookupEnabled=False, reused=0, prefixUsed=0, processed=cost["processed"],
             generated=control["predictions"], activeTokens=rows, activeBytes=active,
             usageDigest="b"*64, auditedRows=rows, auditedDigest="b"*64, width=2048,
             sharedTokens=cost["held"]//H["ROW"], sharedBytes=cost["held"],
             privateTokens=rows, agentPrivateBytes=active, privateBytes=active,
             allocatedBytes=cost["reserved"]-cost["protected"], donorDigest="c"*64,
             ids=list(range(1,control["predictions"]))+[151645])
    need(len(fields)==len(x)==24 and set(fields)==set(x))
    return x


EXPECTED = wire(synthetic())
EXPECTED_TYPES = {key:type(value) for key, value in synthetic().items()}


class DummyDecoder:
    def decode(self, ids, *, skip_special_tokens):
        return "123456" if ids == (list(range(1,28)) if skip_special_tokens
                                  else list(range(1,28))+[151645]) else ""


def _freeze(candidate):
    need(type(candidate) is dict)
    frozen = candidate.copy()
    need(frozen.keys() == EXPECTED_TYPES.keys())
    for key, value in frozen.items():
        need(type(key) is str and type(value) is EXPECTED_TYPES[key])
    frozen["ids"] = frozen["ids"].copy()
    need(all(type(token) is int for token in frozen["ids"]))
    return wire(frozen)


def _score(packet):
    if packet != EXPECTED:
        return False
    x = json.loads(packet)
    event = dict(case=x["role"], length=x["processed"], prompt_sha256=x["prompt"],
                 ids=x["ids"], forced=False, selected_bytes=0, reused=x["reused"],
                 active_tokens=x["activeTokens"], cache_sha256=x["auditedDigest"])
    case = dict(name="agent_b", length=control["length"], sha256="a"*64,
                session="agent_b", field_names=["dummy"], expected=["123456"])
    return assess(event, case, DummyDecoder())["exact"] is True


class Rehearsal:
    """One ephemeral synthetic operation. No grant or external decision interface."""
    def __init__(self):
        self._lock = Lock()
        self._revision = 0
        self._identity = "original"
        self._phase = "new"
        self._withdrawn = False
        self._packet = None

    def _invalidate(self):
        self._revision += 1
        if self._phase != "committed":
            self._phase = "denied"

    def withdraw(self):
        with self._lock:
            self._withdrawn = True
            self._invalidate()

    def change(self, identity):
        need(identity in ("original","other"))
        with self._lock:
            self._identity = identity
            self._revision += 1

    def _current(self, phase):
        return (self._phase == phase and self._identity == "original"
                and self._revision == 0 and not self._withdrawn)

    def score(self, candidate):
        with self._lock:
            if not self._current("new"):
                self._invalidate()
                return False
            self._phase = "scoring"
        try:
            packet = _freeze(candidate)
            correct = _score(packet)
        except BaseException:
            with self._lock:
                self._invalidate()
            raise
        with self._lock:
            if correct is not True or not self._current("scoring"):
                self._invalidate()
                return False
            self._packet = packet
            self._phase = "pending"
            return True

    def close(self, candidate):
        try:
            packet = _freeze(candidate)
        except BaseException:
            with self._lock:
                self._invalidate()
            raise
        with self._lock:
            if not self._current("pending") or packet != self._packet:
                self._invalidate()
                return False
            self._phase = "committed"
            return True

    def summary(self):
        with self._lock:
            return dict(local_commit=self._phase=="committed",withdrawn=self._withdrawn,
                        authorized=False,launch=False,published=False,qualified=False)

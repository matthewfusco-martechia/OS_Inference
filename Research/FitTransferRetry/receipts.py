"""Offline, in-memory natural receipt chain. No inference, file writes or launch authority."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent
SOURCE = HERE/"natural.py"
if sha256(SOURCE.read_bytes()).hexdigest() != "db27198706420f7713a86dbb0ca30e1686a6249ad0473e4e1cdd61d4f3673f16":
    raise ValueError("natural verifier drift")
N = runpy.run_path(str(SOURCE))
X, R, V, require = (N[k] for k in ("X","R","V","require"))
same, pin = X["same"], X["pin"]


def open_chain(repo, trial, tokenizer, data, plan, evidence, binary, binary_sha, outer):
    """The outer digest independently attests the fresh supervisor and binary provenance."""
    require(X["valid"](outer) and X["valid"](binary_sha), "external identity")
    _, source = N["compose_after_replay"](repo, trial, tokenizer, data, plan, evidence)
    doc = X["replay"](data, plan, evidence, tokenizer, stopped=False)
    N["gate"](doc, plan, evidence)
    X["_load"](binary, binary_sha, 512 << 20)
    registration = json.loads(X["_inventory"](data, plan, evidence))
    require(binary_sha != registration["registered_cli"]["k32"], "forced executable")
    ctx = X["_parents"](X["_approval"](registration))[0]
    tok = X["S"]["Study"](tokenizer, (X["BANK"]/X["OPERAND"]/"data",
                                      ctx["operand"]["pin"],ctx["operand"]["evidence"])).tok
    refs = [json.loads(X["_load"](data/f"{i:02}.result.json"))["token_ids"] for i in range(21)]
    X["_inventory"](data, plan, evidence)
    X["_load"](tokenizer, ctx["old"]["inputs"]["tokenizer.json"], 64 << 20)
    return _Chain(ctx, tok, doc, refs, source, binary_sha, outer)


def resources(trace, raw):
    X["L"]["idle"](trace["before"])
    require(len(trace["before"]["cpu_idle_pct"]) == 2
            and min(trace["before"]["cpu_idle_pct"]) >= 65
            and trace["before"]["gpu_busy_pct"] <= 15 and trace["power"] == "AC Power"
            and same(trace.get("swapins"), 0)
            and same(trace["swapouts"], 0) and same(trace["exit"], 0), "admission or exit")
    elapsed = trace["elapsed_ns"]
    require(type(elapsed) is int and 0 < elapsed <= 360_000_000_000, "deadline")
    samples = trace["samples"]
    require(len(samples) >= 2 and trace["startup_observed"] is True, "startup")
    times = [0] + [s["ns"] for s in samples] + [elapsed]
    require(all(type(t) is int for t in times) and all(0 < b-a <= 1_500_000_000
            for a,b in zip(times,times[1:])), "sample gap")
    cb = raw["callback_ns"]
    require(len(cb) == len(raw["token_ids"]) and all(type(t) is int for t in cb)
            and all(a < b for a,b in zip([0]+cb,cb)) and cb[-1] <= elapsed, "callbacks")
    peaks = [s["bytes"] for s in samples] + [raw["resident_bytes"],raw["phys_footprint_peak_bytes"],
                                             raw["fit_probe"]["mlx_peak_bytes"]]
    require(all(type(b) is int and 0 < b < X["LIMIT"] for b in peaks), "memory")
    return max(peaks)


class _Chain:
    def __init__(self, ctx, tok, doc, refs, source, binary, outer):
        N["gate"](doc, doc["plan"], doc["evidence"])
        require(len(refs) == 21 and all(X["O"]["stamp"](ids) == c["state"]["predictions_sha256"]
                for ids,c in zip(refs,doc["cases"],strict=True)), "forced references")
        self.ctx, self.tok, self.doc, self.refs = ctx, tok, doc, refs
        self.binding = dict(design=V["DESIGN"], plan=doc["plan"], evidence=doc["evidence"],
                            phase="natural", source=source, binary=binary, outer=outer)
        self.head = pin(self.binding)
        self.rows, self.peaks, self.failure = [], [], None

    def next_attempt(self):
        i = len(self.rows)
        require(self.failure is None and i < 21, "closed chain")
        name, mode = X["SCHEDULE"][i]
        return dict(previous=self.head, index=i, name=name, mode=mode, **self.binding)

    def collect(self, receipt, digest):
        """Pass an externally pinned private receipt. A rejected attempt closes this chain."""
        expected = self.next_attempt()
        i, name, mode = (expected[k] for k in ("index","name","mode"))
        self.failure = dict(index=i, digest=digest, reason="invalid_receipt")
        require(pin(receipt) == digest and same(expected,receipt["attempt"]), "binding or order")
        self.head = digest
        if "failure" in receipt:
            require(set(receipt) == {"attempt","failure"} and receipt["failure"] in
                    ("load","swap","timeout","memory","interrupted","exit","startup","power"), "failure")
            self.failure["reason"] = receipt["failure"]
            return self.summary()
        require(set(receipt) == {"attempt","trace","result"}, "envelope")
        raw = receipt["result"]
        require(raw["prompt_ids"] is None and raw["text"] is None and "assisted" not in raw,
                "expected redacted native result")
        peak = resources(receipt["trace"],raw)
        route = X["C"]["ROUTE"]
        require(same({k:raw[k] for k in route},route) and raw["forced_evidence"] == self.doc["evidence"]
                and raw["native_active_rows"] == X["N"] + len(raw["token_ids"])-1, "native route")
        prompts = {key:self.ctx["anchor"][key]["prompt"] for key in X["NAMES"]}
        marker = X["S"]["bind"](X["A"]["marker"], PROMPTS=prompts, SCHEDULE=X["SCHEDULE"])
        proof = marker(raw["fit_probe"],name,mode,self.ctx["operand"]["prefill_order"])
        forced = self.doc["cases"][i]
        require(all(same(v,forced["state"][k]) for k,v in proof.items() if k != "mlx_peak_bytes"),
                "operand drift")
        row = dict(index=i,name=name,mode=mode,assisted=False,reuse=raw["reused_tokens"],
                   finish=raw["finish"],token_ids=raw["token_ids"],forced_ids=self.refs[i],
                   active_kv=raw["active_kv"])
        R["natural"](self.ctx,self.tok,forced,row)
        if mode == "shadow":
            require(same(row["active_kv"],self.rows[-1]["active_kv"]), "shadow drift")
        if i == 20:
            R["check_panel"](self.ctx,self.tok,self.doc,self.rows+[row])
        self.rows.append(json.loads(X["encode"](row)))
        self.peaks.append(peak)
        self.failure = None
        return self.summary()

    def summary(self):
        complete = len(self.rows) == 21 and self.failure is None
        spent = len(self.rows) + int(self.failure is not None)
        return dict(complete=complete, spent=spent, pending=list(range(spent,21)),
                    first_failure=self.failure, head=self.head, peak_bytes=max(self.peaks,default=None),
                    transfer_correct=6 if complete else None, transfer_fields=32 if complete else None,
                    launch_allowed=False, timing_eligible=False)

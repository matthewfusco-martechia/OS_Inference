"""Offline only. Inert transports report their names. Predictions are archived."""
from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shlex
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"launch.py"))
check,digest = L["require"],L["digest"]


def simulated(data,index):
    # These numbers are made up for CPU tests. They never qualify a real child.
    job = L["prepare"](data,index)
    t = job["ticket"]
    key = dict(device=1,reader=2,profile=3,lease=4,generation=5,ledger=6,request=100+index,route=8)
    call = {k:t[k] for k in ("host","power","checkpoint","tokenizer","execution","plan","prompt",
                              "ram","n","width","out","reused","page")}
    call.update(key,kv=2560<<20,reserve=2560*46080,ceiling=(12<<30)-1,
                authorized=True,serialized=True,fallback=True,replay=True,
                thermal=True,pressure=True,loaded=True,forced=True)
    result = dict(call=call)
    now = time.monotonic_ns()
    for arm,route,scratch in (("original",8,1280),("current",9,1536)):
        spec = data["plan"]["variants"][str(t["n"])][arm]
        result[arm] = dict(key,route=route,id=route,allocated=t["allocated"],
                           contract=digest(dict(ticket=digest(t),call=call)),
                           build=spec["build"],binary=spec["binary"],config=digest(spec),
                           reservedPrompt=t["prompt"],reservedConfig=t[arm],
                           issued=now,expires=now+60_000_000_000,zero=511^(1|2|16|32),
                           costs=[[1,8<<30,1],[2,256<<20,2],[3,64<<20,16],[route,scratch<<20,32]])
    return result


class FixtureOwner:
    fixture = True

    def __init__(self,data,index):
        self.grant = simulated(data,index)
        self.ticket = digest(L["prepare"](data,index)["ticket"])
        self.active = self.attempted = self.spent = self.revoked = False

    @contextmanager
    def hold(self,ticket):
        check(ticket==self.ticket and not self.attempted,"wrong or reused ticket")
        self.attempted = self.active = True
        try:
            yield self.grant
        finally:
            self.active = False

    def held(self,ticket,claim):
        return (ticket==self.ticket and self.active and not self.revoked
                and claim==digest(self.grant))

    def consume(self,ticket,claim):
        if self.spent or not self.held(ticket,claim):
            return False
        self.spent = True
        return True


def stub(build,marker):
    message = json.dumps(dict(inert=True,build=build,marker=marker),separators=(",",":"))
    return ("#!/bin/sh\nprintf '%s\\n' "+shlex.quote(message)+"\n").encode()


class Inert:
    """No checkpoint, tokenizer, GPU calls or access to a real engine."""
    fixture = True

    def __init__(self,data):
        self.data = data
        self.receipt = None
        self.invocations = 0

    def run(self, job, spawn):
        t = job["ticket"]
        row = deepcopy(self.data["entries"][t["name"]])
        # Synthetic prompt bytes cannot be confused with the recorded prompt.
        # Exercise the original argument order, ID-file and executable guards.
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp)
            binary = path/"inert"
            spec = self.data["plan"]["variants"][str(t["n"])][job["arm"]]
            marker = row["row"]["marker"]
            payload = stub(spec["build"],marker)
            binary.write_bytes(payload)
            binary.chmod(0o700)
            ids = path/"ids.json"
            ids.write_text(json.dumps([0]*t["n"],separators=(",",":")))
            tag, pin = [sha256(x.read_bytes()).hexdigest() for x in (ids,binary)]
            check(tag!=t["prompt"] and pin!=spec["binary"],"fixture collision")
            def issue(launch):
                self.invocations += 1
                return spawn(launch)
            guard = self.data["driver"]["Boundary"](binary,pin,t["n"],tag,issue,lambda:None)
            # Unchanged compare.run wait4 loop, private stdout in this folder.
            compare = runpy.run_path(str(L["S"]/"compare.py"))
            run = compare["run"]
            run.__globals__.update(subprocess=guard,tempfile=SimpleNamespace(
                TemporaryFile=lambda:tempfile.TemporaryFile(dir=tmp)))
            observed = run([binary,"probe",ids,"--max-tokens","64","--kv-bits","4"])
            check(guard.used and observed["inert"] is True and
                  observed["build"]==job["spec"]["build"] and observed["marker"]==marker,"stub")
            self.receipt = dict(build=observed["build"],inert_binary=pin,synthetic_prompt=tag)
        return row


def replay(full=False):
    data = L["setup"]()
    rows = []
    with data["policy"]() as policy:
        for i,name in enumerate(data["plan"]["schedule"]):
            if name.startswith("audit-"):
                continue
            host, transport = FixtureOwner(data,i), Inert(data)
            r = L["attempt"](data,policy,i,opt_in=True,owner=host,driver=transport)
            check(r["status"]=="verified" and r["fixture"] and r["spawn_attempts"]==1
                  and not host.active and host.spent and not r["live_eligible"],"failed CPU slot "+str(i))
            rows.append(dict(r,transport=transport.receipt))
    result = dict(scope="CPU fixtures and archived observations only",launch_live=False,
                  timed_slots=len(rows),separate_archived_dictionary_audits=4,
                  stub_launches=sum(r["spawn_attempts"] for r in rows),
                  archived_prediction_ids=sum(len(r["observed"]["token_ids"]) for r in rows),
                  counts={k:sum(r["observed_path"]==k for r in rows)
                          for k in ("ref","m5extended","m5attnl")})
    if full:
        result["receipts"] = rows
    return result


if __name__=="__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("--receipts",action="store_true")
    print(json.dumps(replay(a.parse_args().receipts),indent=2,sort_keys=True,allow_nan=False))

"""Isolated binding of the reviewed socket observer to one natural AC request."""
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns, sleep, time_ns
from types import FunctionType, SimpleNamespace
import os
import runpy
import subprocess
import threading

HERE = Path(__file__).resolve().parent
PINS = {"ProjectBackendObserver/observer.py":"48986da7f6ae1d6f4add010c0af6ec9992f709dde0c2d832eb76371a715685d3",
        "ProjectBackendObserver/replay.py":"42233fdc8122af86a30fca43533a6d0b0c929927387b2a974e4377e08651d36f",
        "ProjectBackendClocks/wire.py":"f679aa308195c1619084f47e52c9bd51345a65498ed8164aaabc981581e3d2c2",
        "ProjectTimedState/study.py":"b94b2be873e89fd4c0e855db27679e0aaff5bc75be67b0ce9d2d56606f2ab584"}
for key,pin in PINS.items():
    f = HERE.parent/key
    if f.resolve()!=f or sha256(f.read_bytes()).hexdigest()!=pin:
        raise ValueError("observer dependency")
T = runpy.run_path(str(HERE.parent/"ProjectTimedState/study.py"))
O = runpy.run_path(str(HERE.parent/"ProjectBackendObserver/observer.py"))
R,W = O["R"],O["W"]
check, positive, sha = R["require"],R["positive"],R["sha"]
same = T["same"]
NS = 10**9
TTL = T["TTL"] * NS
STOPS = W["STOPS"]


def bind(f, **kw):
    new = FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)
    new.__kwdefaults__ = f.__kwdefaults__
    return new


def contract(j,mode):
    # No backend slot or public backend score is repurposed for an AC request.
    check(mode=="natural" and j["arm"] in ("original","current") and
          j["prompt_sha256"]==T["ENTRIES"][j["archive"]]["row"]["prompt_sha256"],"AC input")
    return dict(schema=1,archive=T["S"]["AC"],index=j["index"],route=j["route"],
                arm=j["arm"],binary=j["binary"],n=j["n"],prompt_sha256=j["prompt_sha256"],
                policy=mode,limit=64,timeout_ns=TTL)


def replay(r,j,decode,wire_sha=None):
    expected = contract(j,"natural")
    same({k:r[k] for k in expected},expected,"wire contract")
    keys = set(expected)|{"status","elapsed_ns","returncode"}
    check(positive(r["elapsed_ns"]) and (wire_sha is None or T["sha"](wire_sha)),"duration")
    if r["status"]!="ok":
        check(r["status"] in W["FAIL"] and set(r)==keys|{"received"}
              and type(r["received"]) is int and 0<=r["received"]<=64,"failed record")
        if r["status"]=="spawn":
            check(r["returncode"] is None and r["received"]==0 and wire_sha in (None,sha(b"")),"spawn")
        else:
            check(type(r["returncode"]) is int and (r["status"]!="timeout" or r["elapsed_ns"]>=TTL)
                  and (r["status"]!="exit" or r["returncode"]!=0),"terminal exit")
        return dict(outcome="unknown",received=r["received"],issues=[r["status"]])
    check(set(r)==keys|set("ready_ns go_ns visible_ns events engine_drain_ns host_drain_ns cache_rows answer_sha256 tokens_sha256".split())
          and type(r["returncode"]) is int and r["returncode"]==0 and r["elapsed_ns"]<TTL,"wire fields")
    go,seen = r["go_ns"],r["host_drain_ns"]
    check(all(positive(x) for x in (r["ready_ns"],go,seen,r["engine_drain_ns"],r["cache_rows"]))
          and r["ready_ns"]<=go<seen<=r["elapsed_ns"],"wire timestamps")
    lines = [f'R {j["arm"]} natural {j["n"]} {j["prompt_sha256"]}\n']
    ids,first,engine,host,visible,answer = [],None,0,go,None,""
    check(type(r["events"]) is list and 1<=len(r["events"])<=64,"event count")
    for i,event in enumerate(r["events"]):
        check(type(event) is list and len(event)==4,"event")
        token,t,h,decoded = event
        check(type(token) is int and 0<=token<151936 and (not ids or ids[-1] not in STOPS)
              and positive(t) and positive(h) and engine<t<=h-go and host<=h,"arrival")
        lines.append(f"I {i} {token} {t}\n")
        ids.append(token)
        first,engine,host = first or t,t,h
        if token in STOPS:
            check(decoded is None,"stop was rendered")
        else:
            check(positive(decoded) and decoded>=h,"decode time")
            answer = decode(ids.copy())
            if visible is None and answer.partition("\ufffd")[0].strip():
                visible = decoded
            host = decoded
    count,stopped = len(ids),ids[-1] in STOPS
    check(stopped or count==64,"truncated")
    same(visible,r["visible_ns"],"visibility")
    check(r["tokens_sha256"]==T["long"]["compare"]["fingerprint"](ids)
          and r["answer_sha256"]==W["seal_text"](answer) and r["cache_rows"]==j["n"]+count-1
          and host<=seen and engine<=r["engine_drain_ns"]<=seen-go,"drain")
    lines.append(f'D {count} {r["engine_drain_ns"]} {r["cache_rows"]}\n')
    if wire_sha is not None:
        check(sha("".join(lines).encode())==wire_sha,"frame identity")
    adapter = SimpleNamespace(decode=lambda data,skip_special_tokens:decode(data))
    grade = T["long"]["score"](adapter,ids,j["seed"])
    ref = T["ENTRIES"][j["archive"]]["row"]
    errors = []
    if ids!=natural(ref["token_ids"]):
        errors.append("different_predictions")
    if any(grade[k]!=ref[k] for k in ("exact_answer","correct_positions")):
        errors.append("score_drift")
    ok = grade["exact_answer"] and visible is not None
    outcome = ("correct_stop" if ok else "wrong_stop") if stopped else ("capped_exact" if ok else "capped_wrong")
    parent = dict(id=r["events"][0][2],visible=visible,answer=host,stop=host if stopped else None,
                  correct=host if stopped and ok else None)
    return dict(outcome=outcome,received=count,issues=errors,correct_positions=grade["correct_positions"],
                exact=grade["exact_answer"],engine_ttft_ns=first,engine_last_ns=engine,
                engine_stop_ns=engine if stopped else None,engine_return_ns=r["engine_drain_ns"],
                launch_to_ready_ns=r["ready_ns"],go_ns=go,launch_to_wire_drain_ns=seen,
                **{f"{label}_to_{event}_ns":None if t is None else t-offset
                   for label,offset in (("launch",0),("prepared",go)) for event,t in parent.items()})


def natural(ids):
    return ids[:next((i+1 for i,t in enumerate(ids) if t in STOPS),64)]


# Adapters receive a fresh global dictionary. Do not change original module objects.
failed = bind(W["failed"],contract=contract)
observe = bind(W["observe"],contract=contract,replay=replay,failed=failed,TIMEOUT=TTL)


class Child(O["Group"]):
    """Serialize wait4 across delivery and sampler threads. Darwin reports bytes."""
    peak_rss = None

    def poll(self):
        with self.lock:
            if self.child.returncode is None:
                pid,code,usage = os.wait4(self.child.pid,os.WNOHANG)
                if pid:
                    self.exit_seen_ns = monotonic_ns()-self.start
                    self.peak_rss = usage.ru_maxrss
                    self.child.returncode = os.waitstatus_to_exitcode(code)
            return self.child.returncode

    def wait(self):
        deadline = monotonic_ns()+O["REAP"]
        while (code:=self.poll()) is None:
            if monotonic_ns()>=deadline:
                raise subprocess.TimeoutExpired("natural",O["REAP"]/NS)
            sleep(.005)
        self.ended=time_ns()
        self.stop.set()
        return code


def collect(command,env,j,mark,decode,base,idle,cancel,tmp):
    # Save only redacted stdout counters and validate stderr before retaining it.
    groups=[]
    def group(*args):
        groups.append(Child(*args))
        return groups[-1]
    with (tmp/"stdout").open("xb") as out,(tmp/"stderr").open("xb") as err:
        def spawn(cmd,**kw):
            return subprocess.Popen(cmd,**dict(kw,stdout=out,stderr=err))
        sub = SimpleNamespace(Popen=spawn,DEVNULL=subprocess.DEVNULL,
                              SubprocessError=subprocess.SubprocessError,TimeoutExpired=subprocess.TimeoutExpired)
        capture = bind(O["collect"],SLOTS={j["index"]:j},W=dict(W,failed=failed,observe=observe),
                       R=dict(R,check_clock=replay),Group=group,subprocess=sub)
        item = capture(command,env,dict(j,policy="natural",blocked=False),mark,decode,base,idle,cancel)
    return item,groups[0].peak_rss if groups else None

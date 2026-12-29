"""Observation and veto at the two frontiers of a single supervised natural request."""
from hashlib import sha256
from pathlib import Path
import re
import runpy
from time import monotonic_ns

HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectNaturalState/study.py":"982250ea90c4c3ff7329905320a954191b60e6dd05353534aecd9e52b7912640",
    "ProjectBoundedRoute/route.py":"9e4191dbf2b9ffd76aa05ffc89995b3bbddcaea7440ad0a3dda759b40e25ad66",
}


def pinned(name):
    p = HERE.parent/name
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=PINS[name]:
        raise ValueError("changed parent "+name)
    return runpy.run_path(str(p))


N,B = (pinned(name) for name in PINS)
C,O,R,T,check,same,enc,digest = (N[k] for k in ("C","O","R","T","check","same","enc","digest"))
PAGE,ROW,CHAT,LIMIT = (B[k] for k in ("PAGE","ROW","CHAT","STOP"))
RAM = 48 << 30
SHARDS = [5354381380,2953517136]
MAPPED = sum(B["mapping"](SHARDS))
POLICY = dict(process_exclusive=LIMIT,host_inclusive=LIMIT,kv_inclusive=2560<<20,
              protected_chat=CHAT,pressure_min_pct=32,require_free_kv=True,max_sample_ns=500_000_000,
              ram=RAM,page=PAGE,shards=SHARDS,mapped=MAPPED)
check(MAPPED==8307916800 and CHAT==117964800 and PAGE==16384 and ROW==46080,"unexpected profile")


def uint(value, maximum=(1<<63)-1):
    check(type(value) is int and 0<=value<=maximum,"counter domain")
    return value


def amount(j):
    n=j["n"]
    check(type(n) is int and n in (8192,32704),"unregistered shape")
    pitch=(n+64+511)//512*512+1024
    check(uint(j["pitch"])==pitch and uint(j["allocated"])==pitch*ROW,"wrong physical pitch")
    return pitch*ROW


def evaluate(j, sample, base, age, ready):
    """A known shortfall can veto a trial. No observation can establish a sufficient bound."""
    check(type(ready) is bool and type(sample) is dict and
          set(sample)=={"pages_free","pressure_pct","power_ac","swapouts","columns"},"sample shape")
    kv=amount(j)
    check(type(sample["power_ac"]) is bool and (sample["columns"] is not None)==ready,"observation site")
    measured=R["estimate"](sample["columns"]) if ready else 0
    free=uint(sample["pages_free"],RAM//PAGE)*PAGE
    history=uint(j["observed_veto"])
    check(history>0,"unknown history")
    # The fresh reader has no CLI KV at READY. Its mapped pages can already be
    # in the process estimator. Never add mapping to resident or KV to history.
    process=max(history,max(MAPPED,measured)+kv)
    host=process+CHAT
    problems = []
    if not sample["power_ac"]: problems.append("power")
    if uint(sample["swapouts"])!=uint(base): problems.append("swap")
    if uint(sample["pressure_pct"],100)<POLICY["pressure_min_pct"]: problems.append("pressure")
    if free<kv+CHAT: problems.append("free_kv")
    if uint(age)>POLICY["max_sample_ns"]: problems.append("stale")
    if kv+CHAT>POLICY["kv_inclusive"]: problems.append("kv")
    if process>=POLICY["process_exclusive"]: problems.append("process")
    if host>POLICY["host_inclusive"]: problems.append("protected_host")
    return dict(issues=problems,process_observed_bytes=measured if ready else None,
                process_floor_bytes=process,process_margin_bytes=LIMIT-1-process,
                host_floor_bytes=host,host_margin_bytes=LIMIT-host,
                kv_bytes=kv,kv_with_chat_bytes=kv+CHAT,
                free_pages_minus_future_kv_bytes=free-kv-CHAT,
                scratch_bound_bytes=None,host_bound_bytes=None,dispatch_allowed=False)


def parse_host(vm,pressure,power,columns):
    def one(pattern,text):
        found=re.findall(pattern,text,re.M)
        check(len(found)==1,"missing or ambiguous system counter")
        return int(found[0])
    check(one(r"page size of (\d+) bytes",vm)==PAGE,"page size")
    check(power in ("AC Power","Battery Power"),"unavailable power state")
    return dict(pages_free=one(r"^Pages free:\s*(\d+)\.\s*$",vm),
                swapouts=one(r"^Swapouts:\s*(\d+)\.\s*$",vm),
                pressure_pct=one(r"^System-wide memory free percentage:\s*(\d+)%\s*$",pressure),
                power_ac=power=="AC Power",columns=columns)


def measure(pid):
    """Only called within the coordinator's locked experiment. Never serialize utility output."""
    read=O["sysread"]
    columns=None if pid is None else O["counters"](
        read("/usr/bin/footprint","-p",str(pid),"-f","bytes","--swapped","--wired"))
    power=read("/usr/bin/pmset","-g","batt").splitlines()[0].split("'")[1]
    pressure=read("/usr/bin/memory_pressure","-Q")
    return parse_host(read("/usr/bin/vm_stat"),pressure,power,columns)


class Gate:
    """Own exactly one fresh job. Retire the opportunity even on an ambiguous GO write."""
    def __init__(self,j,base,marker,revalidate):
        self.j,self.base,self.revalidate = j,base,revalidate
        self.proof=dict(binding=digest(enc([j,marker])),base=uint(base),pre=None,ready=None,
                        send_ns=None,sent_ns=None)
        self.phase="new"

    def inspect(self,origin,pid,check_lane):
        ready=pid is not None
        site="ready" if ready else "pre"
        check(self.phase==("spawn" if ready else "new"),"duplicate observation")
        self.phase="burned"
        start=monotonic_ns()-origin
        raw=measure(pid)
        self.revalidate()
        live=check_lane()
        tick=monotonic_ns()-origin
        report=evaluate(self.j,raw,self.base,tick-start,ready)
        self.proof[site]=dict(begin_ns=start,end_ns=tick,raw=raw,live=live,report=report)
        check(live is True and not report["issues"],"live budget veto")
        if not ready:
            self.phase="spawn"

    def observe(self,proc,wire,start,slot,mode,decode,*,cancelled,safe):
        check(self.phase=="spawn" and slot==self.j and mode=="natural","wrong paused child")
        original_pid=proc.pid
        gate=self

        class Channel:
            def __getattr__(self,k):
                return getattr(wire,k)

            def sendall(self,raw):
                # The original observer calls here once, only after the exact
                # READY frame, including the arm, length and prepared-ID hash.
                check(raw==b"G","unexpected send")
                def live():
                    return proc.poll() is None and proc.pid==original_pid and not cancelled() and safe()
                gate.inspect(start,original_pid,live)
                proof=gate.proof
                check(live(),"withdrawn")
                now=monotonic_ns()-start
                check(now-proof["ready"]["begin_ns"]<=POLICY["max_sample_ns"] and now<C["TTL"],"expired")
                proof["send_ns"]=now
                wire.sendall(raw)
                proof["sent_ns"]=monotonic_ns()-start

        return C["observe"](proc,Channel(),start,slot,mode,decode,cancelled=cancelled,safe=safe)


def validate(j,marker,proof,event):
    """Recompute both decisions and check where they fall on the original supervisor clocks."""
    check(set(proof)=={"binding","base","pre","ready","send_ns","sent_ns"} and
          proof["binding"]==digest(enc([j,marker])),"stale request evidence")
    seen=True
    for site in ("pre","ready"):
        point=proof[site]
        if point is None:
            seen=False
            continue
        check(seen and set(point)=={"begin_ns","end_ns","raw","live","report"} and
              type(point["live"]) is bool and uint(point["begin_ns"])<uint(point["end_ns"]),"check order")
        result=evaluate(j,point["raw"],proof["base"],point["end_ns"]-point["begin_ns"],site=="ready")
        same(point["report"],result,"changed live decision")
        seen=point["live"] and not result["issues"]
    send,sent=proof["send_ns"],proof["sent_ns"]
    pre,r=proof["pre"],proof["ready"]
    if send is not None:
        check(seen and r["end_ns"]<=uint(send)<=r["begin_ns"]+POLICY["max_sample_ns"] and
              send<C["TTL"] and (sent is None or send<=uint(sent)),"invalid GO")
    else:
        check(sent is None,"absent GO")
    if event is None:
        return
    c=event["clock"]
    check(pre and pre["live"] and not pre["report"]["issues"] and
          pre["end_ns"]+c["elapsed_ns"]<=event["collect_ns"],"unexplained spawn")
    if r:
        check(0<r["end_ns"]<=c["elapsed_ns"],"ready lifetime")
    if send is not None:
        check(send<=c["elapsed_ns"] and (sent is None or sent<=c["elapsed_ns"]),"send lifetime")
    if send is None:
        check(c["status"]!="ok" and c["received"]==0,"delivery on refusal")
        if r:
            hello=f'R {j["arm"]} natural {j["n"]} {j["prompt_sha256"]}\n'.encode()
            check(event["wire_sha256"]==digest(hello),"denied request sent payload")
    if c["status"]=="ok":
        check(sent is not None and c["go_ns"]<=r["begin_ns"] and sent<=c["events"][0][2]
              and all(t<=host-send for _,t,host,_ in c["events"])
              and c["engine_drain_ns"]<=c["host_drain_ns"]-send,"GO timing")

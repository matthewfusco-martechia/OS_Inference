"""A local-socket observer, not a launcher. All exported times are offsets in ns."""
from hashlib import sha256
from pathlib import Path
import re
import runpy
import socket
import time

HERE = Path(__file__).resolve().parent
QUALITY = "10eb2dc02da10a54888647da566950705c9916a7f607222d77035040b2a1d43d"
path = HERE.parent/"ProjectBackendQuality/review.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=QUALITY:
    raise ValueError("quality reader drift")
Q = runpy.run_path(str(path))
BUNDLE = Q["BUNDLE"]
CLOCKS = {"original":"DispatchTime.uptimeNanoseconds","mlx":"perf_counter_ns",
          "llama":"std::chrono::steady_clock (ns)"}
STOPS = (151643,151645)
TIMEOUT = 1500*10**9
FAIL = ("timeout","cancelled","guard","exit","wire","observer","spawn")


def inventory(bank=Q["BANK"]):
    data = Q["read"](bank)
    Q["analyze"](data)
    return {i:data[f"backends/{i:02}.json"] for i,(_,_,_,arm) in enumerate(Q["SCHEDULE"]) if arm in CLOCKS}


# Preload immutable slot identities before a caller can start a timed child.
SLOTS = {index:Q["fingerprint"](row) for index,row in inventory().items()}


def check(ok):
    if not ok:
        raise ValueError("clock contract")


def positive(value):
    return type(value) is int and value>0


def contract(slot,policy):
    check(policy in ("natural","forced") and slot["arm"] in CLOCKS)
    check(Q["fingerprint"](slot)==SLOTS.get(slot["index"]))
    return dict(schema=1,archive=BUNDLE,index=slot["index"],n=slot["n"],task=slot["task"],arm=slot["arm"],
                prompt_sha256=slot["prompt_sha256"],policy=policy,limit=64,timeout_ns=TIMEOUT,
                units="ns",engine_clock=CLOCKS[slot["arm"]],engine_origin="after GO, before prompt processing",
                host_clock="time.monotonic_ns",host_origin="immediately before process launch")


def options(policy,fd):
    check(policy in ("natural","forced") and type(fd) is int and fd>2)
    return dict(OS_BACKEND_CLOCKS=policy,OS_BACKEND_EVENT_FD=str(fd))


def render(decode,ids):
    text = decode(list(ids))
    check(type(text) is str)
    return text, bool(text.partition("\ufffd")[0].strip())


def seal_text(text):
    return sha256(text.strip().encode()).hexdigest()


def failed(slot,policy,reason,elapsed_ns,code,observed):
    """Retain the failed attempt and cost, discarding untrusted payloads."""
    check(reason in FAIL)
    return dict(contract(slot,policy),status=reason,elapsed_ns=elapsed_ns,returncode=code,received=observed)


def observe(proc,wire,started_ns,slot,policy,decode,*,cancelled=lambda:False,safe=lambda:True):
    """Own the connected parent socket and reap a direct child. No subprocess is created here.

    started_ns is the parent's time.monotonic_ns() immediately before Popen.
    Use a preloaded common tokenizer and quick, nonblocking guard callbacks.
    """
    def elapsed():
        return time.monotonic_ns()-started_ns

    class Halt(Exception):
        pass

    def poll():
        if cancelled():
            return "cancelled"
        if elapsed()>=TIMEOUT:
            return "timeout"
        if not safe():
            return "guard"
        return None

    rows,pre,answer,stopped = [],[],"",False
    ready = go = drain = observed = cursor = None
    status = "observer"
    try:
        meta = contract(slot,policy)
        expected = f"R {slot['arm']} {policy} {slot['n']} {slot['prompt_sha256']}".encode()
        buf = b""
        wire.settimeout(.05)
        while True:
            why = poll()
            if why:
                raise Halt(why)
            try:
                chunk = wire.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                check(not buf)
                while proc.poll() is None and not (why:=poll()):
                    time.sleep(.01)
                status = why or poll() or ("exit" if proc.returncode!=0 else "wire" if drain is None else "ok")
                break
            buf += chunk
            while b"\n" in buf:
                if why:=poll():
                    raise Halt(why)
                line,buf = buf.split(b"\n",1)
                t = elapsed()
                check(len(line)<=112 and drain is None)
                if ready is None:
                    check(line==expected and not buf)
                    ready,go = t,elapsed()
                    wire.sendall(b"G")
                    continue
                if line.startswith(b"I "):
                    check(re.fullmatch(rb"I \d{1,2} \d{1,6} \d{1,18}",line))
                    seq,token,ns = map(int,line.split()[1:])
                    check(seq==len(rows)<64 and 0<=token<151936 and (not stopped or policy=="forced"))
                    check(ns>(rows[-1][1] if rows else 0))
                    stopped = stopped or token in STOPS
                    decoded = None
                    if not stopped:
                        pre.append(token)
                        answer,visible = render(decode,pre)
                        decoded = elapsed()
                        if visible and "visible_ns" not in meta:
                            meta["visible_ns"] = decoded
                    rows.append([token,ns,t,decoded])
                else:
                    check(re.fullmatch(rb"D \d{1,2} \d{1,18} (-1|\d{1,5})",line))
                    count,drain,cursor = map(int,line.split()[1:])
                    check(count==len(rows))
                    observed = t
            check(len(buf)<=112)
    except Halt as reason:
        status = reason.args[0]
    except (ValueError,OSError,KeyError,TypeError):
        status = "wire"
    except Exception:
        status = "observer"
    finally:
        try:
            wire.close()
        finally:
            if proc.poll() is None:
                proc.kill()
            code = proc.wait()
    spent = elapsed()
    if status=="ok" and spent>=TIMEOUT:
        status = "timeout"
    if status!="ok":
        return failed(slot,policy,status,spent,code,len(rows))
    record = dict(meta,status="ok",elapsed_ns=spent,returncode=code,ready_ns=ready,go_ns=go,
                  events=rows,engine_drain_ns=drain,host_drain_ns=observed,cache_rows=cursor,
                  answer_sha256=seal_text(answer),tokens_sha256=Q["fingerprint"]([r[0] for r in rows]))
    record.setdefault("visible_ns",None)
    try:
        replay(record,slot,decode)
    except Exception:
        return failed(slot,policy,"wire",spent,code,len(rows))
    return record


def replay(record,slot,decode):
    """Validate one receipt against the registered slot and the same prefix decoder."""
    meta = contract(slot,record["policy"])
    check(all(type(record[k]) is type(v) and record[k]==v for k,v in meta.items()))
    spent,code,policy = record["elapsed_ns"],record["returncode"],record["policy"]
    check(positive(spent))
    common = set(meta)|{"status","elapsed_ns","returncode"}
    outcome = dict(index=slot["index"],arm=slot["arm"],n=slot["n"],task=slot["task"],
                   policy=policy,status=record["status"],elapsed_ns=spent,success=False,
                   energy_j=None,observed_peak_bytes=None,user_display_ns=None,capacity_per_min=None)
    if record["status"]!="ok":
        status = record["status"]
        check(set(record)==common|{"received"} and status in FAIL and
              type(record["received"]) is int and 0<=record["received"]<=64)
        check((code is None and record["received"]==0) if status=="spawn" else type(code) is int)
        check(status!="exit" or code!=0)
        check(status!="timeout" or spent>=TIMEOUT)
        return outcome
    check(set(record)==common|{"ready_ns","go_ns","events","engine_drain_ns","host_drain_ns",
                               "cache_rows","tokens_sha256","answer_sha256","visible_ns"})
    check(type(code) is int and code==0 and spent<TIMEOUT)
    ready,go = record["ready_ns"],record["go_ns"]
    check(positive(ready) and positive(go) and ready<=go)
    rows = record["events"]
    check(type(rows) is list and 0<len(rows)<=64)
    ids,first_stop,visible,text = [],None,None,""
    engine,host = 0,go
    for i,event in enumerate(rows):
        check(type(event) is list and len(event)==4)
        t,ns,observed,decoded = event
        check(type(t) is int and 0<=t<151936 and positive(ns) and ns>engine and
              positive(observed) and observed>=host and ns<=observed-go)
        ids.append(t)
        engine,host = ns,observed
        if first_stop is None and t in STOPS:
            first_stop = i
        if first_stop is None:
            check(positive(decoded) and decoded>=host)
            text,shown = render(decode,ids)
            if visible is None and shown:
                visible = decoded
            host = decoded
        else:
            check(decoded is None and (policy=="forced" or i==first_stop))
    check(len(ids)==64 if policy=="forced" or first_stop is None else len(ids)==first_stop+1)
    check(record["tokens_sha256"]==Q["fingerprint"](ids) and record["answer_sha256"]==seal_text(text)
          and type(visible) is type(record["visible_ns"])
          and visible==record["visible_ns"])
    edge,seen = record["engine_drain_ns"],record["host_drain_ns"]
    check(positive(edge) and positive(seen) and edge>=engine and host<=seen<=spent and edge<=seen-go)
    cursor = record["cache_rows"]
    high = slot["n"]+len(ids)
    check(type(cursor) is int and cursor in {"original":(-1,),"mlx":(high-1,high),"llama":(high-1,)}[slot["arm"]])
    expected = slot["expected"]
    exact = text.split()==expected
    found = [text.strip()] if len(expected)==1 else re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    anchor = slot["token_ids"]
    stop = next((j for j,t in enumerate(anchor) if t in STOPS),63)
    match = ids==(anchor if policy=="forced" else anchor[:stop+1])
    terminal = rows[first_stop] if first_stop is not None else rows[-1]
    # Terminal receipt includes processing the answer. For a non-stop cap,
    # wait for decoding the last prefix. All host subtractions stay local.
    finish = terminal[3] if terminal[3] is not None else terminal[2]
    success = exact and first_stop is not None and visible is not None
    outcome.update(success=success,
                   exact=exact,correct_positions=sum(x==y for x,y in zip(expected,found)),
                   positional=sum(x==y for x,y in zip(expected,text.split())),
                   ids=len(ids),archived_ids_match=match,stop_index=first_stop,
                   engine_ttft_ns=rows[0][1],engine_last_id_ns=engine,engine_drain_ns=edge,
                   engine_stop_ns=None if first_stop is None else terminal[1],
                   launch_to_id_ns=rows[0][2],launch_to_visible_ns=visible,launch_to_answer_ns=finish,
                   launch_to_correct_ns=finish if success else None,
                   prepared_to_id_ns=rows[0][2]-go,prepared_to_visible_ns=None if visible is None else visible-go,
                   prepared_to_answer_ns=finish-go,launch_to_host_drain_ns=seen)
    return outcome


def panel(records,decode,bank=Q["BANK"]):
    """No skipping attempts, mixing policies or replacing a failure with a retry."""
    slots = inventory(bank)
    indices = {r["index"] for r in records}
    check(len(records)==len(slots) and indices==set(slots) and len({r["policy"] for r in records})==1)
    rows = [replay(r,slots[r["index"]],decode) for r in records]
    groups = {}
    for n in (8192,32704):
        for arm in CLOCKS:
            g = [r for r in rows if r["n"]==n and r["arm"]==arm]
            ok = [r for r in g if r["status"]=="ok"]
            groups.setdefault(str(n),{})[arm] = dict(attempts=len(g),failed=len(g)-len(ok),
                correct_stopped=sum(r["success"] for r in ok),wrong_stopped=sum(
                    r["stop_index"] is not None and not r["exact"] for r in ok),
                capped=sum(r["stop_index"] is None for r in ok),
                anchor_drift=sum(not r["archived_ids_match"] for r in ok),
                elapsed_ns=sum(r["elapsed_ns"] for r in g))
    return dict(policy=rows[0]["policy"],groups=groups,rows=rows,memory_gate=None,
                energy_gate=None,eligible_for_claims=False)


def paired(forced,natural,decode,bank=Q["BANK"]):
    """Compare only corresponding slots. Never splice the forced suffix into a natural answer."""
    left,right = panel(forced,decode,bank),panel(natural,decode,bank)
    check(left["policy"]=="forced" and right["policy"]=="natural")
    refs = {r["index"]:r for r in forced}
    failed,drift = [],[]
    for row in natural:
        i = row["index"]
        other = refs[i]
        if row["status"]!="ok" or other["status"]!="ok":
            failed.append(i)
            continue
        ids = [e[0] for e in other["events"]]
        boundary = next((j+1 for j,x in enumerate(ids) if x in STOPS),64)
        if ids[:boundary]!=[e[0] for e in row["events"]]:
            drift.append(i)
    return dict(forced=left,natural=right,failed_pairs=sorted(failed),prefix_drift=sorted(drift),
                eligible_for_claims=False)

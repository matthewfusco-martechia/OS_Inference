"""One-attempt sidecar for the reviewed G32 guard. CLI only replays evidence."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
from types import FunctionType, SimpleNamespace


HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectRecallTrial/study.py": "883a04938619e69a803d49d52766ee506b48f6fcb3397f7fa895e9150794433c",
    "ProjectLayerHistory/study.py": "7141a34260fbcb2db0bb17f4943adca47d33282f56f0acc720c1324e6a60950c",
    "ProjectListOrder/study.py": "e1fc0ffd50031de97cab4a2db680f5edfbf8d0a0a8eae73867dd27c323a232ca",
    "ProjectG32Check/g32.py": "1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c",
}
TTL, GAP = 360, 1.5
CAPTURE = {"timeout, swap or power change": "resource",
           "swap or power change in preflight": "preflight", "resident limit": "resident",
           "failed process sample": "sample", "nonzero CLI exit": "exit"}
REASONS = {*CAPTURE.values(), "power", "swap", "clock_power", "preflight", "poll_gap",
           "poll_miss", "poll_exit", "memory", "load", "interrupted", "other"}


def check(ok, what="invalid diagnostic"):
    if not ok:
        raise ValueError(what)


def digest(data):
    return sha256(data).hexdigest()


def is_pin(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x) and x != "0"*64


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def header(plan, index, follow):
    check(is_pin(plan) and type(index) is int and 0 <= index < 12 and type(follow) is bool)
    return dict(version=1, plan=plan, index=index, post_reap=follow,
                observer=digest((HERE/"observer.py").read_bytes()), sources=digest(encode(PINS)))


def blank():
    return dict(initial=None, pre=[None, None], spawn="none", polls=[], sensor=None, kill="none",
                cleanup="none", code=None, elapsed=None, post=[None, None], capture="unreached",
                later=None)


class _Child:
    """Transparent context manager. No extra poll, wait, kill, retry or signal."""
    def __init__(self, out, popen, *args, **kwargs):
        self.out = out
        out["spawn"] = "requested"
        self.manager = popen(*args, **kwargs)

    def __enter__(self):
        self.child = self.manager.__enter__()
        self.out["spawn"] = "entered"
        return self

    def __getattr__(self, name):
        return getattr(self.child, name)

    def kill(self):
        self.out["kill"] = "attempted"
        result = self.child.kill()
        self.out["kill"] = "returned"
        return result

    def __exit__(self, *args):
        self.out["cleanup"] = "attempted"
        try:
            result = self.manager.__exit__(*args)
            self.out["cleanup"] = "returned"
            return result
        finally:
            self.out["code"] = self.child.returncode


def bind(fn, **env):
    return FunctionType(fn.__code__, dict(fn.__globals__, **env))


class Watch:
    """Observe *existing* calls. Hold only sanitized relative values in memory."""
    def __init__(self, entered):
        self.out, self.entered = blank(), entered
        self.start = self.before = self.base = None

    def capture(self, fn, proc, study, *args):
        out = self.out
        check(out["capture"] == "unreached", "repeated capture")
        out["capture"] = "interrupted"
        self.entered()
        lib = study.lib
        driver = lib["driver"]
        clock = fn.__globals__["time"]
        polls = out["polls"]

        def now():
            t = clock.monotonic()
            if self.start is None:
                self.start = t
            elif out["cleanup"] != "none":
                out["elapsed"] = t-self.start
            elif polls and polls[-1][3] not in ("ok", "none"):
                polls[-1][4] = round(t-self.start, 6)  # parent missed poll
            else:
                polls.append([t-self.start, None, None, "none", None, None])
            return t

        def counter(name):
            phase = "pre" if self.start is None else ("post" if out["cleanup"] != "none" else "poll")
            try:
                value = driver[name]()
            except BaseException:
                out["sensor"] = phase + ("_swap" if name == "system_swaps" else "_power")
                raise
            offset = int(phase == "poll")
            dest = polls[-1] if offset else out[phase]
            if name == "power":
                dest[offset+1] = value == "AC Power"
            elif self.before is None:
                self.before = value
                out["initial"] = True
            elif self.base is None:
                self.base = value
                dest[offset] = value-self.before
            else:
                dest[offset] = value-self.base
            return value

        def observe(*args):
            p = polls[-1]
            try:
                sample = driver["observe"](*args)
            except BaseException as exc:
                p[3] = ("resident" if type(exc) is RuntimeError and str(exc) == "resident limit"
                        else "sampler_timeout" if isinstance(exc, proc.TimeoutExpired)
                        else "interrupted" if isinstance(exc, (InterruptedError, KeyboardInterrupt))
                        else "failed")
                raise
            # A malformed sample still goes to the original validator.
            p[3], p[4] = "ok", sample.get("seconds") if type(sample) is dict else None
            return sample

        def exit_check(*args):
            result = lib["observed_exit"](*args)
            polls[-1][5] = result
            return result

        driver_view = dict(driver, power=lambda: counter("power"),
                           system_swaps=lambda: counter("system_swaps"), observe=observe)
        subject = SimpleNamespace(lib=dict(lib, driver=driver_view, observed_exit=exit_check),
                                  data=study.data, response=study.response)
        proxy = SimpleNamespace(Popen=lambda *a, **kw: _Child(out, proc.Popen, *a, **kw),
                                DEVNULL=proc.DEVNULL, TimeoutExpired=proc.TimeoutExpired,
                                SubprocessError=proc.SubprocessError)
        wrapped = bind(fn, subprocess=proxy, time=SimpleNamespace(monotonic=now, time_ns=clock.time_ns))
        try:
            result = wrapped(subject, *args)
        except BaseException as exc:
            if not isinstance(exc, (InterruptedError, KeyboardInterrupt, SystemExit)):
                out["capture"] = CAPTURE.get(str(exc), "other")
            raise
        out["capture"] = "returned"
        return result

    def follow(self, callbacks):
        # Optional, once, after the original collector has returned a terminal
        # result. Never insert a counter read in front of kill or reap.
        if (callbacks is None or self.out["capture"] not in ("resource", "resident", "sample", "exit")
                or self.out["cleanup"] != "returned" or type(self.out["code"]) is not int):
            return
        clock, swaps, power = callbacks
        def safe(f):
            try:
                return f()
            except InterruptedError:
                raise
            except Exception:
                return None
        def ac():
            value = power()
            return value == "AC Power" if type(value) is str and value else None
        self.out["later"] = [safe(lambda: clock()-self.start), safe(lambda: swaps()-self.base),
                             safe(ac), safe(lambda: clock()-self.start)]


def _tap(study, *args):
    # This top-level function is rebound by the original layer wrapper with
    # its final subprocess proxy (including both original selector checks).
    env = globals()
    return env["watch"].capture(env["original"], env["subprocess"], study, *args)


def instrument(r, watch):
    g, layer = r["g"], r["L"]
    check((g["TTL"], g["MAX_GAP"], r["R"]["LIMIT"]) == (TTL, GAP, 12<<30), "guard drift")
    tap = bind(_tap, watch=watch, original=g["capture"])
    layer_capture = bind(layer["capture"], g=dict(g, capture=tap))
    recall = bind(r["capture"], L=dict(layer, capture=layer_capture))
    execute = bind(r["execute"], g=dict(g, capture=recall))
    return bind(r["run"], execute=execute)


def supervised(r, sidecar, plan, index, post_reap=None):
    """Return one in-process run hook. The existing coordinator owns supervision."""
    path = Path(sidecar)
    if post_reap is not None:
        check(type(post_reap) is tuple and len(post_reap)==3 and all(map(callable, post_reap)))
    head = header(plan, index, post_reap is not None)

    def run(study, root, pin, i, paths, model):
        check(pin == plan and type(i) is int and i == index, "wrong slot")
        st = path.parent.stat()
        protected = [root.resolve(), Path(model).resolve(),
                     *(p.resolve().parent for p in paths.values() if isinstance(p, Path))]
        check(path.resolve() == path and all(p not in path.parents for p in protected) and
              st.st_uid == os.getuid() and st.st_mode & 0o077 == 0, "private, separate sidecar required")
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
            def record(value):
                f.write(encode(value))
                f.flush()
                os.fsync(f.fileno())
            record(head)
            watch = Watch(lambda: record({"entered": True}))
            parent = None
            try:
                result = instrument(r, watch)(study, root, pin, i, paths, model)
                check(result["plan_sha256"] == plan and is_pin(result["evidence_sha256"]), "parent identity")
                failure = result["first_failure"]
                check(failure is None or failure["index"] == i, "wrong failure index")
                codes = [] if failure is None else [c if c in REASONS else "other" for c in failure["codes"]]
                parent = dict(evidence=result["evidence_sha256"], failures=codes)
                if codes:
                    watch.follow(post_reap)
                return result
            finally:
                record(dict(data=watch.out, parent=parent))
    return run


def wrap_main(sidecar, plan, index, post_reap=None):
    """Call from the original locked coordinator with its original run arguments."""
    import sys
    check(sys.argv[1:2] == ["run"], "single run only")
    check(all(os.getenv(k)=="1" for k in ("OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER")),
          "coordinator flags missing")
    root = HERE.parents[1]/"Review/Research"
    for name, expected in PINS.items():
        path = root/name
        check(path.resolve() == path and digest(path.read_bytes()) == expected, "source drift")
    r = runpy.run_path(str(root/"ProjectRecallTrial/study.py"))
    try:
        return bind(r["main"], run=supervised(r, sidecar, plan, index, post_reap))()
    except Exception:
        raise SystemExit("Diagnostic rejected. Preserve the attempt and sidecar.") from None


def seconds(x):
    return type(x) in (float, int) and 0 <= x < 10**9 and math.isfinite(x)


def facts(d, follow):
    """Reconstruct tested predicates. Unknowns and later observations stay separate."""
    check(type(d) is dict and d.keys() == blank().keys())
    check(d["initial"] is True or d["initial"] is None)
    check(d["capture"] in {"unreached", "interrupted", "returned", "other", *CAPTURE.values()})
    check(d["sensor"] in (None, "pre_swap", "pre_power", "poll_swap", "poll_power",
                          "post_swap", "post_power"))
    check(d["spawn"] in ("none", "requested", "entered"))
    check(all(d[k] in ("none", "attempted", "returned") for k in ("kill", "cleanup")))
    code = d["code"]
    check(code is None or type(code) is int and -255 <= code <= 255)
    check(d["cleanup"] != "none" or code is None)
    live = d["spawn"] == "entered"
    polls, elapsed = d["polls"], d["elapsed"]
    check(type(polls) is list and len(polls) <= 512)
    check(live or (not polls and d["kill"] == d["cleanup"] == "none"))
    if elapsed is not None:
        check(seconds(elapsed) and d["cleanup"] == "returned" and code == 0)
    else:
        check(d["post"] == [None, None])
    findings, unknown = [], []

    def counters(phase, pair, found, missing):
        check(type(pair) is list and len(pair) == 2)
        swap, ac = pair
        check(swap is None or type(swap) is int and abs(swap) < 2**64)
        check(ac is None or type(ac) is bool)
        if swap is None:
            missing.append(phase+".swap")
        elif swap != 0:
            found.append(phase+(".swap_increased" if swap > 0 else ".swap_decreased"))
        if ac is None:
            missing.append(phase+".power")
        elif not ac:
            found.append(phase+".non_ac")

    pre = d["pre"]
    counters("pre", pre, findings, unknown)
    check(d["spawn"] == "none" or (not findings and not unknown and d["initial"] is True))
    if d["capture"] == "preflight":
        check(findings and not unknown and d["spawn"] == "none")
    last, samples, terminal, exit_poll, trigger = 0, [], False, None, None
    for i, p in enumerate(polls):
        check(not terminal and type(p) is list and len(p) == 6, "poll order")
        age, swap, ac, status, at, confirmed = p
        check(seconds(age) and age >= last)
        last = age
        if age >= TTL:
            check(swap is None, "read after timeout")
            trigger = "timeout"
        elif swap is not None and swap != 0:
            trigger = "swap_changed"
        elif ac is False:
            trigger = "non_ac"
        if swap is None or swap != 0:
            check(ac is None, "power after short circuit")
        phase = f"poll_{i}"
        if trigger == "timeout":
            findings.append(phase+".timeout")
        counters(phase, [swap, ac], findings, unknown)
        check(status in ("none", "ok", "resident", "failed", "sampler_timeout", "interrupted"))
        check(at is None or seconds(at) and age <= at+1e-6)
        check(confirmed is None or type(confirmed) is bool)
        terminal = status != "ok"
        if status != "none":
            check(ac is True and trigger is None, "sample after guard")
        if status == "ok":
            check(at is not None and confirmed is None)
            samples.append(at)
        elif status in ("none", "resident"):
            check(at is None and confirmed is None)
            if status == "resident":
                findings.append(phase+".resident")
        else:
            check(confirmed is None or at is not None)
            exit_poll = confirmed
            findings.append(phase+"."+status)
            if confirmed is not True:
                findings.append(phase+".unconfirmed_sample")

    if d["capture"] == "resource":
        check(trigger and terminal, "unsubstantiated resource code")
    if d["capture"] == "sample":
        check(exit_poll is False)
    if d["capture"] == "resident":
        check(polls and polls[-1][3] == "resident")
    if d["capture"] == "returned":
        check(elapsed is not None and d["kill"] == "none" and not d["sensor"] and
              (not terminal or exit_poll is True) and None not in d["post"])
    check(elapsed is None or elapsed >= last)
    if d["sensor"]:
        findings.append(d["sensor"]+".unavailable")
    if elapsed is not None:
        if elapsed > TTL:  # G32 validation uses <=, the in-flight check uses <
            findings.append("post.timeout")
        counters("post", d["post"], findings, unknown)
        if len(samples) < 2:
            findings.append("post.fewer_than_two_samples")
        if exit_poll is True and elapsed-polls[-1][4] >= .5:
            findings.append("post.late_exit")
    elif live:
        unknown.extend(("post.elapsed", "post.swap", "post.power"))
    times = [0, *[p[4] for p in polls if p[4] is not None]]
    if elapsed is not None:
        times.append(elapsed)
    gaps = [b-a for a,b in zip(times, times[1:])]
    if max(gaps, default=0) > GAP:
        findings.append("sample_gap")
    if min(gaps, default=1) < 0:
        findings.append("sample_order")
    later = d["later"]
    separate, missing = [], []
    if later is not None:
        check(follow and d["capture"] in ("resource", "resident", "sample", "exit") and
              d["cleanup"] == "returned" and code is not None)
        check(type(later) is list and len(later)==4)
        start, end = later[0], later[3]
        check(all(t is None or seconds(t) and t >= last for t in (start, end)))
        check(None in (start, end) or start <= end)
        counters("later", later[1:3], separate, missing)
        if start is None or end is None:
            missing.append("later.window")
    return dict(guard_trigger=trigger, findings=findings, unknown=unknown,
                last_poll=polls[-1] if polls else None, polls=len(polls), samples=len(samples),
                max_observed_gap_s=max(gaps, default=None), confirmed_exit_poll=exit_poll,
                handler=d["capture"], spawn=d["spawn"], kill_call=d["kill"], cleanup=d["cleanup"],
                returncode=code, reap_observed=code is not None, elapsed_s=elapsed,
                pre=d["pre"], post=d["post"], after_reap=later,
                after_reap_only=separate, after_reap_unknown=missing)


def replay(raw, plan, index, sidecar_sha, *, evidence=None, post_reap=False):
    """External digest of each file is mandatory. A torn tail never confirms an exit."""
    check(type(raw) is bytes and len(raw) <= 256*1024 and digest(raw)==sidecar_sha, "sidecar digest")
    head = encode(header(plan, index, post_reap))
    check(raw.startswith(head), "missing or mismatched registration")
    result = dict(plan=plan, index=index, sidecar=sidecar_sha, scoring=False, admission=False,
                  parent=None, status="truncated", observations=None)
    tail = raw[len(head):]
    marker = encode({"entered": True})
    entered = tail.startswith(marker)
    result["capture_entry_observed"] = entered
    if entered:
        tail = tail[len(marker):]
    if b"\n" not in tail:
        return result
    child = json.loads(tail)
    check(type(child) is dict and child.keys()=={"data", "parent"} and encode(child)==tail,
          "noncanonical or multiple terminal events")
    data, parent = child["data"], child["parent"]
    observations = facts(data, post_reap)
    check(entered if data["capture"] != "unreached" else data == blank() and not entered)
    if parent is None:
        return dict(result, status="unresolved_parent", observations=observations)
    check(type(parent) is dict and parent.keys()=={"evidence","failures"})
    check(is_pin(evidence) and parent["evidence"]==evidence, "missing or different parent evidence")
    codes = parent["failures"]
    check(type(codes) is list and all(c in REASONS for c in codes))
    if data["capture"] in CAPTURE.values():
        check(codes==[data["capture"]], "parent code drift")
    check(codes or data["capture"]=="returned", "missing parent stop")
    check("resource" not in codes or data["capture"]=="resource")
    if not codes:
        # A structurally confirmed terminal miss is still observable in a
        # normal parent result. Actual validity belongs to the parent replay.
        check(not observations["unknown"] and
              (not observations["findings"] or
               len(observations["findings"]) == 1 and observations["confirmed_exit_poll"] is True),
              "missing parent resource failure")
    if not entered:
        return dict(result, status="before_capture_stop", parent=parent)
    return dict(result, status="parent_stop" if codes else "parent_return",
                parent=parent, observations=observations)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("sidecar", type=Path)
    ap.add_argument("--pin", required=True)
    ap.add_argument("--index", required=True, type=int)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--evidence")
    ap.add_argument("--post-reap", action="store_true")
    a = ap.parse_args()
    try:
        check(a.sidecar.is_file() and not a.sidecar.is_symlink() and a.sidecar.stat().st_size<=256*1024)
        report = replay(a.sidecar.read_bytes(), a.pin, a.index, a.sha, evidence=a.evidence,
                        post_reap=a.post_reap)
    except Exception:
        raise SystemExit("Resource sidecar rejected.") from None
    print(encode(report).decode(), end="")

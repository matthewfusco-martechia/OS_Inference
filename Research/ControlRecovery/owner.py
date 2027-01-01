"""Synthetic, one fresh position. No input paths, reader, IPC, grants or scorer."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns
import fcntl
import json
import os
import stat
import tempfile

HERE = Path(__file__).resolve().parent
MARKERS = (b"B-0", b"D-0")
CALLS = ("claim", "receiver", "donor", "control06", "score", "close")
ORDER = tuple(prefix+call for call in CALLS for prefix in ("take-", "finish-"))
FILE = "synthetic-slot-zero"
END = ("abandon", "withdraw")


def need(ok):
    if not ok:
        raise ValueError("synthetic operation refused")


def digest(raw):
    return sha256(raw).hexdigest()


def wire(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()+b"\n"


def policy():
    path = HERE/"policy.py"
    need(path.resolve(strict=True)==path)
    raw = path.read_bytes()
    need(digest(raw)=="ae81886a97af0bb6f35feecfa17444e460055cf3ef8809793ad4f2f80de2d4b0")
    scope = {"__file__":str(path)}
    exec(compile(raw,str(path),"exec"),scope)
    return scope


A = policy()


def example():
    # Only synthetic identifiers and markers. Never take a caller-supplied role or path.
    scope,binding = A["identity"]()
    g = dict(account="synthetic",project="orchard",execution=A["PROFILE"],scope=scope,
             binding=binding,slot=0,prior=[],epoch=9,controlNumber=6)
    for k in ("index","manifest","checkpoint","workload","comparator","assessor"):
        g[k] = A[k.upper()]
    for k in ("attempt","binary","enrollment","tokenizer","controlEvent","controlReport"):
        g[k] = digest(("orchard258-synthetic-"+k).encode())
    for i,(key,role,user) in enumerate((("receiver","agent_b","agent_b"),("donor","baseline","owner"))):
        g[key] = dict(project="orchard",session=user,name=role,size=8192,length=8192,
                      project_tokens=6144,path="8192/"+role+".json",sha256=digest(MARKERS[i]))
    source = deepcopy(g)
    source.update(controlRole="agent_b",controlPrompt=g["receiver"]["sha256"],
                  controlExact=True,controlForced=False,controlReused=0)
    return g,source


def identity(st, directory):
    need((stat.S_ISDIR if directory else stat.S_ISREG)(st.st_mode))
    need(st.st_uid==os.geteuid() and stat.S_IMODE(st.st_mode)==(0o700 if directory else 0o600))
    need(directory or st.st_nlink==1)
    return [st.st_dev,st.st_ino,st.st_uid]


def _check(root,seal,fd):
    need(root.parent==HERE and root.name.startswith("synthetic-") and root.resolve(strict=True)==root)
    need(identity(root.lstat(),True)==seal["directory"])
    need(identity(os.fstat(fd),False)==identity((root/FILE).lstat(),False)==seal["file"])
    need(seal["policy"]==digest(wire(example())) and type(seal["deadline"]) is int)


@contextmanager
def workspace():
    """Test-only creation. Recovery never calls this function."""
    with tempfile.TemporaryDirectory(prefix="synthetic-",dir=HERE) as name:
        root = Path(name)
        fd = os.open(root/FILE,os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_WRONLY,0o600)
        try:
            seal = dict(directory=identity(root.lstat(),True),file=identity(os.fstat(fd),False),
                        policy=digest(wire(example())),start=monotonic_ns())
            seal["deadline"] = seal["start"] + 20_000_000_000
            seal["empty_ctime"] = os.fstat(fd).st_ctime_ns
            _check(root,seal,fd)
            os.fsync(fd)
        finally:
            os.close(fd)
        d = os.open(root,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
        try:
            os.fsync(d)
        finally:
            os.close(d)
        yield root,seal


def _read(fd,seal):
    n = os.fstat(fd).st_size
    need(0<=n<=8192 and (n!=0 or os.fstat(fd).st_ctime_ns==seal["empty_ctime"]))
    data = os.pread(fd,n,0)
    need(len(data)==n)
    history = []
    previous,stamp = digest(wire(seal)),seal["start"]
    for i,line in enumerate(data.splitlines(keepends=True)):
        row = json.loads(line)
        need(set(row)=={"step","pid","at","previous","hash"} and wire(row)==line)
        claimed = row.pop("hash")
        need(row["previous"]==previous and digest(wire(row))==claimed)
        need(type(row["at"]) is int and stamp<=row["at"])
        need(type(row["pid"]) is int and row["pid"]>0)
        need(i<len(ORDER) and (not history or history[-1]["step"] not in END))
        if row["step"] not in END:
            need(row["step"]==ORDER[i] and row["at"]<seal["deadline"])
            need(not history or row["pid"]==history[0]["pid"])
        history.append(row)
        previous,stamp = claimed,row["at"]
    return history,previous,stamp


def _journal(root,seal,step=None,index=None,owner=None,expected=None):
    # This local advisory lock covers only the bounded file transaction.
    need(root.parent==HERE and root.name.startswith("synthetic-") and root.resolve(strict=True)==root)
    need(identity(root.lstat(),True)==seal["directory"])
    fd = os.open(root/FILE,os.O_RDWR|os.O_APPEND|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        _check(root,seal,fd)
        fcntl.flock(fd,fcntl.LOCK_EX)
        _check(root,seal,fd)
        rows,last,stamp = _read(fd,seal)
        if step is None:
            return [r["step"] for r in rows],last
        n = len(rows)
        now = monotonic_ns()
        need(now>=stamp and n<len(ORDER) and (not rows or rows[-1]["step"] not in END))
        if step not in END:
            need(index==n and step==ORDER[n] and last==expected and now<seal["deadline"])
            need(os.getpid()==owner and (not rows or owner==rows[0]["pid"]))
        record = dict(step=step,at=now,pid=os.getpid(),previous=last)
        fingerprint = digest(wire(record))
        data = wire(dict(record,hash=fingerprint))
        need(os.write(fd,data)==len(data))
        os.fsync(fd)
        _check(root,seal,fd)
        need(_read(fd,seal)[1]==fingerprint)
        return fingerprint
    finally:
        os.close(fd)


def recover(root,seal):
    """Read only. A nonempty ledger is spent, including an incomplete transaction."""
    steps,last = _journal(root,seal)
    return dict(steps=steps,head=last,spent=bool(steps),resumable=False,
                local_close_recorded=steps==list(ORDER),authorized=False,qualified=False)


def withdraw(root,seal):
    return _journal(root,seal,"withdraw")


class DummyOwner:
    """One serial test caller. No attach-to-running API."""
    def __init__(self,root,seal):
        self.root,self.seal,self.pid = root,deepcopy(seal),os.getpid()
        self.head,self.cursor = digest(wire(seal)),0
        self.grant,self.source = example()

    def _current(self):
        now = monotonic_ns()
        need(self.seal["start"]<=now<self.seal["deadline"] and self.pid==os.getpid())
        need(digest(wire((self.grant,self.source)))==self.seal["policy"])
        need(A["compare_projection"](self.grant,self.source)["mode"]=="fresh")

    def requireCurrent(self):
        try:
            self._check_open()
        except BaseException:
            self._fail(self.cursor)
            raise

    def _check_open(self):
        self._current()
        steps,last = _journal(self.root,self.seal)
        need(type(self.cursor) is int and 0<self.cursor<len(ORDER) and
             steps==list(ORDER[:self.cursor]) and last==self.head)
        self._current()

    def _use(self,call):
        # Only the fixed synthetic marker can be read after the durable take.
        if call in ("receiver","donor"):
            marker = MARKERS[int(call=="donor")]
            need(digest(marker)==self.grant[call]["sha256"])
            return marker
        if call=="control06":
            return (6,self.grant["controlEvent"],self.grant["controlReport"])
        return None

    def _call(self,call):
        start,self.cursor = self.cursor,None
        try:
            need(type(start) is int and start<len(ORDER) and ORDER[start]=="take-"+call)
            self._current()
            self.head = _journal(self.root,self.seal,ORDER[start],start,self.pid,self.head)
            self._current()
            steps,last = _journal(self.root,self.seal)
            need(last==self.head and steps==list(ORDER[:start+1]))
            self._current()
            result = self._use(call)
            self._current()
            self.head = _journal(self.root,self.seal,ORDER[start+1],start+1,self.pid,self.head)
            self._current()
            self.cursor = start+2
            return result
        except BaseException:
            self._fail(start)
            raise

    def _fail(self,start):
        self.cursor = None
        # A losing claim cannot abandon a different claimant's position.
        if type(start) is int and start>0 and self.pid==os.getpid():
            try:
                _journal(self.root,self.seal,"abandon")
            except (OSError,ValueError):
                pass  # Earlier take remains spent. Owner retains the original failure.

    def claimOnce(self):
        self._call("claim")

    def spendAndRead(self,ordinal):
        call = ("receiver","donor")[ordinal] if type(ordinal) is int and ordinal in (0,1) else "invalid"
        return self._call(call)

    def abandon(self):
        need(self.pid==os.getpid() and type(self.cursor) is int and 0<self.cursor<len(ORDER))
        self.cursor = None
        _journal(self.root,self.seal,"abandon")

    def authenticatedControl6(self):
        return self._call("control06")

    def dummyScoreStep(self):
        return self._call("score")

    def closeOnce(self):
        return self._call("close")

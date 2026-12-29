"""Hold the outer queue slot across one observer and its directly owned child."""
from pathlib import Path
from hashlib import sha256
import os
import runpy
import select
import signal
import socket
import subprocess
import sys
import time
from types import FunctionType, SimpleNamespace

HERE=Path(__file__).resolve().parent
RUNNER="48986da7f6ae1d6f4add010c0af6ec9992f709dde0c2d832eb76371a715685d3"
BUILD="ba7ac0af52032704536c0d2e1d946d1b05512e494648e302b4b57b6bb20b50bb"


def checked(path,pin):
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("unexpected source")
    return runpy.run_path(str(path))


def require(value,reason):
    if not value:
        raise ValueError(reason)


def announce(sock,pid):
    # Only the private operator worker holds this endpoint. The model process
    # has an independent environment, session and wire and never sees this FD.
    sock.settimeout(4)
    sock.sendall(pid.to_bytes(8,"big"))
    if sock.recv(1)!=b"1":
        raise RuntimeError("could not observe the new process")


# This isolated process has no model imports. Its PID and session survive
# exec. A dead worker closes the pipe's only writer even before announce().
GATE = """import os,select,sys
fd=int(sys.argv[1])
if not select.select([fd],[],[],8)[0] or os.read(fd,1)!=b'G':
    os._exit(125)
os.close(fd)
os.execv(sys.argv[2],sys.argv[2:])
"""


class Gate:
    def __init__(self,lease):
        self.lease=lease
        self.pid=self.fd=None

    def spawn(self,cmd,*,pass_fds,**kw):
        require(self.pid is None and self.fd is None and kw.get("start_new_session") is True
                and kw.get("close_fds") is True and len(pass_fds)==1
                and os.path.isabs(cmd[0]),"unexpected child")
        read,self.fd=os.pipe()
        try:
            child=subprocess.Popen([sys.executable,"-I","-B","-S","-c",GATE,str(read),*cmd],
                                   pass_fds=(*pass_fds,read),**kw)
            self.pid=child.pid
            return child
        finally:
            os.close(read)

    def admit(self,pid):
        require(self.fd is not None and pid==self.pid,"unregistered child")
        try:
            announce(self.lease,pid)
            require(os.write(self.fd,b"G")==1,"gate failed")
        finally:
            self.close()

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd=None


def guarded(observer,lease):
    # Replace only collect's Popen. Inventory, power checks, and the sampler
    # keep their usual subprocess module. No cross-thread monkey patch.
    gate=Gate(lease)
    proxy=SimpleNamespace(Popen=gate.spawn,DEVNULL=subprocess.DEVNULL,
                          SubprocessError=subprocess.SubprocessError,TimeoutExpired=subprocess.TimeoutExpired)
    def bind(fn,**changes):
        copy=FunctionType(fn.__code__,dict(fn.__globals__,**changes),fn.__name__,fn.__defaults__)
        copy.__kwdefaults__=fn.__kwdefaults__
        return copy
    collect=bind(observer["collect"],subprocess=proxy)
    live=bind(observer["live"],collect=collect)
    try:
        return bind(observer["main"],live=live)(on_spawn=gate.admit)
    finally:
        gate.close()


class Watch:
    """Kernel exit notification for the specific session leader, independent of reparenting."""
    def __init__(self,pid,owner):
        self.pid=pid
        self.dead=False
        self.q=None
        self.fd=None
        require(pid>1 and pid not in (os.getpid(),owner,os.getpgrp()),"unsafe identity")
        if hasattr(select,"kqueue"):
            self.q=select.kqueue()
            notice=select.kevent(pid,filter=select.KQ_FILTER_PROC,
                               flags=select.KQ_EV_ADD|select.KQ_EV_ONESHOT,fflags=select.KQ_NOTE_EXIT)
            try:
                self.q.control([notice],0,0)
            except Exception:
                self.q.close()
                raise
        else:
            self.fd=os.pidfd_open(pid)
        try:
            parent=int(subprocess.check_output(["/bin/ps","-p",str(pid),"-o","ppid="],
                                              timeout=2,stderr=subprocess.DEVNULL))
            require(parent==owner and os.getpgid(pid)==pid and not self.exited(),"unowned process")
        except Exception:
            self.close()
            raise

    def exited(self,timeout=0):
        if not self.dead:
            if self.q is None:
                self.dead=bool(select.select([self.fd],[],[],timeout)[0])
            else:
                self.dead=bool(self.q.control(None,1,timeout))
        return self.dead

    def retire(self):
        if self.exited(.15):
            return True
        try:
            require(os.getpgid(self.pid)==self.pid,"session changed")
            if not self.exited():
                if self.q is not None:
                    os.kill(self.pid,signal.SIGKILL)
                else:
                    signal.pidfd_send_signal(self.fd,signal.SIGKILL)
        except ProcessLookupError:
            pass
        require(self.exited(5),"model process still live")
        return False

    def close(self):
        if self.q is not None:
            self.q.close()
        if self.fd is not None:
            os.close(self.fd)


def supervise(command,*,timeout=1650,cancel=lambda:False,grace=12):
    """The timer includes registration checks. The child retains its own 1,500 s cap."""
    a,b=socket.socketpair()
    a.settimeout(3)
    worker=watch=None
    deadline=time.monotonic()+timeout
    stopping=None
    try:
        worker=subprocess.Popen([*command,str(b.fileno())],pass_fds=(b.fileno(),),close_fds=True,
                                start_new_session=True,stdin=subprocess.DEVNULL)
        b.close()
        read_end=True
        while worker.poll() is None:
            now=time.monotonic()
            if stopping is None and (cancel() or now>=deadline):
                worker.terminate()
                stopping=now+grace
            elif stopping is not None and now>=stopping:
                worker.kill()
                worker.wait(timeout=5)
                break
            if read_end and select.select([a],[],[],.2)[0]:
                data=a.recv(8)
                until=min(deadline,time.monotonic()+3)
                while 0<len(data)<8:
                    left=until-time.monotonic()
                    require(left>0 and select.select([a],[],[],left)[0],"truncated notice")
                    piece=a.recv(8-len(data))
                    require(piece,"partial identity")
                    data+=piece
                if data:
                    require(len(data)==8 and watch is None,"unexpected spawn count")
                    watch=Watch(int.from_bytes(data,"big"),worker.pid)
                    allowed=stopping is None and not cancel() and time.monotonic()<deadline
                    a.sendall(b"1" if allowed else b"0")
                else:
                    read_end=False
            elif not read_end:
                try:
                    worker.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
        status=worker.wait(timeout=5)
        clean=True
        if watch is not None:
            clean=watch.retire()
        return 124 if stopping is not None else 125 if not clean else status
    finally:
        a.close()
        b.close()
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=5)
        if watch is not None:
            try:
                watch.retire()
            finally:
                watch.close()


def main(argv):
    if argv[0]=="worker":
        with socket.socket(fileno=int(argv[-1])) as lease:
            os.set_inheritable(lease.fileno(),False)
            observer=HERE.parent/"ProjectBackendObserver/observer.py"
            o=checked(observer,RUNNER)
            sys.argv=[str(observer),*argv[1:-1]]
            return guarded(o,lease)
    # Only the explicit init and single-index run actions need a host.
    require(argv[0] in ("init","run") and sys.platform=="darwin","unsupported action")
    b=checked(HERE/"build.py",BUILD)
    require(all(os.environ.get(k)=="1" for k in b["STEPS"]),"missing queue")
    pb=Path(os.environ["PB"]).resolve(strict=True)
    slot=Path(os.environ["CLOCK_SLOT"])
    profile=Path(os.environ["OSCILLA_MODEL_DIR"]).resolve(strict=True)
    pin=os.environ["CLOCK_MANIFEST"]
    require(b["verify"](pb,slot)==pin,"build changed")
    args=["--manifest",str(slot/"manifest.json"),"--manifest-pin",pin,"--stage",str(slot),
          "--original",str(slot/"oscilla"),"--llama",str(slot/"backend_llama"),
          "--backend",str(slot.parent),"--profile",str(profile)]
    cancelled=[]
    for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(s,lambda *_:cancelled.append(True))
    try:
        return supervise([sys.executable,"-I","-B",str(HERE/"guard.py"),"worker",*argv,*args],
                         cancel=lambda:bool(cancelled))
    finally:
        require(b["verify"](pb,slot)==pin,"build changed after observation")


if __name__=="__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        sys.exit("Private observer failed: "+type(exc).__name__)

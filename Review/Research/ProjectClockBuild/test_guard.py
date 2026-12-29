"""Model-free tests for the clock build and its outside supervisor."""
from pathlib import Path
import os
import runpy
import select
import socket
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
G=runpy.run_path(str(HERE/"guard.py"))
execute=G["supervise"]
PY=[sys.executable,"-I","-B","-S","-c"]
HEADER="""import os,socket,subprocess,sys,time
channel=socket.socket(fileno=int(sys.argv[-1]))
channel.settimeout(5)
"""
class ExitMonitor:
    def __init__(self,pid,owner):
        if pid!=283 or owner<=1:
            raise ValueError("mismatched test IDs")

    def retire(self): return True
    def close(self): pass


class Guard(unittest.TestCase):
    def test_zero_children(self):
        self.assertEqual(execute(PY+["raise SystemExit(15)"]),15)

    def test_invalid_target(self):
        for pid in (0,1,os.getpid(),os.getpgrp()):
            with self.assertRaises(ValueError):
                G["Watch"](pid,os.getppid())

    def test_bounded_stalled_worker(self):
        before=time.monotonic()
        self.assertEqual(execute(PY+["import time;time.sleep(10)"],timeout=.25,grace=.6),124)
        self.assertLess(time.monotonic()-before,6)

    def test_cancellation(self):
        self.assertEqual(execute(PY+["import time;time.sleep(10)"],cancel=lambda:True),124)

    def test_broken_identity(self):
        with self.assertRaises(ValueError):
            execute(PY+[HEADER+"channel.sendall(b'x');channel.close();time.sleep(7)"])

    def test_incomplete_then_stall(self):
        t=time.monotonic()
        with self.assertRaises(ValueError):
            execute(PY+[HEADER+"channel.sendall(b'x');time.sleep(9)"],timeout=.4,grace=.5)
        self.assertLess(time.monotonic()-t,6)

    def test_once_only(self):
        code=HEADER+"""p=(283).to_bytes(8,"big")
channel.sendall(p[:3])
time.sleep(.01)
channel.sendall(p[3:])
assert channel.recv(1)==b'1'
"""
        with patch.dict(execute.__globals__,Watch=ExitMonitor):
            self.assertEqual(execute(PY+[code]),0)
            with self.assertRaises(ValueError):
                execute(PY+[code+"channel.sendall(p);time.sleep(8)"])

    def test_lease(self):
        a,b=socket.socketpair()
        with a,b:
            b.sendall(b'1')
            G["announce"](a,382)
            self.assertEqual(int.from_bytes(b.recv(8),"big"),382)
            b.sendall(b'0')
            with self.assertRaises(RuntimeError):
                G["announce"](a,382)

    def test_worker_dies_before_announce(self):
        # The relay inherits stdout. communicate() cannot see EOF until both
        # processes are gone. Exec of the inert stand-in would print a second line.
        code="""import os,runpy,sys
g=runpy.run_path(sys.argv[1])['Gate'](None)
fd=os.open(os.devnull,os.O_RDONLY)
cmd=[sys.executable,'-I','-B','-S','-c','print("unexpected exec")']
g.spawn(cmd,pass_fds=(fd,),close_fds=True,start_new_session=True)
os.write(1,b'spawned')
os._exit(43)
"""
        r=subprocess.run(PY+[code,str(HERE/"guard.py")],stdout=subprocess.PIPE,timeout=11)
        self.assertEqual((r.returncode,r.stdout),(43,b"spawned"))

    def test_gate_waits_then_execs_same_pid_with_wire(self):
        for label in ("original","llama","mlx"):
            a,b=socket.socketpair()
            rx,tx=socket.socketpair()
            with self.subTest(arm=label),a,b,rx,tx:
                gate=G["Gate"](a)
                cmd=PY+["import os,sys;os.write(int(sys.argv[1]),(str(os.getpid())+' '+sys.argv[2]).encode())",
                        str(tx.fileno()),label]
                with gate.spawn(cmd,pass_fds=(tx.fileno(),),close_fds=True,start_new_session=True) as p:
                    tx.close()
                    self.assertFalse(select.select([rx],[],[],.08)[0])
                    with self.assertRaises(ValueError):
                        gate.admit(p.pid+1)
                    b.sendall(b"1")
                    gate.admit(p.pid)
                    self.assertEqual(int.from_bytes(b.recv(8),"big"),p.pid)
                    self.assertEqual(p.wait(timeout=4),0)
                    self.assertEqual(rx.recv(128),f"{p.pid} {label}".encode())
                    with self.assertRaises(ValueError):
                        gate.admit(p.pid)
                    with self.assertRaises(ValueError):
                        gate.spawn(cmd,pass_fds=(4,),close_fds=True,start_new_session=True)

    def test_rejected_pid_cannot_exec(self):
        a,b=socket.socketpair()
        rx,tx=socket.socketpair()
        with a,b,rx,tx:
            gate=G["Gate"](a)
            with gate.spawn(PY+["raise SystemExit(42)"],pass_fds=(tx.fileno(),),
                            close_fds=True,start_new_session=True) as p:
                b.sendall(b"0")
                with self.assertRaises(RuntimeError):
                    gate.admit(p.pid)
                self.assertEqual(p.wait(timeout=4),125)

    def test_only_model_collector_is_wrapped(self):
        def entry(*,on_spawn):
            return live(on_spawn)
        def inspect(callback):
            return collect,callback
        o=G["checked"](HERE.parent/"ProjectBackendObserver/observer.py",G["RUNNER"])
        fn,callback=G["guarded"](dict(o,main=entry,live=inspect),None)
        self.assertIs(fn.__globals__["subprocess"].Popen.__self__,callback.__self__)
        self.assertIs(fn.__globals__["subprocess"].TimeoutExpired,subprocess.TimeoutExpired)
        self.assertIsInstance(callback.__self__,G["Gate"])
        self.assertIs(fn.__kwdefaults__["sampler"],o["watch"])
        self.assertIs(o["collect"].__globals__["subprocess"],subprocess)
        self.assertIs(o["watch"].__globals__["subprocess"],subprocess)

    def test_no_queue_or_unexpected_action(self):
        with self.assertRaises(ValueError):
            G["main"](["seal"])
        with patch.dict(os.environ,{},clear=True),patch.dict(G["main"].__globals__,
                checked=lambda *_:{"STEPS":["OS_REQUIRE_POWER"]}):
            with self.assertRaises(ValueError):
                G["main"](["run"])

    def test_recipe(self):
        if not (HERE.parents[1]/"scripts/first_read/backend_verify.py").exists():
            return
        build=G["checked"](HERE/"build.py",G["BUILD"])
        objs=["lib/OscillaCore.o",*["lib/test%d.o"%i for i in range(20)]]
        with self.assertRaises(ValueError):
            build["settings"](objs[1:])
        with self.assertRaises(ValueError):
            build["settings"]([*objs[1:],"lib/OscillaEngine.o"])
        steps=build["settings"](objs)
        self.assertEqual(len(steps),9)
        self.assertEqual(len({job[-1] for job in steps}),len(steps))
        self.assertIn("objects/Engine.cpp.o",steps[-2])
        self.assertEqual(steps[-1][-5:],["-lggml","-lggml-base","-Wl,-rpath,@loader_path/../build/bin","-o","backend_llama"])
        self.assertEqual(build["R"]["STAGE"],build["STAGE"])

    def test_sources(self):
        first=HERE/"build.py"
        with self.assertRaises(ValueError):
            G["checked"](first,"a"*64)
        self.assertEqual(G["RUNNER"],G["sha256"]((HERE.parent/"ProjectBackendObserver/observer.py").read_bytes()).hexdigest())


class ProcessOwnership(unittest.TestCase):
    def test_live_lease_then_exec(self):
        code=HEADER+"""import runpy
g=runpy.run_path(sys.argv[1])['Gate'](channel)
fd=os.open(os.devnull,os.O_RDONLY)
with g.spawn([sys.executable,'-I','-B','-S','-c','raise SystemExit(17)'],
             pass_fds=(fd,),close_fds=True,start_new_session=True) as p:
    g.admit(p.pid)
    sys.exit(p.wait(timeout=4))
"""
        self.assertEqual(execute(PY+[code,str(HERE/"guard.py")]),17)

    def test_reap(self):
        start=HEADER+"""trial=subprocess.Popen([sys.executable,"-I","-B","-S","-c","import time;time.sleep(6)"],
                       close_fds=True,start_new_session=True)
channel.sendall(trial.pid.to_bytes(8,'big'))
assert channel.recv(1)==b'1'
"""
        self.assertEqual(execute(PY+[start+"trial.terminate();trial.wait()"]),0)
        self.assertEqual(execute(PY+[start+"sys.exit(1)"]),125)

    def test_owner_mismatch(self):
        with subprocess.Popen(PY+["import time;time.sleep(3)"],start_new_session=True) as proc:
            try:
                with self.assertRaises(ValueError):
                    G["Watch"](proc.pid,os.getppid())
                self.assertIsNone(proc.poll())
            finally:
                proc.terminate()
                proc.wait()


if __name__=="__main__":
    if "--process" in sys.argv:
        sys.argv.remove("--process")
    else:
        del ProcessOwnership
    unittest.main()

"""Model-free, one-operation owner. No source path or caller-supplied computation."""
from pathlib import Path
from hashlib import sha256
import os,runpy,secrets,subprocess,sys,threading,time,tempfile

ROOT=Path(__file__).resolve().parent
CLIENT=ROOT/'requester.py'
io=runpy.run_path(str(CLIENT))
receive,send=io['receive'],io['send']
POSITIONS=('control','before_commit','during_commit','queued')
EPOCHS=bytes((7,19))

def require(v):
    if not v:raise ValueError('refused')

def reserve(folder,token):
    """One immutable reservation per trial. Fail closed even on a partial file."""
    require(folder.resolve(strict=True)==folder and folder.parent==ROOT and
            folder.stat().st_mode&0o777==0o700 and type(token) is bytes and len(token)==18)
    with os.fdopen(os.open(folder/'spent',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'wb') as f:
        require(f.write(sha256(token).digest())==32)
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)

def audit(folder,token):
    """Read just the fixed-size use record against an independent original identifier."""
    require(folder.resolve(strict=True)==folder and folder.parent==ROOT and
            folder.stat().st_mode&0o777==0o700 and type(token) is bytes and len(token)==18)
    with os.fdopen(os.open(folder/'spent',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        require(os.fstat(f.fileno()).st_nlink==1 and f.read(33)==sha256(token).digest())
    return True

def compute():
    # High-bit synthetic input is created in owner memory after requester exec.
    private=bytes(x|128 for x in secrets.token_bytes(32))
    return b'1' if sum(private)%2 else b'0'

class Authority:
    def __init__(self,token):
        require(type(token) is bytes and len(token)==18)
        self.token=token
        self.epochs=bytearray(EPOCHS)
        self.spent=False
        self.attempted=False
        self.lock=threading.Lock()
        self.requested=threading.Event()
        self.events=[]

    def take(self,folder,request):
        with self.lock:
            require(not self.spent and not self.requested.is_set() and request==b'Q'+self.token and
                    self.token[16:]==self.epochs)
            reserve(folder,self.token)
            self.spent=True
            self.events.append('reserved')

    def withdraw(self,scope):
        self.events.append('requested')
        self.requested.set()
        with self.lock:
            self.epochs[scope]+=1
            self.events.append('effective')

    def commit(self,fd,result,position,scope,deadline):
        require(result in (b'0',b'1'))
        worker=None
        with self.lock:
            require(self.spent and not self.attempted)
            self.attempted=True
            if self.token[16:]!=self.epochs or self.requested.is_set():
                self.events.append('denied')
                return
            self.events.append('validated')
            if position=='during_commit':
                worker=threading.Thread(target=self.withdraw,args=(scope,),daemon=True)
                worker.start()
                require(self.requested.wait(max(0,deadline-time.monotonic())))
            send(fd,result,deadline)
            self.events.append('committed')
        if worker:
            worker.join(max(0,deadline-time.monotonic()))
            require(not worker.is_alive())

def run(folder,position,scope=0):
    require(position in POSITIONS and type(scope) is int and scope in (0,1))
    require(folder.resolve(strict=True)==folder and folder.parent==ROOT and
            folder.stat().st_mode&0o777==0o700)
    a=Authority(secrets.token_bytes(16)+EPOCHS)
    events=a.events
    end=time.monotonic()+2
    readfd,writefd=os.pipe()
    try:
        with subprocess.Popen([sys.executable,'-I','-B','-S',str(CLIENT),str(readfd)],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0,
                pass_fds=(readfd,),cwd=folder,env={}) as child:
            try:
                inp,out=child.stdin.fileno(),child.stdout.fileno()
                send(inp,a.token,end)
                a.take(folder,receive(out,19,end))
                result=compute()
                events.append('computed')
                if position=='before_commit':a.withdraw(scope)
                a.commit(writefd,result,position,scope,end)
                os.close(writefd)
                writefd=None
                if position=='queued':a.withdraw(scope)
                revoked=position!='control'
                if revoked:
                    require('effective' in events)
                    send(inp,b'X',end)
                    require(receive(out,1,end)==b'K')
                    events.append('acknowledged')
                else:send(inp,b'L',end)
                queued=int('committed' in events)
                events.append('read_enabled')
                send(inp,b'R',end)
                reply=receive(out,2,end)
                require(reply==(b'N' if not queued else b'D' if revoked else b'A'))
                events.append({b'N':'empty',b'D':'discarded',b'A':'accepted'}[reply])
                require(child.wait(timeout=max(0,end-time.monotonic()))==0)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=1)
    finally:
        os.close(readfd)
        if writefd is not None:os.close(writefd)
    require(audit(folder,a.token))
    def after(key):
        return int(key in events and queued and events.index(key)<events.index('committed'))
    return dict(schedule=position,scope=scope,events=events,source_bytes_sent=0,
                result_bytes_committed=queued,queued_at_effect=queued if revoked else 0,committed_after_request=after('requested'),
                committed_after_effect=after('effective'),queued_at_ack=queued if revoked else 0,
                visible_after_ack=int(reply==b'D'),accepted=int(reply==b'A'))

def demo():
    for position in POSITIONS:
        for scope in range(1 if position=='control' else 2):
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                yield run(Path(folder),position,scope)

if __name__=='__main__':
    import json
    print(json.dumps(list(demo()),indent=2))

"""Scripted events only. No operating system interfaces, timers, files or workers."""
from contextlib import contextmanager
from types import SimpleNamespace as Box
from pathlib import PurePosixPath

SLICE = 10_000_000


def need(ok, why):
    if not ok:
        raise ValueError(why)


class Events:
    """Per-child kqueue. Bind arm to 273's injected owner after adoption."""
    def __init__(self, fixture, identity):
        need(fixture.synthetic_only is True and fixture.synthetic_identity==identity,'disabled')
        self.fixture,self.proc,self.s=fixture,identity,fixture.select
        self.busy=self.exited=self.closed=False
        self.last=fixture.link.now()
        self.q=self.s.kqueue()
        try:
            need(self.q.fileno()>4 and fixture.inheritable(self.q.fileno()) is False,'queue custody')
            pid,gen=identity
            need(type(pid) is int and pid>1 and type(gen) is str and len(gen)==64,'identity')
            self.check()
            # Register once. Do not discard a pending exit while switching interests.
            self.change(pid,self.s.KQ_FILTER_PROC,self.s.KQ_EV_ADD|self.s.KQ_EV_ENABLE,
                        self.s.KQ_NOTE_EXIT)
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.closed:
            self.closed=True
            self.q.close()

    def check(self):
        need(not self.closed and not self.fixture.stop[0],'closed or cancelled')
        link=self.fixture.link
        link.check()
        now=link.now()
        need(type(now) is int and self.last<=now<link.deadline,'clock or deadline')
        self.last=now
        return now

    def change(self,fd,filt,flags,fflags=0):
        event=self.s.kevent(fd,filter=filt,flags=flags,fflags=fflags)
        need(self.q.control([event],0,0)==[],'registration')

    @contextmanager
    def arm(self,interest,fd,proc):
        s=self.s
        p=self.fixture.pipe
        need(not self.busy and type(fd) is int and fd>=3 and
             ((p.stage=='output' and proc is None) or
              (p.stage!='output' and not self.exited and proc==self.proc)), 'watch identity')
        self.check()
        if interest=='stdout_change':
            target,filt,notes=p.out,s.KQ_FILTER_VNODE,s.KQ_NOTE_WRITE|s.KQ_NOTE_EXTEND
        elif interest=='frame_read':
            target,filt,notes=p.fds['frame.r'],s.KQ_FILTER_READ,0
        else:
            need(interest in ('link_read','link_write'),'interest')
            target=p.link.sock.fileno()
            filt,notes=(s.KQ_FILTER_READ if interest=='link_read' else s.KQ_FILTER_WRITE),0
        need(fd==target and fd!=self.q.fileno(),'wrong descriptor')
        self.busy=True
        self.interest,self.fd,self.filt,self.notes,self.current=interest,fd,filt,notes,proc
        try:
            self.change(fd,filt,s.KQ_EV_ADD|s.KQ_EV_ENABLE,notes)
            try:yield self
            finally:self.change(fd,filt,s.KQ_EV_DELETE)
        except BaseException:
            self.close()
            raise
        finally:self.busy=False

    def extent(self):
        need(self.busy and self.interest=='stdout_change','extent')
        return self.fixture.fstat(self.fd).st_size

    def next_until(self,limit):
        need(self.busy and type(limit) is int and limit<=self.fixture.link.deadline,'limit')
        s=self.s
        for _ in range(128):
            now=self.check()
            if now>=limit:return 'tick',None
            batch=self.q.control(None,2,min(SLICE,limit-now)/1e9)
            after=self.check()
            seen=set()
            for e in batch:
                pair=e.filter,e.ident
                need(not e.flags&s.KQ_EV_ERROR and pair not in seen,'kernel event')
                seen.add(pair)
                if pair==(s.KQ_FILTER_PROC,self.proc[0]):
                    need(not self.exited and e.fflags&s.KQ_NOTE_EXIT,'process event')
                    self.exited=True
                else:
                    need(pair==(self.filt,self.fd),'crossed event')
                    if self.notes:need(e.fflags&self.notes,'vnode')
                    if e.flags&s.KQ_EV_EOF:
                        need(self.filt==s.KQ_FILTER_READ,'unexpected closure')
            if self.exited and self.current is not None:
                return 'exit',self.proc
            if (self.filt,self.fd) in seen:
                return self.interest,self.fd
            if after>=limit:return 'tick',None
        raise ValueError('unproductive wait')


class Fake:
    """A split frame, EOF and either one or two notification batches."""
    KQ_FILTER_PROC, KQ_FILTER_VNODE, KQ_FILTER_READ, KQ_FILTER_WRITE = -5, -4, -1, -2
    KQ_EV_ADD, KQ_EV_ENABLE, KQ_EV_DELETE, KQ_EV_ERROR, KQ_EV_EOF = 1, 4, 2, 16384, 32768
    KQ_NOTE_EXIT, KQ_NOTE_WRITE, KQ_NOTE_EXTEND = 0x80000000, 2, 4

    def __init__(self, frame, stdout, fault):
        self.output, self.stdout = b'', stdout
        self.parts = [frame[:9], frame[9:], b'']
        self.fault = fault
        self.ns = 100
        self.reads = 0
        self.closed = self.exit_seen = self.queue_closed = False

    def clock(self):
        self.ns += 1
        return self.ns

    def getpgid(self, pid): return pid
    def getsid(self, pid): return pid + (self.fault == 'group')
    def get_inheritable(self, fd): return False
    def fstat(self, fd): return Box(st_size=len(self.output) if fd == 11 else 0)
    def pread(self, fd, count, offset): return self.output[offset:offset+count]

    def read(self, fd, cap):
        need(fd == 6 and self.parts and len(self.parts[0]) <= cap, 'frame read')
        return self.parts.pop(0)

    def close(self, fd):
        need(fd == 9 and not self.closed, 'reply close')
        self.closed = True

    def kevent(self, ident, **args): return Box(ident=ident, **args)
    def kqueue(self):
        return Box(fileno=lambda:22, close=lambda:setattr(self,'queue_closed',True), control=self.control)

    def control(self, changes, count, timeout):
        if changes:
            item, = changes
            if item.filter == self.KQ_FILTER_PROC:
                need(item.ident == 99 and item.fflags == self.KQ_NOTE_EXIT, 'process watch')
            else:
                self.pending = None if item.flags == self.KQ_EV_DELETE else item
            return []
        need(count == 2 and 0 < timeout <= .01 and self.reads < 5, 'event bound')
        self.reads += 1
        if self.pending.filter == self.KQ_FILTER_READ:
            need(self.parts and not self.closed, 'split frame')
            if not self.parts[0]:
                self.pending.flags = self.KQ_EV_EOF
            return [self.pending]
        need(self.closed and not self.exit_seen, 'reply ordering')
        previous = self.output
        self.output = self.stdout
        if self.fault == 'separate' and not previous:
            return [self.pending]
        self.exit_seen = True
        row = Box(filter=self.KQ_FILTER_PROC,ident=99,flags=self.KQ_EV_EOF,fflags=self.KQ_NOTE_EXIT)
        return [row] if self.fault == 'no_write' or previous else [self.pending, row]


def replay(audit, ticket, binary, actions, fault='separate'):
    """Use the original receiver and end checks with only fake dependencies."""
    need(fault in ('separate','simultaneous','no_write','early','group'), 'scenario')
    os = select = Fake(audit.FRAME, audit.OUT, fault)
    clock, require, digest, encode = os.clock, need, audit.sha, audit.enc
    folder = PurePosixPath('virtual')
    saved, stop = {}, [False]
    owner, check = {'save':saved.__setitem__}, saved.__getitem__
    t = dict(handoff=100, deadline=2_000_000_100)
    io, d = Box(handles={'frame.r':6, 'ack.w':9}), 7
    out, err = Box(fileno=lambda:11), Box(fileno=lambda:12)
    A = dict(FRAME=audit.FRAME, ACK=audit.ACK, STDOUT=audit.OUT)
    def active(): need(not stop[0], 'cancelled')
    def store(obj, raw): saved['wire'] = raw
    def send(obj, raw):
        need(raw == audit.ACK and saved['wire'] == audit.FRAME+raw, 'reply')
        if fault == 'early': os.output = audit.OUT
    def waited():
        need(os.exit_seen, 'unconfirmed')
        return 0
    R = {'Endpoints':Box(store=store, restore=lambda obj:saved['wire'], send=send)}
    G = {'group_live':lambda pid:False}
    child = Box(pid=99, poll=waited, wait=waited)
    time = Box(sleep=lambda delay:need(False, 'unexpected wait'))

    def _finish(proc,G,check,t):
        while True:
            check()
            status=proc.poll()
            if status is not None:break
            time.sleep(.005)
        t['direct_exit']=clock()  # upper bound at waitpid, not kernel exit time
        require(status==0 and proc.wait()==0,'worker status')
        t['reap']=clock()
        require(G['group_live'](proc.pid) is False,'group live')
        t['clear']=clock()
        check()

    def receive():
        pid=child.pid
        require(os.getpgid(pid)==os.getsid(pid)==pid,'isolated session')
        generation=digest(encode([ticket,binary,pid,t['handoff']]))
        ident=(pid,generation)
        rx=io.handles['frame.r']
        write=io.handles['ack.w']
        class Channel:
            store=R['Endpoints'].store
            restore=R['Endpoints'].restore
            send=R['Endpoints'].send
            def now(self):
                active()
                now=clock()
                require(now<t['deadline'] and os.fstat(err.fileno()).st_size==0,'channel')
                return now
        channel=Channel()
        channel.folder,channel.tx=d,write
        class Record:
            def __init__(self):self.q=select.kqueue()
            def fileno(self):return self.q.fileno()
            def close(self):self.q.close()
            def control(self,*args):
                rows=self.q.control(*args)
                for row in rows:
                    if row.filter==select.KQ_FILTER_VNODE:
                        t.setdefault('vnode',clock())
                return rows
        class Darwin:
            kqueue=Record
            def __getattr__(self,key):return getattr(select,key)
        fixture=Box(synthetic_only=True,synthetic_identity=ident,select=Darwin(),stop=stop,
                    inheritable=os.get_inheritable,fstat=os.fstat,
                    link=Box(now=clock,deadline=t['deadline'],check=channel.now),
                    pipe=Box(stage='frame',out=out.fileno(),fds=io.handles))
        events=Events(fixture,ident)
        try:
            t['registered']=channel.now()
            adoption=encode(dict(ticket=ticket,binary=binary,pid=pid,group=pid,session=pid,
                                  generation=generation,handoff=t['handoff'],registered=t['registered'],
                                  actions=actions))
            owner['save'](folder/'adoption',adoption)
            require(check(folder/'adoption')==adoption,'adoption custody')
            data=bytearray()
            with events.arm('frame_read',rx,ident) as armed:
                while True:
                    event=armed.next_until(min(t['deadline'],channel.now()+500_000_000))
                    if event==('tick',None):continue
                    require(event==('frame_read',rx),'frame event')
                    try:part=os.read(rx,1377-len(data))
                    except BlockingIOError:continue
                    if not part:break
                    data.extend(part)
                    require(len(data)<=1376,'surplus')
            require(bytes(data)==A['FRAME'] and os.fstat(out.fileno()).st_size==0,'frame')
            t['frame_eof']=channel.now()
            channel.store(A['FRAME']+A['ACK'])
            require(channel.restore()==A['FRAME']+A['ACK'],'readback')
            t['readback']=channel.now()
            fixture.pipe.stage='released'
            with events.arm('stdout_change',out.fileno(),ident) as armed:
                require(armed.extent()==0,'early output')
                t['armed']=channel.now()
                channel.send(A['ACK'])
                require(armed.extent()==0,'early stdout')
                t['before_ack_close']=channel.now()
                os.close(io.handles.pop('ack.w'))
                # Vnode and process exit may arrive in the same kevent batch.
                while True:
                    event=armed.next_until(min(t['deadline'],channel.now()+500_000_000))
                    if event==('tick',None):continue
                    require(event in (('stdout_change',out.fileno()),('exit',ident)),'wake')
                    size=armed.extent()
                    require(size in (0,3),'extent')
                    if size==3:
                        require(os.pread(out.fileno(),4,0)==A['STDOUT'],'output')
                        if 'stdout' not in t:
                            t['stdout']=channel.now()
                            t['deadline']=min(t['deadline'],t['stdout']+250_000_000)
                            fixture.link.deadline=t['deadline']
                    if event==('exit',ident):break
                t['exit_note']=channel.now()
                require('vnode' in t and 'stdout' in t and size==3,'no write notification')
            _finish(child,G,channel.now,t)
            require(os.pread(out.fileno(),4,0)==A['STDOUT'] and not os.fstat(err.fileno()).st_size,
                    'changed files')
            return pid,generation
        finally:events.close()

    receive()
    need(os.queue_closed and not os.parts, 'cleanup')
    t['closed'] = clock()
    return t, saved[folder/'adoption']

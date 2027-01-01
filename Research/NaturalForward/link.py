"""One position, preconnected AF_UNIX only. No connect, listen, launch or journal writer."""
from hashlib import sha256
import socket
from struct import Struct

HEADER = Struct("!4sI")
CAP = 8 << 20
FLOW = ((b"MARK",65536),(b"PRE1",40),(b"END1",1376),(b"ACK1",40),(b"OUT1",CAP))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def guarded(fn):
    def check(self,*args,**kw):
        try:
            self.check()
            result=fn(self,*args,**kw)
            self.check()
            return result
        except BaseException:
            self.close()
            raise
    return check


class Link:
    """Consumes exclusive ownership of a fresh socketpair end. Single caller."""
    def __init__(self, sock, *, owner, deadline, clock, cancelled, observations):
        need(type(sock) is socket.socket and sock.family==socket.AF_UNIX
             and sock.type==socket.SOCK_STREAM and sock.fileno()>2 and not sock.get_inheritable()
             and sock.getsockname() in ("",b"") and sock.getpeername() in ("",b""), "endpoint")
        need(type(owner) is bool and type(deadline) is int and deadline>0, "role")
        sock.setblocking(False)
        self.sock,self.owner,self.deadline,self.now,self.cancelled=sock,owner,deadline,clock,cancelled
        self.i=self.last=0
        self.rx=bytearray()
        self.tx=None
        self.sent=b""
        self.dead=False
        self.observations,self.edges=observations,{}
        self.before_close=None
        self.released=False

    def close(self):
        self.dead=True
        self.sock.close()

    def check(self):
        need(not self.dead and self.cancelled() is False,"closed or cancelled")
        edges=self.observations()
        t=self.now()
        names={"first","frame_eof","ack_closed","complete","exit"}
        need(type(edges) is dict and set(edges)<=names and self.edges.items()<=edges.items()
             and all(type(v) is int and 0<=v<=t for v in edges.values()),"observation drift")
        for key,prev in (("frame_eof","first"),("ack_closed","frame_eof"),
                         ("complete","ack_closed"),("exit","ack_closed")):
            if key in edges:need(prev in edges and edges[prev]<=edges[key],"observation order")
        if "first" in edges:
            need(self.i>=2,"early frame")
            self.deadline=min(self.deadline,edges["first"]+2_000_000_000)
        if "ack_closed" in edges:
            need(self.i>=4 and (self.owner or self.before_close is not None
                                and self.before_close<=edges["ack_closed"]),"early release")
        if "complete" in edges:self.deadline=min(self.deadline,edges["complete"]+250_000_000)
        self.edges=edges.copy()
        need(type(t) is int and self.last<=t<self.deadline,"deadline")
        self.last=t

    def _role(self,tag,writing):
        need(self.i<len(FLOW) and FLOW[self.i][0]==tag and
             (self.owner==(self.i%2==0))==writing,"order")

    def _length(self,n):
        size=FLOW[self.i][1]
        need(0<n<=size and (self.i in (0,4) or n==size),"length")

    def _quiet(self):
        if self.owner and self.i==4: return  # peer's write half has already closed
        try:self.sock.recv(1,socket.MSG_PEEK)
        except BlockingIOError:return
        raise ValueError("premature bytes or closure")

    def _flush(self):
        try:n=self.sock.send(self.tx[:65536])
        except BlockingIOError:return False
        need(n>0,"send")
        self.tx=self.tx[n:]
        if self.tx:return False
        self.tx=None
        self.i+=1
        return True

    @guarded
    def push(self,tag,raw=None):
        """Owner queues a record once, then calls with no bytes to service backpressure."""
        need(self.owner,"owner only")
        self._role(tag,True)
        if self.tx is None:
            need(type(raw) is bytes,"payload")
            self._length(len(raw))
            if tag==b"END1":
                need("frame_eof" in self.edges,"missing frame observations")
                need(raw[:40]==b"FITEND01"+self.pin,"frame binding")
                self.expect=b"FITACK01"+sha256(raw).digest()
                self.deadline=min(self.deadline,self.last+2_000_000_000)
            if tag==b"OUT1":
                need(len(self.edges)==5,"missing exit")
                need(raw.endswith(b"\n") and b"\n" not in raw[:-1],"stdout")
                self.deadline=min(self.deadline,self.last+250_000_000)
            self.tx=memoryview(HEADER.pack(tag,len(raw))+raw)
        else:
            need(raw is None,"duplicate")
        self._quiet()
        done=self._flush()
        if done and tag==b"OUT1":self.sock.shutdown(socket.SHUT_WR)
        return done

    @guarded
    def pull(self,tag):
        """At most one bounded recv. None means retry. ACK and stdout require actual EOF."""
        self._role(tag,False)
        length=HEADER.size
        if len(self.rx)>=HEADER.size:
            length+=HEADER.unpack_from(self.rx)[1]
        # A failed coordinator also produces socket EOF. Require an explicit
        # completion byte emitted only by close_reply after the last quiet check.
        if self.i==3 and len(self.rx)>=HEADER.size:length+=1
        want=length-len(self.rx)
        try:data=self.sock.recv(min(want or 1,65536))
        except BlockingIOError:return None
        if want==0:
            need(data==b"" and self.i>=3,"trailing bytes")
        else:
            need(data,"partial EOF")
            if not self.rx and self.i==2:
                self.deadline=min(self.deadline,self.last+2_000_000_000)
            self.rx.extend(data)
            if len(self.rx)<HEADER.size:return None
            kind,n=HEADER.unpack_from(self.rx)
            need(kind==tag,"type")
            self._length(n)
            if len(self.rx)<HEADER.size+n or self.i>=3:return None
            self._quiet()
        raw=bytes(self.rx[HEADER.size:])
        if tag==b"PRE1":need(raw.startswith(b"FITPRE01") and any(raw[8:]),"prefix")
        if tag==b"PRE1":self.pin=raw[8:]
        if tag==b"ACK1":
            need(raw==self.expect+b"C","ack")
            raw=raw[:-1]
        if tag==b"END1":need("frame_eof" in self.edges,"missing frame observations")
        if tag==b"OUT1":need(len(self.edges)==5 and self.released,"missing exit")
        self.rx.clear()
        self.i+=1
        return raw

    @guarded
    def send(self,msg):
        """Control writes must complete synchronously. A blocked write is a refusal."""
        need(not self.owner and type(msg) is bytes,"coordinator only")
        tag=b"PRE1" if not self.sent else b"ACK1"
        self._role(tag,True)
        self._length(len(msg))
        self._quiet()
        self.tx=memoryview(HEADER.pack(tag,len(msg))+msg)
        need(self._flush(),"blocked control")
        self.sent+=msg
        return len(msg)

    @guarded
    def close_reply(self):
        need(not self.owner and self.i==4 and len(self.sent)==80,"close order")
        need(not self.released,"duplicate close")
        self._quiet()
        self.before_close=self.last
        need(self.sock.send(b"C")==1,"incomplete close")
        self.sock.shutdown(socket.SHUT_WR)
        self.released=True
        return True

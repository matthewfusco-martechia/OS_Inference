"""Disabled exit protocol for a future, separately registered, 16K trial.

No models, process launcher or timers. A single parent owns every operation.
"""
from hashlib import sha256
import os
import stat


COMMAND = "0df3ff7be52f27dc1156997d0c10c948b41cd4b014f1ce777ceb52a0079c4d48"
TAIL = b'            FileHandle.standardOutput.write(json)\n            stream("\\n")\n'
ACK = b"\x2b"
PAUSE = b'''            var permission: UInt8 = 0
            guard Darwin.read(STDIN_FILENO, &permission, 1) == 1, permission == 0x2b else {
                throw Usage("Missing final observer acknowledgment")
            }
'''
LIMIT = 1 << 20


def require(ok, why):
    if not ok:
        raise ValueError(why)


def splice(source):
    """Modify only the final branch of the prepared diagnostic command."""
    require(type(source) is bytes and sha256(source).hexdigest()==COMMAND, "wrong reader")
    require(source.count(TAIL)==1 and source.endswith(TAIL+b"        }\n    }\n}\n"), "output boundary")
    return source.replace(TAIL, TAIL+PAUSE)


def complete(fd):
    """The pinned probe writes compact JSON then one LF to a private tempfile.

    A complete frame permits teardown. Exit, output, timings, samples and KV
    state must still pass the original independent checks.
    """
    s=os.fstat(fd)
    require(stat.S_ISREG(s.st_mode) and s.st_size<=LIMIT, "output descriptor")
    if not s.st_size:
        return None
    if os.pread(fd,1,s.st_size-1)!=b"\n":
        return None
    blob=os.pread(fd,s.st_size,0)
    require(len(blob)==s.st_size and blob.count(b"\n")==1 and
            blob.startswith(b"{") and blob.endswith(b"}\n"), "ambiguous frame")
    return len(blob),sha256(blob).digest()


class ExitBarrier:
    """One owner, one stdout temporary file, one anonymous stdin pipe.

    Call advance instead of dispatching the next sample. Observe performs
    the whole existing guarded operation synchronously, including validation.
    A raised error permanently closes this protocol. It cannot acknowledge
    a failed sample. The supervisor remains responsible for bounded cleanup.
    """
    def __init__(self,out_fd,write_fd):
        read_stat,write_stat=os.fstat(out_fd),os.fstat(write_fd)
        require(stat.S_ISREG(read_stat.st_mode) and read_stat.st_size==0, "stale output")
        require(stat.S_ISFIFO(write_stat.st_mode), "ack pipe")
        self.output=out_fd
        self.writer=write_fd
        self.samples=0
        self.frame=None
        self.phase="live"

    def advance(self,observe=None):
        """Return True only after a single release. No sleeping or reaping."""
        require(self.phase=="live", "not live")
        self.phase="checking"
        try:
            self.frame=complete(self.output)
            if self.frame is None and observe is not None:
                self.phase="sampling"
                observe()
                self.samples+=1
                self.frame=complete(self.output)
            if self.frame is None:
                self.phase="live"
                return False
            require(self.samples>=2,"too few samples")
            require(os.write(self.writer,ACK)==len(ACK),"failed release")
            self.phase="sent"
            return True
        except BaseException:
            self.phase="failed"
            raise

    def confirm(self,exit_code):
        """Use only after external wait4. No synthetic success on disappearance."""
        require(self.phase=="sent","release missing")
        self.phase="failed"
        require(type(exit_code) is int and exit_code==0,"unclean exit")
        require(complete(self.output)==self.frame, "changed after release")
        self.phase="closed"

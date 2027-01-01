"""Compare an immutable descriptor snapshot twice without a second full-sized copy."""
import os
import stat


def need(value, label):
    if not value:
        raise ValueError(label)


STRIPE=1<<20

def bytes_equal(f,path,expected):
    """Compare every byte with an immutable pre-exit copy and keep file offset untouched."""
    need(type(expected) is bytes and len(expected)>0 and path.resolve(strict=True)==path,'reference')
    size=len(expected)
    fd=f.fileno()
    st=os.fstat(fd)
    need(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode)==0o600 and st.st_uid==os.getuid() and
         st.st_size==size and st.st_nlink==1 and os.path.samestat(st,path.lstat()),'comparison source')
    position=f.tell()
    view=memoryview(expected)
    for start in range(0,size,STRIPE):
        width=min(STRIPE,size-start)
        chunk=os.pread(fd,width,start)
        need(len(chunk)==width and chunk==view[start:start+width],'byte comparison')
        del chunk
    end=os.fstat(fd)
    need(os.pread(fd,1,size)==b'' and f.tell()==position and end.st_size==size and
         end.st_ctime_ns==st.st_ctime_ns and end.st_mtime_ns==st.st_mtime_ns and
         os.path.samestat(st,end) and os.path.samestat(end,path.lstat()),'post-scan identity')
    return True

def independent(path,expected):
    """Open a separate descriptor and use an independently advanced read cursor."""
    info=path.lstat()
    need(type(expected) is bytes and len(expected)>0 and path.resolve(strict=True)==path and
         stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode)==0o600 and
         info.st_uid==os.getuid() and info.st_size==len(expected) and info.st_nlink==1,'input identity')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW),'rb',buffering=0) as f:
        need(os.fstat(f.fileno())==info,'reopened descriptor')
        basis=memoryview(expected)
        scratch=memoryview(bytearray(min(STRIPE,len(expected))))
        cursor=0
        while cursor<len(expected):
            width=min(STRIPE,len(expected)-cursor)
            part=scratch[:width]
            need(f.tell()==cursor and f.readinto(part)==width and part==basis[cursor:cursor+width],'independent bytes')
            cursor+=width
        need(f.read(1)==b'' and f.tell()==len(expected),'extent')
        end=os.fstat(f.fileno())
        need(end.st_size==info.st_size and end.st_nlink==1 and end.st_ctime_ns==info.st_ctime_ns and
             end.st_mtime_ns==info.st_mtime_ns and os.path.samestat(info,end) and os.path.samestat(end,path.lstat()),'independent identity')
    return True

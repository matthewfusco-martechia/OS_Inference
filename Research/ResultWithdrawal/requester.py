"""Cooperative requester. The only input channels are anonymous pipes."""
import os
import sys
import time
import select

def receive(fd,count,deadline):
    data=bytearray()
    while len(data)<count:
        delay=deadline-time.monotonic()
        if delay<=0 or not select.select([fd],[],[],delay)[0]:
            raise TimeoutError
        piece=os.read(fd,count-len(data))
        if not piece:break
        data.extend(piece)
    return bytes(data)

def send(fd,frame,deadline):
    delay=deadline-time.monotonic()
    if not 0<len(frame)<=32 or delay<=0 or not select.select([],[fd],[],delay)[1]:
        raise TimeoutError
    if os.write(fd,frame)!=len(frame):raise OSError

def main():
    deadline=time.monotonic()+2
    result_fd=int(sys.argv[1])
    token=receive(0,18,deadline)
    if len(token)!=18:return 2
    send(1,b'Q'+token,deadline)
    status=receive(0,1,deadline)
    if status==b'X':
        send(1,b'K',deadline)  # Withdrawal acknowledged while the result pipe stays unread.
    elif status!=b'L':return 2
    if receive(0,1,deadline)!=b'R':return 2
    result=receive(result_fd,2,deadline)  # Up to one constrained byte, then EOF.
    if result not in (b'',b'0',b'1'):return 2
    if status==b'L' and not result:return 2
    send(1,b'N' if not result else b'D' if status==b'X' else b'A',deadline)
    return 0

if __name__=='__main__':sys.exit(main())

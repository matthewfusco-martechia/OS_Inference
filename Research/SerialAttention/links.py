"""Supplement after independent full-wire checks. Only the 5,632-byte headers are used."""
from hashlib import sha256
import re
FIELDS='pre q k v rq rk codes scales biases dk dv context o residual post gate up silu active down hidden'.split()
ROLES=(('pre','q'),('pre','k'),('pre','v'),('context','o'),('post','gate'),('post','up'),('active','down'))
def sha(b):return sha256(b).hexdigest()
def need(x,msg):
    if not x:raise ValueError(msg)
def ledger(header,pin):
    need(type(header) is bytes and sha(header)==pin and re.fullmatch(b'[0-9a-f]{5632}',header),'identity')
    z=[header[n:n+64].decode() for n in range(0,len(header),64)]
    need(sha(header[128:])==z[1] and all(h not in ('0'*64,sha(b'')) for h in z),'ledger')
    return z
def compare(old,new,*,old_sha,new_sha,stock119,plain131):
    a=ledger(old,old_sha)
    b=ledger(new,new_sha)
    need(a[0]==b[0] and a[2:4]==b[2:4],'immutable or prepared')
    need(type(stock119) is tuple and type(plain131) is tuple and len(stock119)==2 and stock119==plain131,'peers')
    nodes=[]
    for i in range(4):
        pos=4+21*i
        if i<2:
            need(a[pos:pos+11]==b[pos:pos+11],'pre-context')
            need(a[pos+11]!=b[pos+11]==stock119[i],'frozen context')
        fields=dict(zip(FIELDS,b[pos:pos+21],strict=True))
        nodes.append(dict(node=i,source=b[i+2] if i<2 else nodes[i-2]['fields']['hidden'],
                    fields=fields,roles=[(src,fields[src],dst,fields[dst]) for src,dst in ROLES]))
    return dict(nodes=nodes,pair_sha=sha(new[:128]),header_sha=new_sha,
                independent_hidden=False,layer1_stock=False,timing=False)

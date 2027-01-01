"""Only rebind the sampled head order in file-free reviewer sources."""
from hashlib import sha256
PINS=('43e55b4430772995778511708c0bbc5b6b529bd223d17004a1067c0e1fe7bcc6',
      '66453b2473979196bfeca1074f3050237e8fadf427da6f7b6e6092b7ba882bff',
      '7d6d7d627df47904b6c1eb660bd42dcb387cb9f5119d423c9a494ac6107806b3')
def sources(observer,inspector,bounds):
    before=b'HEADS=(0,4,5,39)'
    after=b'HEADS=(21,32,9,4)'
    result=[]
    for s,pin in zip((observer,inspector,bounds),PINS,strict=True):
        if type(s) is not bytes or sha256(s).hexdigest()!=pin or s.count(before)!=1:
            raise ValueError('reviewer source')
        new=s.replace(before,after)
        if new.replace(after,before)!=s:raise ValueError('head remap')
        result.append(new)
    return tuple(result)

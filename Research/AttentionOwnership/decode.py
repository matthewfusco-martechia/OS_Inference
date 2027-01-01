"""Independent read-only decoder of a 299,520-byte coordinate payload."""
from array import array
from collections import Counter
import sys

# Storage dimensions (dimension 0, dimension 1), before applying matmul transpose.
NN = ((16,16),(32,16),(32,16))
NT = ((16,16),(16,32),(32,16))
PLANES = [(kind+'.'+letter, dims) for kind,shapes in
          [('pv_relaxed', NN),('pv_strict', NN),('qk_relaxed', NT)]
          for letter,dims in zip('ABC',shapes)]


def inverse(width,height):
    """Enumerate each stored cell and assign its original fragment owner, in reverse."""
    expected = {}
    for y in range(height):
        for x in range(width):
            fragment = x//16 + y//16
            lane = (x//4)%2 + 2*(y%4) + 8*((x//8)%2) + 16*((y//4)%2)
            slot = 8*fragment + 4*((y//8)%2) + x%4
            if (lane,slot) in expected:
                raise ValueError('nonunique expected slot')
            expected[lane,slot] = x,y
    return expected


def decode(blob):
    if type(blob) is not bytes or len(blob)!=299520:
        raise ValueError('wire length or type')
    words = array('I')
    if words.itemsize != 4:
        raise ValueError('unsigned word size')
    words.frombytes(blob)
    if sys.byteorder=='big':
        words.byteswap()
    planes,owners = {},[]
    for tag,(name,(w,h)) in enumerate(PLANES):
        ref = inverse(w,h)
        actual = {}
        capacity = []
        for lane in range(32):
            start = 8320*tag + 260*lane
            a,b,rank,n = words[start:start+4]
            if a!=tag or b!=lane or rank!=2 or n>64:
                raise ValueError(('header',tag,lane))
            capacity.append(n)
            for slot in range(64):
                p = start+4*(slot+1)
                ordinal,state,x,y = words[p:p+4]
                if ordinal!=slot or state>2 or (state==2)!=(slot>=n):
                    raise ValueError(('slot',tag,lane,slot))
                if state==1:
                    actual[lane,slot] = x,y
                elif (x,y)!=(4294967295,4294967295):
                    raise ValueError(('padding',tag,lane,slot))
        owners.append(actual)
        cells = Counter(actual.values())
        histogram = Counter(cells[xy] for xy in ref.values())
        outside = len(actual)-sum(k*v for k,v in histogram.items())
        duplicates = sum((k-1)*v for k,v in histogram.items() if k>1)
        errors = sorted(k for k in ref.keys()|actual.keys() if ref.get(k)!=actual.get(k))
        first = (*errors[0],ref.get(errors[0]),actual.get(errors[0])) if errors else None
        planes[name] = dict(shape=(w,h),capacity_range=(min(capacity),max(capacity)),
                            valid=len(actual),invalid=sum(capacity)-len(actual),
                            outside=outside,missing=histogram[0],duplicates=duplicates,
                            bijective=histogram[1]==w*h and not outside,
                            first=first,fixed_slot_differences=len(errors),
                            multiplicity=dict(sorted(histogram.items())))
    changes = {}
    for letter,relaxed,strict in zip('ABC',owners[:3],owners[3:6]):
        changes[letter] = sum(relaxed.get(k)!=strict.get(k) for k in relaxed.keys()|strict.keys())
    return dict(planes=planes,complete=all(p['bijective'] for p in planes.values()),
                fixed_compatible=all(p['fixed_slot_differences']==0 for p in planes.values()),
                pv_valid_slot_changes=changes)

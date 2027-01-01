"""Scalar recount of BF16 elements on synthetic or independently verified slices."""
import sys,struct,collections,math
def need(ok,why):
    if not ok:raise ValueError(why)
def number(x):
    return struct.unpack('<f',struct.pack('<I',x<<16))[0]
def ord16(x):
    return 0x8000-(x&32767) if (x & 0x8000) else 0x8000+x
def analyze(observed,stock,strict,chunk,*,width=128,heads=40):
    need(sys.byteorder=='little' and len(observed)==len(stock)==len(strict)>0 and len(stock)%(width*heads*2)==0,'geometry')
    bv=memoryview(stock).cast('H')
    fv=memoryview(observed).cast('H')
    sv=memoryview(strict).cast('H')
    diff=base=common=mean=worst=sign=change=0
    first=None
    worst_at=None
    count=collections.Counter()
    per_row=collections.Counter()
    head=collections.Counter()
    bins=collections.Counter()
    n=len(bv)
    rows=n//(heads*width)
    for j in range(n):
        a=bv[j];b=fv[j]
        old=sv[j]!=a
        base+=old
        if a==b:continue
        diff+=1
        common+=old
        change+=int(old and b!=sv[j])
        v,i=divmod(j,width)
        r,h=divmod(v,heads)
        count[(r,h)]+=1
        head[h]+=1
        per_row[r]+=1
        delta=abs(ord16(a)-ord16(b))
        bins[delta]+=1
        sign+=int(a>>15!=b>>15)
        e=abs(number(a)-number(b))
        need(math.isfinite(e),'nonfinite')
        mean+=e
        if first is None:first=[chunk*rows+r,h,i]
        if e>worst:
            worst=e
            worst_at=[chunk*rows+r,h,i]
    groups=collections.Counter(count.values())
    top=sorted(count.items(),key=lambda x:(-x[1],x[0]))[:12]
    return dict(chunk=chunk,words=n,baseline=base,different=diff,first=first,shared=common,
      all_distinct=change,corrected=base-common,introduced=diff-common,sign=sign,
      ulps=sorted(bins.items()),abs_mean=mean/n,max_abs=worst,max_at=worst_at,
      affected_rows=len(per_row),affected_head_rows=len(count),max_channels_per_head=max(count.values(),default=0),
      hist=sorted(groups.items()),by_head=[head[i] for i in range(heads)],
      first_rows=[[chunk*rows+r,per_row[r]] for r in sorted(per_row)[:12]],
      first_heads=[[chunk*rows+r,h,count[r,h]] for r,h in sorted(count)[:12]],
      top=[[chunk*rows+r,h,k] for (r,h),k in top])

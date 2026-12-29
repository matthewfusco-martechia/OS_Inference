"""Answer-neutral replay after a separate supervisor authenticates the raw receipts."""
from pathlib import Path
import runpy
import json

S=runpy.run_path(str(Path(__file__).with_name("stage.py")))
D,ANCHORS=S["baseline"]()
C,M=D["C"],D["D"]
check,same=M["require"],M["same"]
LIMIT=12<<30
PAGE=16384
PROMPT=33792*48640
TAIL=512*48640
MAP="cc75626eb6dbddf053e907aac2aa8f5a32190c361f6576229d744b53d094c7ee"
REASONS={"preflight","resource","process","receipt","verification","interrupted"}
BASE=(10240,)*4+(10240,2048,10240,2048,2048)+(10240,)*4+(34816,)*3+(
       10240,303872,2*5120*1024,4*40*1024,4*40*1024,3*256,12,12,256)
FORK=((262144,32768,32768,262144,16384,16384)*40+(10240,)*5+
      (5242880,40960,40960,12,12,303872))*2+(5242880,)
check(len(BASE)==25 and len(FORK)==503 and sum(FORK)==66410032,"allocation constants")


def number(n,a=0,b=1<<36):
    return type(n) is int and a<=n<=b


def keys(t,expected):
    check(type(t) is dict and set(t)==set(expected.split()),"record keys")


def equal(x,y,why):
    check(same(x,y),why)


def packet(raw):
    check(type(raw) is bytes and 0<len(raw)<=65536 and raw.count(b"\n")==1,"private packet")
    p=json.loads(raw)
    check(type(p) is dict and S["canonical"](p)==raw,"canonical one-line packet")
    return p


def charge(on,r):
    """Conservative registered ledger floor, independent of the outer peak guard."""
    keys(r,"native backing mlx_peak"+(" fork_bytes calls" if on else ""))
    check(number(r["mlx_peak"],PROMPT,LIMIT-1) and number(r["backing"],PROMPT,M["CAP"]),
          "measured prompt coverage")
    a=r["native"]
    check(type(a) is list and len(a)==5 and all(number(n) for n in a),"native receipt")
    count,requested,actual,wraps,extra=a
    native=BASE+(FORK if on else ())
    rounded=lambda n:(n+PAGE-1)//PAGE*PAGE
    check((count,requested,wraps)==(len(native),sum(native),483) and
          actual%PAGE==extra%PAGE==0 and actual>=sum(map(rounded,native)),"native backing")
    if on:
        pair=r["fork_bytes"]
        check(type(pair) is list and len(pair)==2 and all(number(v) and v%PAGE==0 for v in pair),
              "fork pages")
        own,planes=pair
        check(TAIL*2<=planes<=52<<20 and own-planes>=sum(map(rounded,FORK))-TAIL*2 and
              own<=80<<20 and actual-own>=sum(map(rounded,BASE)),"fork high-water")
    other=M["budget"](64)["parts"]
    bill=sum(other[k] for k in ("future_reserve","layer_workspace","temporary_value","guards"))
    bill+=rounded(r["backing"])+TAIL+S["TAPS"][on]+actual+extra
    check(bill<=M["CAP"],"ledger floor")
    return bill


def merged(rows):
    """Reproduce the first changed BF16 coordinate in layer, head, channel order."""
    check(type(rows) is list and len(rows)==40,"layer coverage")
    first=-1
    total=0
    for layer,row in enumerate(rows):
        check(type(row) is list and len(row)==5 and all(number(n) for n in row),"layer record")
        flags,n,word,base,wide=row
        check(flags<32 and 1<=base<=1310720 and 1<=wide<=1310720 and 0<=n<=5120 and
              ((n==0 and word==5120) or (n>0 and word+n<=5120)),"invalid pass or missing read")
        if first<0:
            check(flags==0 and base==wide,"operand mismatch before divergence")
            if n:
                first=layer*5120+word
        total+=n
    return first,total


def alternative(record,ids,k):
    """Preserve arbitrary adverse winners, including tokens outside the measured set."""
    winner=record["cpu_argmax"]
    check(number(winner,0,C["VOCAB"]-1),"alternative winner")
    proposed=ids.copy()
    proposed[k]=winner
    choices=C["CHOICES"]
    if winner in choices:
        return C["ranks"](record,proposed,k)[0]
    # The frozen rank helper requires a registered maximizer. An unregistered
    # winner must instead be the first outside maximum in its reported interval.
    fixed=dict(index=k,step=k-1,ring=(k-1)%3,witness=C["witness"](proposed,k),
               cpu_argmax=winner,finite=C["VOCAB"])
    check(set(record)==set(fixed)|{"selected","bands","outside_max","outside_first","payload_sha256"}
          and same({i:record[i] for i in fixed},fixed) and M["valid_digest"](record["payload_sha256"]),
          "outside header")
    values=record["selected"]
    check(type(values) is list and len(values)==len(choices) and all(
        type(row) is list and len(row)==4 and all(number(v) for v in row) and row[0]==t
        for t,row in zip(choices,values)),"outside candidates")
    scores={t:C["score"](v) for t,v,_,_ in values}
    cuts=sorted(set(scores.values()),reverse=True)
    peak=C["score"](record["outside_max"])
    equal(record["outside_first"],sum(t<winner for t in choices),"outside ordinal")
    check(all(peak>x or peak==x and winner<t for t,x in scores.items()),"outside ordering")
    bins=record["bands"]
    check(type(bins) is list and all(number(v) for v in bins) and len(bins)==2*len(cuts)+1 and
          sum(bins)==C["VOCAB"]-len(choices),"outside coverage")
    top=int(peak==cuts[0])
    check(not any(bins[:top]) and bins[top]>0,"outside maximum")
    if top:
        check(bins[1]<=C["VOCAB"]-winner-sum(t>winner for t in choices),"outside ties")
    bounds=[0x7f80]+sorted(set(C["ordinal"](r[1]) for r in values),reverse=True)+[-0x7f80]
    check(all(a-b>1 or n==0 for a,b,n in zip(bounds,bounds[1:],bins[::2])),"outside impossible interval")
    for t,_,g,e in values:
        cut=2*cuts.index(scores[t])+1
        equal([g,e],[sum(bins[:cut])+sum(s>scores[t] for s in scores.values()),
                     bins[cut]+sum(s==scores[t] for s in scores.values())],"outside rank")
    return {t:dict(score=v) for t,v in scores.items()}


def compare(call,a,j):
    k=(42,48)[j]
    keys(call,"stock shadow_sha256 alternate first changed layers shifted_inputs")
    stock,alt=call["stock"],call["alternate"]
    equal(stock,a["records"][j],"published input, winner, ranks and full payload")
    check(call["shadow_sha256"]==stock["payload_sha256"],"ordinary replay")
    before=a["decisions"][k]
    check(k<=M["stop"](a["ids"]) and before["eligible"],"post-stop")
    first,total=merged(call["layers"])
    equal([call["first"],call["changed"]],[first,total],"CPU and GPU localization")
    shifts=call["shifted_inputs"]
    check(type(shifts) is list and all(number(k,0,40) for k in shifts)
          and shifts==sorted(set(shifts)) and all(first>=0 and k>first//5120 for k in shifts),
          "upstream residual mismatch")
    for layer,(flags,_,_,a_count,b_count) in enumerate(call["layers"]):
        check(layer in shifts or (flags==0 and a_count==b_count),"same input recomputation")
        check(flags&16 or (not flags&8 and a_count==b_count),"pre-cast identity")
    if 40 not in shifts or stock["payload_sha256"]==alt["payload_sha256"]:
        equal(stock,alt,"output changed without a changed word or changed metadata")
    ranks=alternative(alt,a["ids"],k)
    target,other=before["expected"],before["alternative"]
    good=before["prefix"]=="correct"
    changed=alt["cpu_argmax"]!=stock["cpu_argmax"]
    if first<0:
        result="unchanged_merge"
    elif not good:
        result="already_wrong"
    elif not changed:
        result="same_winner"
    elif alt["cpu_argmax"]==target:
        result="conditional_target_switch"
    elif stock["cpu_argmax"]==target:
        result="adverse_switch"
    else:
        result="different_wrong"
    return dict(prediction=k,prefix=before["prefix"],initial_error=before["first_error_here"],
                first=None if first<0 else dict(layer=first//5120,head=first%5120//128,channel=first%128),
                compared_unrounded_words=1310720*(40 if first<0 else 1+first//5120),
                changed_merged_words=total,shifted_inputs=shifts,stock_margin=before["expected_minus_alternative"]["raw"],
                alternate_margin=ranks[target]["score"]-ranks[other]["score"],
                winner_changed=changed,outcome=result)


def _one(i,p):
    name,on=S["JOBS"][i]
    a=ANCHORS[name]
    keys(p,"ids callback_ns state counts writes")
    equal(p["ids"],a["ids"],"all 64 original proposals")
    t=p["callback_ns"]
    check(type(t) is list and len(t)==64 and all(number(n,1,1200*10**9) for n in t)
          and all(u<v for u,v in zip(t,t[1:])),"callbacks")
    s=p["state"]
    k=a["active"]
    expected=dict(schema=1,profile="k32",checkpoint=k["checkpoint"],pitch=33792,
                  prompt_sha256=a["prompt"],predictions_sha256=M["digest_ids"](p["ids"]),
                  map_sha256=MAP,descriptors=240,tensors=240,mapped_bytes=PROMPT,
                  callbacks=64,cursor=32767,owner_passes=2,dense_written_heads=0,
                  **{key:k[key] for key in ("prefill","final","prefix_after_decode")})
    equal({key:v for key,v in s.items() if key!="cast"},expected,"published 480 planes and active state")
    equal(p["counts"],dict(observe=0,pitch=512,consumed=63,tail_bytes=TAIL,tap_bytes=S["TAPS"][on],
                           decode_samples=0,direct_calls=0,history_calls=0,replay_count=0,
                           sensitive_count=0,copy_bytes=0),"stock path")
    equal(p["writes"],dict.fromkeys(("prefill_chunks","prefill_words","sealed_layers","prefill_mismatches",
                                     "decode_heads","decode_words","decode_mismatches","source_copy_bytes",
                                     "marker_bytes"),0),"no mixed mode")
    r=s["cast"]
    floor=charge(on,r)
    calls=r.get("calls",[])
    check(type(calls) is list and len(calls)==2*on,"registered observations")
    return dict(index=i,case=name,observe=on,stock_fields=a["correct"],stock_strict=a["strict"],
                stop=M["stop"](p["ids"]),ledger_floor=floor,calls=[compare(c,a,j) for j,c in enumerate(calls)])


def one(i,p):
    check(number(i,0,5),"slot")
    try:
        return _one(i,p)
    except (AttributeError,IndexError,KeyError,TypeError,OverflowError) as e:
        raise ValueError("incomplete packet") from e


def audit(records,stage_pin):
    """Only for an independently attested supervisor prefix with external status checks."""
    check(S["pin"](S["compose"]()[1])==stage_pin,"stage pin")
    check(type(records) is list and len(records)<=6,"prefix")
    rows=[]
    failed=None
    for i,x in enumerate(records):
        name,on=S["JOBS"][i]
        keys(x,"index stage case observe packet supervised process_peak ledger_peak failures")
        equal([x["index"],x["stage"],x["case"],x["observe"]],[i,stage_pin,name,on],"frozen schedule")
        flags=x["failures"]
        check(type(flags) is list and all(type(v) is str and v in REASONS for v in flags)
              and len(set(flags))==len(flags),"failed outcome")
        if flags:
            check(i+1==len(records) and x["supervised"] is False and
                  all(v is None or number(v,1) for v in (x["process_peak"],x["ledger_peak"])),"spent attempt")
            failed=dict(index=i,reasons=flags)
            break
        row=one(i,x["packet"])
        check(x["supervised"] is True and number(x["process_peak"],1,LIMIT-1) and
              number(x["ledger_peak"],row["ledger_floor"],M["CAP"]),"supervisor or memory hold")
        rows.append(row)
    complete=len(rows)==6
    return dict(stage=stage_pin,reviewed=rows,failed=failed,pending=list(range(len(records),6)),
                complete=complete,official_override=False,performance_eligible=False,
                release_eligible=False,launch_authorized=False)

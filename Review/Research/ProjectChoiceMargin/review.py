"""CPU-only replay of the two native BF16 decisions. No answer is sent to the model."""
from hashlib import sha256
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
CALLBACKS = "ac0ff5ec0f9e4db11bc3821df2e2938217bbd92b301a182afc4330cd26ffb324"
path = HERE.parent/"ProjectGeneratedHistory/review.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=CALLBACKS:
    raise ValueError("callback helper changed")
H = runpy.run_path(str(path))
V,check,same,stamp,kv = (H[k] for k in ("V","require","same","stamp","kv"))
N,VOCAB,STOPS = 32704,151936,H["STOPS"]
INDICES,MODES = (42,48),("off","on")
CHOICES = (*range(15,25),220,*STOPS)
SCRATCH = 2*311296
EXTRAS = {"active_kv","native_active_rows","callback_ns","choice"}


def score(bits):
    check(type(bits) is int and 0<=bits<65536 and bits & 0x7f80 != 0x7f80,"nonfinite BF16")
    return struct.unpack(">f", (bits << 16).to_bytes(4,"big"))[0]


def ordinal(bits):
    # BF16 values in ascending order, folding plus and minus zero together.
    return -(bits & 32767) if bits & 32768 else bits


def witness(ids,j):
    check(j in INDICES,"unregistered prediction")
    step = j-1
    # Parameters' first four words, raw result, consumed ring slot, next slot.
    return [N+step,N+j,4294967295,j%3,ids[j],ids[step],ids[j]]


def ranks(record,ids,j):
    """Rebuild competition ranks independently of the observer's direct counts."""
    actual = ids[j]
    fixed = dict(index=j,step=j-1,ring=(j-1)%3,witness=witness(ids,j),
                 cpu_argmax=actual,finite=VOCAB)
    check(set(record)==set(fixed)|{"selected","bands","outside_max","outside_first","payload_sha256"}
          and same({k:record[k] for k in fixed},fixed) and stamp(record["payload_sha256"]),"choice receipt")
    selected = record["selected"]
    check(type(selected) is list and len(selected)==len(CHOICES) and all(
          type(r) is list and len(r)==4 and all(type(x) is int for x in r) and r[0]==t
          for t,r in zip(CHOICES,selected)),"selected alternatives")
    words = {t:w for t,w,_,_ in selected}
    values = {t:score(bits) for t,bits in words.items()}
    cuts = sorted(set(values.values()),reverse=True)
    bands = record["bands"]
    check(type(bands) is list and len(bands)==2*len(cuts)+1 and all(type(x) is int and x>=0 for x in bands)
          and sum(bands)==VOCAB-len(values),"outside count")
    # Even buckets are strictly between adjacent cut points. Empty BF16
    # intervals cannot carry vocabulary mass, including the two extremes.
    bounds = [0x7f80]+sorted(set(map(ordinal,words.values())),reverse=True)+[-0x7f80]
    check(all(a-b>1 or not n for a,b,n in zip(bounds,bounds[1:],bands[::2])),"impossible gap")
    outer = score(record["outside_max"])
    idx = 2*sum(v>outer for v in cuts)+int(outer in cuts)
    check(not any(bands[:idx]) and bands[idx]>0,"outside maximum")
    k = record["outside_first"]
    check(type(k) is int and 0<=k<=len(CHOICES) and
          (CHOICES[k-1] if k else -1)+1 < (CHOICES[k] if k<len(CHOICES) else VOCAB),
          "outside tie position")
    if idx%2:
        check(bands[idx]<=VOCAB-((CHOICES[k-1]+1) if k else 0)-(len(CHOICES)-k),"outside ties")
    result = {}
    for t,w,g,e in selected:
        x = values[t]
        cut = 2*cuts.index(x)+1
        check(g==sum(bands[:cut])+sum(v>x for v in values.values()) and
              e==bands[cut]+sum(v==x for v in values.values()),"rank counts")
        result[t] = dict(id=t,bf16=w,score=x,rank=g+1,tied=e)
    # The pinned argmax shader breaks ties by smallest vocabulary ID. Only
    # the ordinal of the smallest outside maximizer is disclosed.
    winner = max(CHOICES,key=lambda t:(values[t],-t))
    check(winner==actual and result[winner]["rank"]==1 and
          (values[winner]>outer or values[winner]==outer and CHOICES.index(winner)<k),
          "greedy argmax")
    runner = max([w for t,w in words.items() if t!=winner]+[record["outside_max"]],key=score)
    return result,runner


def decision(record,ids,j,expected):
    """Indices are zero-based. The stop proposal itself is eligible."""
    check(len(ids)==64 and len(expected)==55 and expected[42]==17 and expected[48]==220,
          "frozen alternatives")
    stop = next((i for i,t in enumerate(ids) if t in STOPS),64)
    if j>stop:
        return dict(index=j,eligible=False,reason="after_first_stop")
    observed,runner = ranks(record,ids,j)
    earlier = next((i for i in range(j) if ids[i]!=expected[i]),None)
    winner = observed[ids[j]]
    def delta(a,b):
        gap = ordinal(a)-ordinal(b)
        return dict(raw=score(a)-score(b),bf16_steps=gap,
                    separation="tie" if not gap else "adjacent" if abs(gap)==1 else "multiple")
    def contrast(a,b):
        return delta(observed[a]["bf16"],observed[b]["bf16"])
    target,other = (17,22) if j==42 else (220,151645)
    best_stop = max(STOPS,key=lambda t:observed[t]["score"])
    return dict(index=j,eligible=True,prefix="correct" if earlier is None else "already_wrong",
        prior_error=earlier,first_error_here=earlier is None and ids[j]!=expected[j],
        emitted=ids[j],expected=target,alternative=other,stop_here=j==stop,
        selected=[observed[t] for t in CHOICES],expected_minus_alternative=contrast(target,other),
        best_stop=best_stop,space_minus_best_stop=contrast(220,best_stop),
        winner_minus_runner_up=delta(winner["bf16"],runner),runner_up_bf16=runner,
        payload_sha256=record["payload_sha256"])


def validate(row,name,mode):
    check(name in V["PROMPTS"] and mode in MODES and same({k:row[k] for k in V["ROUTE"]},V["ROUTE"])
          and same(row["native_active_rows"],N+63),"route drift")
    prompt = V["PROMPTS"][name]
    if row.get("prompt_ids") is not None:
        V["authorize"](name,V["compact"](row["prompt_ids"]))
    ids = row["token_ids"]
    check(type(ids) is list and len(ids)==64 and all(type(x) is int and 0<=x<VOCAB for x in ids),
          "forced stream")
    stop = next((i for i,t in enumerate(ids) if t in STOPS),None)
    clocks = H["callbacks"](row,stop)
    state = kv["verify"](row["active_kv"],"k32",prompt,N)
    mark = row["choice"]
    records = mark["records"]
    peak = mark["mlx_prefill_peak_bytes"]
    enabled = mode=="on"
    scratch = SCRATCH if enabled else 0
    check(type(peak) is int and 0<peak<=48<<30 and type(records) is list and len(records)==2*enabled
          and same(mark,dict(schema=1,mode=mode,prompt_sha256=prompt,bytes=scratch,
                             mlx_prefill_peak_bytes=peak,records=records)),"observer mode")
    if enabled:
        for j,r in zip(INDICES,records,strict=True):
            ranks(r,ids,j)
        check(records[0]["payload_sha256"]!=records[1]["payload_sha256"],"repeated witness")
    return dict(prompt_sha256=prompt,anchor_match=ids==V["anchors"](name),stop_index=stop,
                scratch_bytes=scratch,mlx_prefill_peak_bytes=peak,**state,**clocks)


def compare(name,off,on,expected):
    for row,mode in ((off,"off"),(on,"on")):
        check(validate(row,name,mode)["anchor_match"],"order anchor")
    kv["compare"](off["active_kv"],on["active_kv"])
    check(off["token_ids"]==on["token_ids"],"ID change")
    return [decision(record,on["token_ids"],j,expected)
            for record,j in zip(on["choice"]["records"],INDICES,strict=True)]

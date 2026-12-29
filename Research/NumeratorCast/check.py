"""Public order and partition audit. No prompt generation, launch, tokenizer or model."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REVIEW=ROOT/"Review"
E=REVIEW/"docs/prefill/project-cycle2/evidence"
INDEX={
    "order-01":"e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
    "choice-01":"d6eeb95f8ec23882cb9644e435bee8bcc05e802b78a4a162b0ddd4a97a0f4a94",
    "current-01":"828b08950daa33a84963edbaa0910746d034d846fcd26b68e1dba2499fb42643",
    "order-scale-01":"5c2ba235f637c9d85410010acf8e265351488744b1f5f65896c27e81bce60390",
    "recall-01":"2dc417e1369d2a1e5811b84c6ba50185439972512d26dd6448ccc30b5f24bf6c",
}
SOURCES={
    "Research/ProjectListOrder/study.py":"e1fc0ffd50031de97cab4a2db680f5edfbf8d0a0a8eae73867dd27c323a232ca",
    "Research/ProjectSelective/stage.py":"43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883",
    "Sources/OscillaEngine/Metal/MetalBackend.mm":"ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    "Sources/OscillaEngine/Metal/LongContext.hpp":"7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    "Sources/OscillaKernels/Metal/Attention.metal.swift":"56f53d0fb929f1ae1baf9907d0cd883ce99ddac33b951232697eebe5b59182d0",
}
N,PARTS=32704,256
SWAPS={"original":[],"sham":[32670,32676],"exchange":[32670,32683]}


def check(ok,where):
    if not ok:
        raise ValueError(where)


def read(path,digest):
    check(path.resolve(strict=True)==path and path.stat().st_size<4<<20,"ordinary source")
    data=path.read_bytes()
    check(sha256(data).hexdigest()==digest,"digest")
    return data


def helper(path,digest):
    read(path,digest)
    return runpy.run_path(str(path))


D=helper(ROOT/"Research/ValuePhases/diagnostic.py",
         "b0605779223f21fc93245ebb2368f9e8773b48fe7acba513ee04aa22cfb4275b")
C=helper(REVIEW/"Research/ProjectChoiceMargin/review.py",
         "bf0453872920da44ba0827971cab425e5a28ffd8d920454a6d419131df912c68")


def load(name):
    base=E/name
    index=json.loads(read(base/"index.json",INDEX[name]))
    doc=json.loads(read(base/"verified.json",index["report_sha256"]))
    def raw(key):
        return json.loads(read(base/"data"/key,index["files"][key]))
    files=json.dumps(index["files"],sort_keys=True,separators=(",",":")).encode()+b"\n"
    check(index["study"]["pin"]==doc["plan_sha256"]==index["files"]["plan.json"] and
          index["study"]["evidence"]==doc["evidence_sha256"]==sha256(files).hexdigest(),
          "registration")
    stopped=name not in ("order-01","choice-01")
    check(index["study"]["stopped"] is stopped and bool(doc["failures"])==stopped,"disposition")
    rows=[] if stopped else [raw(f"{i:02}.result.json") for i in range(6)]
    check(all(x["prompt_ids"] is None for x in rows),"redaction")
    return raw("plan.json"),doc,rows


def grade(row,ids,answers):
    check(len(ids)==64 and all(type(n) is int and 0<=n<151936 for n in ids) and
          row["predictions_sha256"]==D["digest_ids"](ids),"stream")
    end=D["stop"](ids)
    visible=ids[:end]
    digits="".join(str(x-15) if 15<=x<=24 else " " for x in visible)
    words=re.findall(r"(?<!\d)\d{6}(?!\d)",digits)
    slots=sorted(row["slots"],key=lambda k:row["slots"][k]["slot"])
    check(set(slots)==set(answers) and [row["slots"][k]["slot"] for k in slots]==list(range(1,9)),
          "station inventory")
    official=[i<len(words) and words[i]==answers[k] for i,k in enumerate(slots)]
    expected=[t for k in slots for t in [*(int(d)+15 for d in answers[k]),220]][:-1]
    check(official==[row["slots"][k]["official"] for k in slots] and sum(official)==row["correct_positions"]
          and row["visible_ids"]==end and row["stop"]==(None if end==64 else ids[end])
          and row["exact"] is (visible==expected) and not row["failures"],"grade")
    # For these three particular K32 control answers, verify raw syntax independently.
    if row["arm"]=="k32":
        check(end<64 and ids[end]==151645 and all(15<=x<=24 or x==220 for x in visible)
              and " ".join(words)==digits and row["format_ok"] is (len(words)==8),"plain list")
    else:
        check(row["arm"]=="g64" and end==64 and row["shape"]=="labelled","capped control")
    return expected,slots


def controls(bank):
    public,_=D["baseline"]()
    order,a,records=bank["order-01"]
    obs,b,measurements=bank["choice-01"]
    check(a==public["order-01"] and b==public["choice-01"] and
          all(order[k]==obs[k] for k in ("checkpoint","inputs","objects","host"))
          and obs["parent_index"]==INDEX["order-01"] and
          len(a["cases"])==len(b["cases"])==len(records)==len(measurements)==6,"parents")
    old,=[r for r in public["k32-02"]["pairs"] if r["name"]=="archive_logbook"]
    answers=old["candidate"]["expected"]
    check(answers==old["control"]["expected"] and len(set(answers.values()))==8,"original truth")
    catalog={}
    names={}
    totals={}
    for j,row,raw in zip(order["jobs"],a["cases"],records,strict=True):
        name,arm=row["name"],row["arm"]
        ids=raw["token_ids"]
        expected,slots=grade(row,ids,answers)
        check(j["name"]==name and j["group"]==arm and j["n"]==N and
              j["changed_ids"]==SWAPS[name] and j["prompt_file_sha256"]==C["V"]["PROMPTS"][name],
              "order binding")
        for key,slot in zip(j["order"],slots,strict=True):
            check(names.setdefault(key,slot)==slot,"renamed record")
        totals.setdefault(arm,[]).append((row["correct_positions"],int(row["exact"] and row["stop"] is not None)))
        if arm=="k32":
            catalog[name]=(expected,ids,j)
    check(set(catalog)==set(SWAPS) and len(names)==8,"order inventory")
    endpoints={}
    for j,pair in enumerate(b["pairs"]):
        name=pair["name"]
        expected,ids,job=catalog[name]
        off,on=measurements[2*j:2*j+2]
        decisions=C["compare"](name,off,on,expected)
        for i,raw,mode in ((2*j,off,"off"),(2*j+1,on,"on")):
            s=b["cases"][i]
            job2=obs["jobs"][i]
            check(s["name"]==name and s["mode"]==job2["mode"]==mode and
                  s["token_ids"]==raw["token_ids"]==ids and
                  D["same"](s["state"],C["validate"](raw,name,mode)) and
                  all(job2[k]==job[k] for k in ("prompt_file_sha256","order","changed_ids","n","group","name")),
                  "observer anchor")
            check(grade(s,ids,answers)[0]==expected,"expected order")
        check(decisions==b["cases"][2*j+1]["decisions"]==pair["decisions"],"recomputed choices")
        endpoints[name]={x["index"]:x for x in decisions}
    check(set(endpoints)==set(SWAPS),"endpoints")
    holds={}
    for study,label,expected_failure in (("current-01","original","load"),
                                         ("order-scale-01","sham","load"),("recall-01",None,"resource")):
        p,r,_=bank[study]
        check(r["failures"][0]["codes"]==[expected_failure] and not r["release_qualified"],"lost hold")
        if label:
            stock=r["cases"][0]
            anchor=next(c for c in b["cases"] if c["name"]==label)
            check(p["objects"]==order["objects"] and p["host"]==order["host"] and
                  p["jobs"][0]["prompt_file_sha256"]==anchor["state"]["prompt_sha256"] and
                  not stock["failures"] and stock["token_ids"]==anchor["token_ids"] and
                  D["roots"](stock)==D["roots"](anchor) and stock["state"]["blocks"]==PARTS,"route")
        holds[study]=dict(reason=expected_failure,stock_blocks=PARTS if label else None,
                          treatment_measured=False)
    return catalog,endpoints,{k:[sum(v[0] for v in pairs),sum(v[1] for v in pairs)]
                             for k,pairs in totals.items()},holds


def partition(a,b,question,k):
    check(k in (42,48) and len(a)==len(b)==64 and min(D["stop"](a),D["stop"](b))>=k and
          len(question)==len(set(question))==2 and all(type(t) is int and 0<=t<N for t in question),
          "admissible comparison")
    history=[N+i for i in range(k) if a[i]!=b[i]]
    changed=question+history
    count=N+k
    slots=[x%PARTS for x in changed]
    # One interleaved row per partition per sweep. Only the last wave has holes.
    check(history and max(changed)<count-1 and len(set(slots))==len(changed)
          and all(127*PARTS<=x<count and x+PARTS>=count for x in changed),"partition geometry")
    check((count-1)//PARTS==127 and count%PARTS>0,"length")
    merges=len({x%32 for x in question}&{x%32 for x in history})
    return dict(same_trailing_ids=count-1-max(history),same_history_multiset=sorted(a[:k])==sorted(b[:k]),
                changed_history_ids=len(history),changed_question_ids=len(question),
                full_partitions=count%PARTS,short_partitions=PARTS-count%PARTS,
                distinct_changed_partitions=len(slots),unaffected_layer_zero_min=PARTS-len(slots),
                shared_merge_groups=merges)


def bf(x):
    n,=struct.unpack(">I",struct.pack(">f",x))
    check(n&0x7f800000!=0x7f800000,"finite BF16")
    return struct.unpack(">f",struct.pack(">I",(n+0x7fff+((n>>16)&1))&0xffff0000))[0]


def toy(question,k):
    """One synthetic affine4 channel with uniform attention and exact dyadic sums."""
    a,b=question
    # Two possible nonzero extrema of rows with 63 zeros. Delta and edge are
    # exactly representable even after packing. A zero row also decodes to zero.
    peak,eps=15/16,15/16384
    for value in (peak,-peak,eps,-eps/2):
        step=-value/15
        check(bf(step)==step and bf(value)==value and 15*step+value==0,"lossless group")
    check((a//PARTS,b//PARTS)==(127,127) and a!=b and max(a,b)<N and
          len({a%PARTS,b%PARTS,0,1})==4 and k in (42,48),"witness rows")
    def output(selected,rounded):
        # Historical +peak and -peak cancel. The held negative half-epsilon
        # lets a lost epsilon cause an actual sign reversal after normalization.
        sums=[0.0]*PARTS
        for t,v in ((0,-peak),(1,-eps/2),(a-PARTS,peak),(selected,eps)):
            sums[t%PARTS]+=v
        if rounded:
            sums=list(map(bf,sums))
        return bf(sum(sums)/(N+k))
    rounded=[output(t,True) for t in (a,b)]
    wide=[output(t,False) for t in (a,b)]
    check(rounded[0]<0<rounded[1]==wide[0]==wide[1],"counterexample")
    return dict(rounded=rounded,wide=wide,zero_scores=True,affine_coordinate_loss=0)


def audit():
    for path,digest in SOURCES.items():
        read(REVIEW/path,digest)
    catalog,endpoints,totals,holds=controls({n:load(n) for n in INDEX})
    findings=[]
    for left,right,k in (("sham","original",42),("original","exchange",48)):
        bad,good=(endpoints[n][k] for n in (left,right))
        check(bad["first_error_here"] and good["expected"]==good["emitted"] and
              all(x["eligible"] and x["prefix"]=="correct" for x in (bad,good)),"earlier error")
        margin=[x["expected_minus_alternative"]["raw"] for x in (bad,good)]
        q=SWAPS[right if left=="original" else left]
        findings.append(dict(orders=[left,right],prediction=k,margin=margin,swing=margin[1]-margin[0],
                             geometry=partition(catalog[left][1],catalog[right][1],q,k),
                             synthetic=toy(q,k)))
    return dict(unique_orders=3,documents=1,denominators=dict(fields=24,strict=3),
                fields_and_strict_stops=totals,contrasts=findings,stopped_controls=holds,
                hardware_partial_capture=False,causal_result=None,launch_authorized=False)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))

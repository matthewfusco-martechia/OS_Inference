"""Frozen questions and layer-major receipts. CPU only, without reading a model."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "e6d6cd5779e7c750563face62fd866c1dc69f616ae30ef0affd97da61322b67e"
CLOCK = "ac0ff5ec0f9e4db11bc3821df2e2938217bbd92b301a182afc4330cd26ffb324"
source = HERE.parent/"ProjectEarlyRetrievalCheck/study.py"
if source.resolve()!=source or sha256(source.read_bytes()).hexdigest()!=BASE:
    raise ValueError("unexpected parent source")
E = runpy.run_path(str(source))
O,V,g,N,check,read,digest,encode,parse = (E[k] for k in ("O","V","g","N","check","read","digest","encode","parse"))
callbacks = O["trusted"](HERE.parent/"ProjectGeneratedHistory/review.py",CLOCK)["callbacks"]
kv = V["kv"]
same,stamp = kv["same"],kv["stamp"]

# Already scored K32-02 job 06. The other three are orders of ONE public logbook.
D = "held_out_dictionary"
SEED = 731938404
PROMPTS = {D:"e966a29d56aca4218969d73f18f3ec1a5ab9b9998355c6e97b47bea2a33d906c",**V["PROMPTS"]}
PREFIX = {D:56,"sham":42,"original":48,"exchange":56}
MODES = ("reference","rounded","bf16")
SCHEDULE = [(case,mode) for case in PREFIX for mode in MODES]
EXTRAS = {"active_kv","native_active_rows","layer_history","callback_ns"}
LIMIT = 12 << 30
WIDTH = 2044
BOUNDARIES = [(layer,i*WIDTH) for layer in range(39) for i in range(1,16)]
WORDS = sum(past*1024 for _,past in BOUNDARIES)
LAYER = (N-1)*4096
SEAM = {"query","output","raw_k","raw_v","rounded_k","rounded_v","selected_k","selected_v"}


def anchor(name):
    if name!=D:
        return V["anchors"](name)
    bank = O["BANK"]
    index = parse(read(bank/"index.json",O["INDEX"]))
    files = index["files"]
    check(files["plan.json"]==O["OLD"] and digest(encode(files))==O["EVIDENCE"],"dictionary index")
    plan = parse(read(bank/"data/plan.json",O["OLD"]))
    job = plan["jobs"][6]
    check(job["index"]==6 and job["name"]==D and job["n"]==N and job["group"]=="k32"
          and job["prompt_file_sha256"]==PROMPTS[D],"dictionary request")
    ids = parse(read(bank/"data/06.result.json",files["06.result.json"]))["token_ids"]
    report = parse(read(bank/"verified.json",index["report_sha256"]))
    pair, = [p for p in report["pairs"] if p["name"]==D and p["n"]==N]
    grade = pair["candidate"]
    check(report["complete"] and not report["failures"] and grade["group"]=="k32" and
          grade["predictions_sha256"]==O["stamp"](ids) and grade["exact"] and
          grade["correct_positions"]==8 and O["lib"]["valid_ids"](ids,64),"dictionary outcome")
    return ids


def budget(mode):
    """Explicit KV budget. MLX temporaries and allocator peaks are checked separately."""
    check(mode in MODES,"mode")
    pitch = 33792
    allocated = pitch*48640
    reserve = 2560*48640
    # Charge full pitch for retained chunks, concatenation, dequantization and
    # replacement. Also allow two extra layers of packed cache during updates.
    scratch = pitch*4096*(2 if mode=="reference" else 4) + 2*(allocated//40)
    required = allocated + reserve + scratch
    check(required<=2560<<20,"KV budget")
    return dict(allocated_bytes=allocated,reserve_bytes=reserve,kv_workspace_allowance=scratch,
                required_bytes=required,cap_bytes=2560<<20,
                logical_history_bytes=LAYER if mode!="reference" else 0)


def marker(m,name,mode):
    enabled = mode!="reference"
    limits = budget(mode)
    a,p = m["active_after_prepare"],m["mlx_peak_bytes"]
    check(type(a) is int and type(p) is int and 0<a<=p<=48<<30,"MLX high water")
    seam,visits = m["seam"],m["visits"]
    template = dict(schema=1,mode=mode,prompt_sha256=PROMPTS[name],visits=visits,seam=seam,
                    layer_appends=640 if enabled else 0,largest_query=WIDTH if enabled else 0,
                    max_source_bytes=limits["logical_history_bytes"],active_after_prepare=a,mlx_peak_bytes=p)
    check(same(m,template) and type(seam) is dict and type(visits) is list and
          len(visits)==(585 if enabled else 0) and set(seam)==(SEAM if enabled else set()),"layer geometry")
    if enabled:
        check(all(map(stamp,seam.values())) and len(set(seam.values()))==6,"layer witness hashes")
        for role in ("k","v"):
            source = ("raw_" if mode=="bf16" else "rounded_")+role
            check(seam["selected_"+role]==seam[source] and seam["raw_"+role]!=seam["rounded_"+role],
                  "selected operand")
        for visit,(layer,start) in zip(visits,BOUNDARIES,strict=True):
            check(type(visit) is list and len(visit)==4 and all(type(x) is int for x in visit) and
                  visit[:2]==[layer,start] and
                  all(0<x<=start*1024 if mode=="bf16" else x==0 for x in visit[2:]),"read count")
    return dict(ledger=limits,mlx_peak_bytes=p,active_after_prepare=a,layer_appends=m["layer_appends"],
                historical_attention_calls=len(visits),historical_words_per_operand=WORDS if enabled else 0,
                changed_key_words=sum(v[2] for v in visits),changed_value_words=sum(v[3] for v in visits),
                witness_sha256=digest(encode(m)))


def verify(row,name,mode):
    check((name,mode) in SCHEDULE and same({k:row[k] for k in V["ROUTE"]},V["ROUTE"]) and
          same(row["native_active_rows"],N+63),"K32 route")
    if row.get("prompt_ids") is not None:
        check(O["lib"]["valid_ids"](row["prompt_ids"],N) and
              digest(encode(row["prompt_ids"])[:-1])==PROMPTS[name],"prompt digest")
    ids = row["token_ids"]
    check(O["lib"]["valid_ids"](ids,64),"forced length")
    stop = next((i for i,x in enumerate(ids) if x in (151643,151645)),None)
    state = kv["verify"](row["active_kv"],"k32",PROMPTS[name],N)
    prior = anchor(name)
    diff = next((i for i,(a,b) in enumerate(zip(ids,prior,strict=True)) if a!=b),None)
    return dict(**state,**marker(row["layer_history"],name,mode),**callbacks(row,stop),stop_index=stop,
                anchor_match=diff is None,first_difference=diff,prior_ids_sha256=O["stamp"](prior),
                stop_id=None if stop is None else ids[stop],predictions_sha256=O["stamp"](ids))


def compare(reference,other,candidate=False):
    """Only verified same-case rows enter here. Retain first different plane on failure."""
    a,b = reference["active_kv"],other["active_kv"]
    check(a["prompt_sha256"]==b["prompt_sha256"],"different input")
    changes = {}
    for k in ("prefill","final"):
        unequal = [i for i,(x,y) in enumerate(zip(a[k]["planes"],b[k]["planes"],strict=True)) if x!=y]
        changes[k] = dict(different_planes=len(unequal),layers=sorted({i//6 for i in unequal}),
                          first=None if not unequal else [unequal[0]//6,kv["ROLES"][unequal[0]%6]])
    ids = reference["token_ids"]==other["token_ids"]
    consumed = reference["token_ids"][:63]==other["token_ids"][:63]
    holds = []
    if not candidate:
        if not ids:
            holds.append("rounded_predictions")
        if not same(a,b):
            holds.append("rounded_active_planes")
    else:
        if 0 in changes["prefill"]["layers"] or (consumed and 0 in changes["final"]["layers"]):
            holds.append("layer_zero_drift")
        if any(not changes[k]["layers"] for k in ("prefill","final")):
            holds.append("no_state_contrast")
    return dict(same_64_ids=ids,same_consumed_suffix=consumed,**changes,state_holds=holds)


def seam_match(rounded,changed):
    a,b = [r["layer_history"]["seam"] for r in (rounded,changed)]
    return all(a[k]==b[k] for k in ("raw_k","raw_v","rounded_k","rounded_v","query")) and a["output"]!=b["output"]


def quality(name,baseline,reply,ids):
    # Keep frozen, positional and anywhere assessments distinct. A correct
    # dictionary/exchange is a sentinel, with no impossible gain requirement.
    q = E["decision"]("exchange" if name==D else name,baseline,reply)
    if not reply["exact"] or reply["visible_ids"]!=55 or not reply["format_ok"]:
        q["quality_holds"].append("incomplete_or_changed_format")
    if ids[:PREFIX[name]]!=anchor(name)[:PREFIX[name]]:
        q["quality_holds"].append("correct_prefix_changed")
    return q

"""Frozen public original-logbook controls and the single shared-prefix contrast."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SOURCE = "744bd26c823f37c2e89802eafa2258e53ee15d6e94fe5d9fddefc9c7f08a28ca"
STABILITY = "271d4e517c8ef520ae5e86ff327c61098dcf343ea4651d81685cd2d99f50ab3e"
path = HERE.parent/"ProjectChoiceMargin/study.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=SOURCE:
    raise ValueError("observer helper drift")
C = runpy.run_path(str(path))
R,V,O,g,bind,check,read,digest,encode,parse = (C[k] for k in
    ("R","V","O","g","bind","check","read","digest","encode","parse"))
F = O["trusted"](HERE.parent/"ProjectFieldStability/review.py",STABILITY)
SCORE,ORD,SAME,KV = (R[k] for k in ("score","ordinal","same","kv"))
N,INDEX,SCRATCH = 32704,43,311296
PROMPT = V["PROMPTS"]["original"]
PROFILES = ("k32","g32")
WIDTH = {"k32":{"key":32,"value":64},"g32":32}
ROW = {"k32":48640,"g32":51200}
NATIVE = {"k32":"82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637",
          "g32":"8049fe44e282cd66c3397bf4b8007dbec3a8324e3c287dd1b847bcd2ba6e9332"}
POSITION = {"k32":48,"g32":55}
INDEX_PINS = {"k32-02":O["INDEX"],"groups-comparison":F["GROUPS"],
              "choice-01":F["DIAGNOSTICS"]["choice-01"],"order-01":V["INDEX"]}
ORIGINAL = (4,2,5,7,6,0,1,3)
CODES,order = O["prior"]["records_for_seed"](O["SEED"])
check(tuple(order)==ORIGINAL,"station order")
GOLD = {O["prior"]["NAMES"][i]:CODES[i] for i in ORIGINAL}


def route(profile):
    return dict(V["ROUTE"],kv_group_size=WIDTH[profile],kv_allocated_bytes=ROW[profile]*33792)


def split(anchors):
    check(set(anchors)==set(PROFILES),"missing profile")
    for p in PROFILES:
        ids = anchors[p]
        score = F["score"](ids,GOLD)
        missing = [k for k in GOLD if not score["fields"][k]]
        check(missing==(["Elm"] if p=="k32" else ["Birch"]) and score["raw"]==score["fields"] and
              score["stop_index"]==POSITION[p] and score["stop"]==151645 and not score["exact"] and
              score["sources"][6:]==(["Birch"] if p=="k32" else ["Cedar","Elm"]),
              "original stop or fields")
    a,b = (anchors[p] for p in PROFILES)
    expected = [220 if c==" " else int(c)+15 for c in " ".join(GOLD.values())]
    check(a[:INDEX]==b[:INDEX]==expected[:INDEX] and a[42]==17 and
          (a[INDEX],b[INDEX])==(23,19) and a[:48]==expected[:48] and b[42:48]==expected[7:13]
          and b[48:55]==expected[48:55],"not the registered free divergence")
    return dict(first_difference=INDEX,common_prefix_sha256=O["stamp"](a[:INDEX]),
                proposals=[a[INDEX],b[INDEX]],position=7,digit=2,
                preserved_birch_and_recovered_elm=False,common_history_at_48=False)


def evidence():
    """Recheck published identities, both full routes and the older K32 active pair."""
    plans,anchors,parents = {},{},{}
    after = 0
    for p,name,i in (("k32","k32-02",12),("g32","groups-comparison",4)):
        plan,r,load = F["package"](F["ROOT"],name)
        j = plan["jobs"][i]
        group = "k32" if p=="k32" else 32
        F["expect"](j,name="archive_logbook",index=i,n=N,group=group,
                    allocated=33792*ROW[p],prompt_file_sha256=PROMPT)
        F["expect"](plan,inputs=O["lib"]["assets"]["inputs_sha256"],host=O["lib"]["classic"]["HOST"],
                    checkpoint=KV["CHECKPOINT"])
        check(plan["stage"][str(group)]==NATIVE[p] and r["complete"],"parent source or completeness")
        row = load(f"{i:02}.result.json")
        F["expect"](row,**route(p))
        anchors[p] = row["token_ids"]
        result, = [pair["candidate"] for pair in r["pairs"] if pair["name"]=="archive_logbook"]
        score = F["score"](anchors[p],GOLD)
        F["expect"](result,fields=score["fields"],group=group,correct_positions=7,exact=False,
                    predictions_sha256=O["stamp"](anchors[p]),visible_ids=POSITION[p],stop_id=151645,
                    visible=True,reached_limit=False,foreign_markers=[])
        plans[p] = plan
        parents[name] = dict(plan=r["plan_sha256"],evidence=r["evidence_sha256"],index=i)
        trace = load(f"{i:02}.trace.json")
        after = max(after,trace["spawn_ns"]+round(trace["wall_s"]*1e9))
    split(anchors)
    old = plans["k32"]
    check(old["parent"]==parents["groups-comparison"]["plan"] and
          old["registered_cli"]["64"]==plans["g32"]["registered_cli"]["64"] and
          all(SAME(old[k],plans["g32"][k]) for k in ("objects","precision_plan","station","project")),
          "different original baselines")
    d = F["ROOT"]/"project-cycle2/evidence/choice-01"
    ix = F["read"](d/"index.json",INDEX_PINS["choice-01"])
    files,link = ix["files"],ix["study"]
    F["expect"](link,kind="choice-margin",pin=files["plan.json"],evidence=digest(encode(files)),stopped=False)
    def get(k):
        return F["read"](d/"data"/k,files[k])
    plan = get("plan.json")
    F["expect"](plan,checkpoint=old["checkpoint"],objects=old["objects"],inputs=old["inputs"],
                stage=C["STAGE"],runner=SOURCE,parent_pin=C["E"]["PIN"],parent_evidence=C["E"]["EVIDENCE"])
    report = F["read"](d/"verified.json",ix["report_sha256"])
    F["expect"](report,complete=True,failures=[],plan_sha256=link["pin"],evidence_sha256=link["evidence"])
    previous = None
    for i,mode in ((2,"off"),(3,"on")):
        F["expect"](plan["jobs"][i],name="original",mode=mode,group="k32",index=i,n=N,
                    order=list(ORIGINAL),prompt_file_sha256=PROMPT)
        row = get(f"{i:02}.result.json")
        state = R["validate"](row,"original",mode)
        F["expect"](report["cases"][i],state=state,token_ids=anchors["k32"])
        check(state["anchor_match"] and row["token_ids"]==anchors["k32"],"changed choice anchor")
        if previous is not None:
            KV["compare"](previous,row["active_kv"])
        previous = row["active_kv"]
        trace = get(f"{i:02}.trace.json")
        after = max(after,trace["spawn_ns"]+round(trace["wall_s"]*1e9))
    parents["choice-01"] = dict(plan=link["pin"],evidence=link["evidence"],indices=[2,3])
    historic = {v for parent in (*plans.values(),plan) for v in parent["registered_cli"].values()}
    return dict(old=old,anchors=anchors,parents=parents,after=after,historic=historic,earlier=previous)


# Keep the asymmetrical helper frozen. G32 has separate scale/bias sizes and
# its own header domain. Rebind all nested functions that read that geometry.
def geometry(profile):
    widths = {profile:(32,64 if profile=="k32" else 32)}
    header = bind(KV["header"],WIDTHS=widths)
    mark = bind(KV["mark"],header=header,ROW_BYTES=ROW[profile])
    return mark,bind(KV["verify"],mark=mark,ROW_BYTES=ROW[profile],WIDTHS=widths)


ranks = bind(R["ranks"],witness=bind(R["witness"],INDICES=(INDEX,)))


def receipt(profile,row,mode):
    F["expect"](row,**route(profile),native_active_rows=N+63)
    if row["prompt_ids"] is not None:
        V["authorize"]("original",V["compact"](row["prompt_ids"]))
    ids = row["token_ids"]
    check(O["lib"]["valid_ids"](ids,64),"ID domain")
    stop = next((j for j,t in enumerate(ids) if t in R["STOPS"]),None)
    clocks = R["H"]["callbacks"](row,stop)
    state = geometry(profile)[1](row["active_kv"],profile,PROMPT,N)
    mark = row["choice"]
    peak,records = mark["mlx_prefill_peak_bytes"],mark["records"]
    scratch = SCRATCH if mode=="on" else 0
    check(mode in R["MODES"] and type(peak) is int and 0<peak<=48<<30 and
          type(records) is list and len(records)==int(mode=="on") and
          SAME(mark,dict(schema=1,mode=mode,prompt_sha256=PROMPT,bytes=scratch,
                         mlx_prefill_peak_bytes=peak,records=records)), "observer extent")
    if records:
        ranks(records[0],ids,INDEX)
    return dict(stop_index=stop,mlx_prefill_peak_bytes=peak,scratch_bytes=scratch,**clocks,**state)


def decision(record,ids):
    check(len(ids)==64 and not set(ids[:INDEX+1]).intersection(R["STOPS"]) and
          ids[INDEX] in (23,19),"ineligible decision")
    scored,runner = ranks(record,ids,INDEX)
    def gap(a,b):
        steps = ORD(a)-ORD(b)
        return dict(raw=SCORE(a)-SCORE(b),steps=steps,
                    magnitude="tie" if not steps else "adjacent" if abs(steps)==1 else "multiple")
    return dict(index=INDEX,emitted=ids[INDEX],birch=scored[23],cedar=scored[19],
                birch_minus_cedar=gap(scored[23]["bf16"],scored[19]["bf16"]),
                winner_minus_runner_up=gap(scored[ids[INDEX]]["bf16"],runner),
                runner_up_bf16=runner,payload_sha256=record["payload_sha256"])


def contrast(rows):
    check(len(rows)==4 and not any(r["failures"] for r in rows) and
          [(r["arm"],r["mode"]) for r in rows]==[(p,m) for p in PROFILES for m in R["MODES"]],
          "incomplete contrast")
    anchors = {}
    for p,(a,b) in zip(PROFILES,(rows[:2],rows[2:]),strict=True):
        check(a["token_ids"]==b["token_ids"] and b["matched_planes_per_snapshot"]==240,
              "off/on drift")
        anchors[p] = a["token_ids"]
    result = split(anchors)
    d = [rows[i]["decision"] for i in (1,3)]
    check([x["emitted"] for x in d]==result["proposals"] and
          d[0]["payload_sha256"]!=d[1]["payload_sha256"],"swapped or duplicated observer")
    near = [p for p,r in zip(PROFILES,d) if abs(r["birch_minus_cedar"]["steps"])<=1]
    return dict(result,near_tie_profiles=near,both_near_tie=len(near)==2,
                eligibility="observational_only",unassisted_exact=0,strict_decisions=2,
                gained=["Elm"],lost=["Birch"],independent_documents=1,
                elm_after_preserved_birch_tested_for_g32=False)

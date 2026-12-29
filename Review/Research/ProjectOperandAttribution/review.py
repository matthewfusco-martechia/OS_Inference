"""Offline state and proposal contrasts on seven closed K32/V64 triplets."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE = Path(__file__).resolve().parent


def helper(path,pin):
    p = HERE.parent/path
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("unregistered helper")
    return runpy.run_path(str(p))


M = helper("ProjectMissAttribution/review.py","fb15a9404b99246bf6b26d4f4e4220a05f816ad30bbfec479e3ef039583fbb7b")
T = helper("ProjectTailValues/study.py","7864ce8698a75e2dcde2a146bbf940f25ce2b2698f35421a4c1dc77d79a404a5")
K = helper("ProjectOlderKeys/review.py","882e627eaadd25345bec179a6c5d2834231a1211b4b8d79166fb044d8ce59f1d")
Q = helper("ProjectQuestionPrecision/review.py","bfd1bb6790b425ee72f46cc75e46c358f2d6ac0629861eec4a8af5d7d04f4477")
H = helper("ProjectHistorySplit/review.py","76687cb09948b1bb063fb63ef71027536ee3122332efe49d900bc588a62c99dc")
L,D = H["R"],H["D"]
check,same,fields,stamp,sha,compact,BANK = (M[k] for k in ("check","same","fields","stamp","sha","compact","BANK"))
ORDER = ("f4be20c2b73875909398f2d2683a71af58c9f9f49e9f817310acd25499959680",
         "34c4cd2934189c4a612ca8e82e1f34f5e7a9a59d104c2a8fda0caf906651a6a8")
INDEX = {k:M["INDEX"][k] for k in ("lh-01","hsk-01","early-02","tailv-01")}
INDEX["older-01"] = "7d8e90fbe636b51950156e41835d5845706d0f80834bf73c42fba37bb0bddcaf"
EXTRA = {
    "hsv-01":("e41e34dfe2bc6681521f5e77831eeb7a7644a864cf359db480c662247df17a23",
              "00cbe00f3309af49c094f8172f1b32be53af967825ada84d3b21294dbe116db4"),
    "q-query-01":("f9208d0194c5521d5496ac427fa3a5c22f79117f9f587e920ba1968067d76106",
                  "d20258411c23efbf0f77e6fe51344098f2e543f42abd102ab9ec445c337f707b")}
FILES = {"plan.json"}|{f"{i:02}.{suffix}.json" for i in range(3) for suffix in ("attempt","result","trace")}


def authenticate(name,files):
    same(sorted(files),sorted(FILES))
    hashes = {k:sha(v) for k,v in files.items()}
    pins = hashes["plan.json"],sha(compact(hashes)+b"\n")
    if name in EXTRA:
        same(pins,EXTRA[name])
    else:
        index = M["read"](BANK/name/"index.json",INDEX[name])
        same(index["files"],hashes)
        fields(index["study"],pin=pins[0],evidence=pins[1],stopped=True)
    return pins


def load(name,folder=None):
    check((name in INDEX and folder is None) or name in EXTRA,"unregistered study")
    root = Path(folder).absolute() if folder is not None else BANK/name/"data"
    check(root.resolve()==root and {f.name for f in root.iterdir()}==FILES,"wrong directory or inventory")
    raw = {k:H["read"](root/k) for k in FILES}
    pins = authenticate(name,raw)
    p = json.loads(raw["plan.json"])
    fields(p,checkpoint=M["S"]["MODEL"],release_qualified=False,timing_eligible=False,eligible_for_unseen=False)
    prev = pins[0]
    rows = []
    for i,j in enumerate(p["jobs"][:3]):
        attempt,result,trace = [raw[f"{i:02}.{s}.json"] for s in ("attempt","result","trace")]
        same(json.loads(attempt),dict(index=i,plan=pins[0],previous=prev))
        fields(json.loads(trace),previous_sha256=prev,index=i,binary_sha256=p["registered_cli"]["k32"],
               checkpoint_sha256=p["checkpoint"],command=j["command"],swapouts=0,power_start="AC Power",
               power_end="AC Power",preflight_swapouts=0)
        prev = sha(trace)
        rows.append(json.loads(result))
    return p,rows,pins


def join(data,controls):
    """Only compare typed rows for the same prompt. Controls reproduce entire histories."""
    reference = {}
    for name,(p,rows,_) in data.items():
        question = D if name in ("lh-01","hsk-01","hsv-01") else "sham"
        check(type(p["registered_cli"]) is dict and set(p["registered_cli"])=={"k32"} and
              L["stamp"](p["registered_cli"]["k32"]),"wrong binary profile")
        parent = {"hsk-01":"lh-01","hsv-01":"lh-01","q-query-01":"tailv-01",
                  "older-01":"tailv-01","tailv-01":"early-02"}.get(name)
        same((p["parent_pin"],p["parent_evidence"]),ORDER if parent is None else data[parent][2])
        for k in ("host","objects","inputs"):
            same(p[k],data["lh-01"][0][k])
        anchor = controls[question]["arms"]["k32"][0]
        last = {"hsk-01":"key","hsv-01":"value"}.get(name,"bf16")
        same([j["mode"] for j in p["jobs"][:3]],["reference","rounded" if question==D else "shadow",last])
        for i,(j,row) in enumerate(zip(p["jobs"][:3],rows,strict=True)):
            fields(j,index=i,name=question,group="k32",n=32704,prompt_file_sha256=L["PROMPTS"][question],
                   allocated=33792*48640,anchor_sha256=stamp(anchor))
            fields(row,text=None,prompt_ids=None,reused_tokens=0,kv_group_size={"key":32,"value":64},
                   kv_allocated_bytes=j["allocated"],native_active_rows=32767)
            L["kv"]["verify"](row["active_kv"],"k32",j["prompt_file_sha256"],32704)
            if i<2:
                same(row["token_ids"],anchor)
                same(reference.setdefault(question,row["active_kv"]),row["active_kv"])
    ids,kv = K["anchors"]()
    same(reference["sham"],kv)
    same(controls["sham"]["arms"]["k32"][0],ids)


def difference(left,right):
    """ID 63 is emitted but never fed back. The stop *is* consumed in this probe."""
    a,b = left["token_ids"],right["token_ids"]
    x,y = left["active_kv"],right["active_kv"]
    for key in ("profile","prompt_sha256","checkpoint","key","value","pitch"):
        same(x[key],y[key])
    for seq,kv in ((a,x),(b,y)):
        check(L["O"]["lib"]["valid_ids"](seq,64),"incomplete proposals")
        L["kv"]["verify"](kv,"k32",kv["prompt_sha256"],32704)
    d = M["differences"](a,b)
    first = d[0] if d else None
    count = lambda k:len(M["differences"](x[k]["planes"],y[k]["planes"]))
    return dict(first=first,total=len(d),common_feedback=min(63,first) if d else 63,
                equal_through_stop=M["through"](a)==M["through"](b),
                changed_prefill=count("prefill"),changed_final=count("final"))


def outcome(row,gold):
    ids = row["token_ids"]
    grade = M["S"]["classify"](ids,gold)
    expected = M["answer"](gold)
    end = grade["stop_index"]
    check(end in (48,55) and ids[end]==151645 and grade["runs"] and
          ids[:end]==M["answer"](dict(enumerate(grade["runs"]))) and
          all(v in gold.values() for v in grade["runs"]),"unexpected response structure")
    if grade["strict"]:
        return dict(strict=True,positions=8,stop=end,first_error=None)
    i = next(j for j in range(end+1) if ids[j]!=expected[j])
    slot = i//7
    word = grade["runs"][slot]
    matches = lambda n:[k for k,v in gold.items() if v.startswith(word[:n])]
    unique = next(n for n in range(1,7) if len(matches(n))==1)
    return dict(strict=False,positions=sum(grade["fields"].values()),stop=end,first_error=i,
                expected=list(gold)[slot],observed=matches(6)[0],possible_from_first_digit=sorted(matches(1)),
                first_unique_code_index=7*slot+unique-1,losses=[k for k in gold if not grade["fields"][k]],
                absent=[k for k,v in grade["present"].items() if not v])


def dictionary(data,gold):
    _,joint,_ = data["lh-01"]
    for r,mode in zip(joint,L["MODES"],strict=True):
        L["verify"](r,D,mode)
    check(L["seam_match"](joint[1],joint[2]),"joint witness")
    variants = {"rounded":joint[1],"both":joint[2]}
    for name,side in (("hsk-01","key"),("hsv-01","value")):
        if name not in data:
            continue
        p,rows,_ = data[name]
        fields(p,side=side,study="history-split",layer_parent=data["lh-01"][0]["stage"])
        for key in ("registered_cli","stage","registered_sides"):
            same(p[key],data["hsk-01"][0][key])
        for i,mode in enumerate(("reference","rounded",side)):
            (H if i==2 else L)["verify"](rows[i],D,mode)
            if i<2:
                same(H["control_holds"](rows[i],joint[i]),[])
        check(H["seam_ok"](rows[1],rows[2],joint[2],side),"first attention inputs changed")
        variants[side] = rows[2]
    base = variants["rounded"]
    same(len({x["layer_history"]["seam"]["output"] for x in variants.values()}),len(variants))
    effects = {"keys_when_values_rounded":difference(base,variants["key"]),
               "values_when_keys_bf16":difference(variants["key"],variants["both"])}
    if "value" in variants:
        effects.update(keys_when_values_bf16=difference(variants["value"],variants["both"]),
                       values_when_keys_rounded=difference(base,variants["value"]))
    scores = {k:outcome(v,gold) for k,v in variants.items()}
    # Count actual first-slot codes, including the delimiter, before comparing later choices.
    same(variants["key"]["token_ids"][:7],joint[2]["token_ids"][:7])
    same((scores["key"]["observed"],scores["both"]["observed"]),("Elm","Elm"))
    for k,v in variants.items():
        if k!="rounded":
            same(L["compare"](base,v,True)["state_holds"],[])
    return dict(all_four_cells=len(variants)==4,outcomes=scores,single_operand_edges=effects,
                same_wrong_opening_and_space=True,
                first_slot_logit_contrast=None,
                earlier_attention_calls=len(base["layer_history"]["visits"]),
                visited_words_per_operand=L["WORDS"],
                changed_word_visits={k:[sum(z[i] for z in v["layer_history"]["visits"]) for i in (2,3)]
                                     for k,v in variants.items()})


def sham(data,gold,original):
    base,_,key = data["early-02"][1]
    p,ts,_ = data["tailv-01"]
    Q["V"]["compare"]("sham",*data["early-02"][1])
    Q["V"]["compare"]("sham",*[T["normalized"](row,p["jobs"][i]) for i,row in enumerate(ts)])
    _,ks,_ = data["older-01"]
    for row,mode in zip(ks,Q["MODES"],strict=True):
        K["verify"](row,mode)
    c = K["contrast"](*ks)
    check(c["comparable_cut"] and c["state_holds"]==["wrong_first_divergence"],"cut or original hold")
    samples = ks[2]["older_keys"]["differences"]
    variants = dict(tail_key=key,tail_value=ts[2],older_keys=ks[2])
    out = dict(first_wrong=outcome(base,gold),older_cut_rows=K["CUT"],
               changed_cut_planes=c["changed_cut_planes"],first_changed_cut_layer=c["first_changed_cut_plane"]//6,
               sampled_changed_for_42=sum(row[41] for row in samples),sampled_words_per_step=len(samples)*1024,
               query_vs_older=None)
    if "q-query-01" in data:
        rows = data["q-query-01"][1]
        q = Q["compare"]("sham",*rows)
        variants["final_query"] = rows[2]
        out.update(unchanged_earlier_prompt_rows=32703,query_output_layers_changed=len(q["changed_attention_layers"]),
                   query_vs_older=difference(rows[2],ks[2]))
    out["contrasts"] = {name:difference(base,v) for name,v in variants.items()}
    out["same_original_forced_suffix"] = {name:v["token_ids"][49:]==original[49:]
                                         for name,v in {"reference":base,**variants}.items()}
    for v in variants.values():
        same(outcome(v,gold),out["first_wrong"])
        same(v["token_ids"][:49],base["token_ids"][:49])
    return out


def review(value=None,query=None):
    data = {key:load(key) for key in INDEX}
    for name,path in (("hsv-01",value),("q-query-01",query)):
        if path is not None or (BANK/name).exists():
            data[name] = load(name,path)
    cases = M["controls"]()
    join(data,cases)
    o = cases["archive_logbook"]["arms"]["k32"][0]
    same(o[48],151645)
    logbook = sham(data,cases["sham"]["gold"],o)
    logbook.update(control_only_decisions=M["decisions"](cases)["sham"],intervention_logit_contrast=None)
    return dict(questions=2,triplets=len(data),pending=sorted(set(EXTRA)-data.keys()),
                dictionary=dictionary(data,cases[D]["gold"]),sham=logbook,
                evidence={k:v[2][1] for k,v in data.items()},unassisted_scores_changed=False,
                release_qualified=False,eligible_for_unseen=False,timing_eligible=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--value",type=Path)
    parser.add_argument("--query",type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.value,args.query),sort_keys=True,allow_nan=False,indent=2))

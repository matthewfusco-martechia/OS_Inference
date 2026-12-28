"""Freeze a reserved name × position panel and four independent list tasks, on CPU."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
N = 32704
WIDTH = 2044
AT = (14050, 18138)
RADIUS = 512
LABELS = {"Elm":64229, "Ash":14595}
# Balanced order by document. First letter E/A selects the name. Second 0/1 selects the slot.
ORDER = ("E0 A0 A1 E1", "A0 E1 E0 A1", "E1 A1 A0 E0", "A1 E0 E1 A0")
SEEDS = tuple(1141720073 + i*193 for i in range(8))
REF = {
    "ProjectG32Check/g32.py":"1610d2d84391af27cda3c573caee89820517a448c982afac1802c9f54abc803c",
    "ProjectRecall/recall.py":"6a9d0dca7210a603b9aa2ad2fc52fd728ce8c6b08001701d935aa6843ac59d98",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def compact(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def helpers():
    files = [ROOT/"Research"/name for name in REF]
    check(all(digest(p.read_bytes())==pin for p,pin in zip(files,REF.values())), "study source")
    api = runpy.run_path(str(files[0]))
    lib = api["library"](ROOT)  # pins all project and quality sources before importing
    return api,lib,runpy.run_path(str(files[1]))


def geometry(rows):
    # Changing the name is two IDs. Changing location only exchanges a whole record with a neutral line.
    p,q = AT
    check(p%WIDTH==q%WIDTH and q-p==2*WIDTH, "chunk offset")
    for pos in AT:
        l,r = [rows[name,pos] for name in LABELS]
        changed = [i for i,(a,b) in enumerate(zip(l,r,strict=True)) if a!=b]
        check(changed==[pos+3,N-25] and all((l[i],r[i])==tuple(LABELS.values()) for i in changed),
              "name intervention")
    for name in LABELS:
        l,r = [rows[name,pos] for pos in AT]
        expected = l[:p]+l[q:q+15]+l[p+15:q]+l[p:p+15]+l[q+15:]
        check(len(r)==N and r==expected and l[p-RADIUS:p+15+RADIUS]==r[q-RADIUS:q+15+RADIUS],
              "location intervention or changed local context")


def project(tok,seed,work):
    """A disjoint four-field task. Only the last six-digit field belongs to this private turn."""
    def ids(s):
        return tok.encode(s,add_special_tokens=False).ids
    rng = random.Random(seed)
    facts = list(map(str,rng.sample(range(100000,1000000),4)))
    names = ["archive","library","search"]
    filler = ids("".join(f"Check {i}. {rng.choice(names)} item {rng.randrange(2000)} "
                         f"{rng.choice(('accepted','rechecked','deferred','tested'))}.\n"
                         for i in range(1,3800)))
    prompt = ids("<|im_start|>user\nRead the build journal. Only ACTIVE entries give release codes.\n")
    positions = [1221,16351,29652]
    tail = ids("\nReturn the ACTIVE release codes for archive, library, search, then my private "
               "ticket number. Reply with only these four six-digit numbers in order, separated by spaces."
               +work["END"])
    positions.append(N-6-len(tail))
    used = 0
    for i,(pos,value) in enumerate(zip(positions,facts,strict=True)):
        name = f"ACTIVE {names[i]} release code" if i<3 else "My private ticket number"
        head = ids(f"\n{name} = ")
        size = pos-len(prompt)-len(head)
        check(size>0 and used+size<=len(filler), "journal filler")
        prompt += filler[used:used+size]+head+ids(value)
        if i<3:
            prompt += ids("\n")
        used += size
        check(prompt[pos:pos+6]==ids(value), "journal position")
    prompt += tail
    check(re.findall(r"(?<!\d)\d{6}(?!\d)",tok.decode(prompt))==facts, "answer leakage")
    return prompt,dict(kind="journal",seed=seed,positions=positions,expected=facts,
                       fields=names+["private"],ticket=facts[-1])


def generate(tok,lib,recall):
    prior,work = lib["quality"]["prior"],lib["work"]
    names = prior["NAMES"]
    def ids(s):
        return tok.encode(s,add_special_tokens=False).ids
    jobs,files = [],{}
    banned = set(work["SECRETS"].values())
    for seed in [0]+[v[2] for v in lib["quality"]["PAIRS"]]+[931256114+193*i for i in range(6)]:
        banned.update(prior["records_for_seed"](seed)[0])

    def add(row,doc,case):
        check(lib["valid_ids"](row,N) and row[-9:]==ids(lib["quality"]["END"]), "prompt geometry")
        name = f"reserved_{len(jobs):02}"
        files[name] = compact(row)
        jobs.append(dict(index=len(jobs),name=name,document=doc,n=N,
                         prompt_sha256=digest(files[name]),**case))

    blank = ids("\nTicket reviewed and closed. The notes are in the local service log.\n")
    check(len(blank)==15, "neutral length")
    for d,seed in enumerate(SEEDS):
        if d>=6:
            prompt,case = project(tok,seed,work)
            codes = case["expected"]
            add(prompt,d,case)
        else:
            codes,order = prior["records_for_seed"](seed)
            base,starts = prior["prompt"](tok,N,seed,document="logbook")
            fields = [names[i] for i in order]
            check(all(tok.decode(base).count(c)==1 for c in codes), "repeated station code")
            if d>=4:
                add(base,d,dict(kind="list",seed=seed,positions=starts,fields=fields,
                                expected=[codes[i] for i in order]))
            else:
                check(starts==[1001,5243,9809,14050,18617,22858,27424,31665], "record starts")
                rows = {}
                # Keep all other labels, codes, and filler identical within this document.
                # Hazel now follows both potential locations and stays fixed for all four requests.
                body = base[:-48]
                body[20550:20565] = base[starts[4]:starts[4]+15]
                starts[4] = 20550
                for pos in AT:
                    body[pos-RADIUS:pos+15+RADIUS] = (base[14050-RADIUS:14050]+blank+
                                                     base[14065:14065+RADIUS])
                for label in ORDER[d].split():
                    station = "Elm" if label[0]=="E" else "Ash"
                    pos = AT[int(label[1])]
                    row = body + recall["single"](tok,station)
                    row[pos:pos+15] = ids(f"\n[Station {station}] code = {codes[3]}\n")
                    text = tok.decode(row)
                    check(text.count("[Station ")==8 and all(text.count(c)==1 for c in codes),
                          "ambiguous record")
                    nms = list(names)
                    nms[3],starts[3] = station,pos
                    for offset,name,c in zip(starts,nms,codes,strict=True):
                        rec = ids(f"\n[Station {name}] code = {c}\n")
                        check(row[offset:offset+len(rec)]==rec, "record corruption")
                    rows[station,pos] = row
                    add(row,d,dict(kind="single",seed=seed,position=pos,fields=[station],
                                   expected=[codes[3]],records=dict(zip(nms,codes,strict=True))))
                geometry(rows)
        check(len(set(codes))==len(codes) and not banned.intersection(codes), "reused answer")
        banned.update(codes)
    check(len(jobs)==len(set(files.values()))==20, "incomplete panel")
    manifest = dict(schema=1,length=N,chunk=WIDTH,forced=64,seed_order=list(SEEDS),
                    tokenizers="0.22.2",tokenizer_sha256=work["prior"]["PROFILE"]["tokenizer.json"],
                    source=digest(Path(__file__).read_bytes()),helpers=REF,context_radius=RADIUS,
                    units="Four documents, each with name crossed by position. Two independent lists "
                          "and two separate four-field journals. No tuning or replacement.",
                    gates="Compare all 64 IDs separately from before-stop exact and positional fields. "
                          "No new field, format, stop, strict, or foreign-ticket failure. "
                          "Use the same-input fresh control and keep all failed attempts.",
                    jobs=jobs)
    return manifest,files


def frozen(tok,lib,recall):
    manifest,files = generate(tok,lib,recall)
    check(compact(manifest)+b"\n"==(HERE/"panel.json").read_bytes(),"reserved panel drift")
    return manifest,files


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    args=p.parse_args()
    _,lib,recall=helpers()
    plan,_=frozen(lib["work"]["tokenizer"](args.tokenizer),lib,recall)
    print(digest(compact(plan)+b"\n"))

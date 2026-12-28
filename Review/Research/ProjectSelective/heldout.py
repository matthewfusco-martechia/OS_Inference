"""Independent reserved-panel scoring. Derive each answer from the exact input, never an output."""
from hashlib import sha256
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
PANEL = "86533fb7b58001152379d3bc9a70cda88afd86e68bf1bac24033d826d99eebfd"
FREEZE = "3063e6144e8d59468ca5bbd0259b25cbf3a9c892a46a5e991529d917f878accc"
if (sha256((HERE/"panel.py").read_bytes()).hexdigest()!=PANEL or
        sha256((HERE/"panel.json").read_bytes()).hexdigest()!=FREEZE):
    raise ValueError("reserved inputs differ from pre-registration")
panel = runpy.run_path(str(HERE/"panel.py"))
check = panel["check"]


def extract(text,kind):
    """Parse the actual records and the actual question, without consulting seeds or expected IDs."""
    if kind=="journal":
        entries = re.findall(r"\nACTIVE ([a-z]+) release code = ([0-9]{6})\n",text)
        private = re.findall(r"\nMy private ticket number = ([0-9]{6})\n",text)
        check(len(entries)==3 and len(private)==1,"journal structure")
        entries.append(("private",private[0]))
        matched = re.findall(r"Return the ACTIVE release codes for (.+?), then my private ticket number\.",text)
        check(len(matched)==1,"journal query")
        request = matched[0].split(", ")+["private"]
    else:
        entries = re.findall(r"\n\[Station ([A-Za-z]+)\] code = ([0-9]{6})\n",text)
        check(len(entries)==8,"station structure")
        if kind=="single":
            request = re.findall(r"What is the six-digit code for Station ([A-Za-z]+)\?",text)
            check(len(request)==1,"one requested station")
        else:
            matched = re.findall(r"List the six-digit codes in this exact station order: (.+?)\. Reply",text)
            check(kind=="list" and len(matched)==1,"list query")
            request = matched[0].split(", ")
    values = dict(entries)
    check(len(values)==len(entries)==len(set(values.values())) and
          len(set(request))==len(request) and set(request)<=set(values) and
          (kind=="single" or len(request)==len(values)),"ambiguous records")
    return {name:values[name] for name in request},values


class Heldout:
    def __init__(self,tokenizer):
        self.g,self.lib,self.recall = panel["helpers"]()
        self.tok = self.lib["work"]["tokenizer"](tokenizer)
        manifest,self.files = panel["frozen"](self.tok,self.lib,self.recall)
        self.jobs = manifest["jobs"]
        self.secrets = set(self.lib["work"]["SECRETS"].values())
        self.secrets.update(j["ticket"] for j in self.jobs if j["kind"]=="journal")
        self.keys = {}
        for j in self.jobs:
            name = j["name"]
            text = self.tok.decode(self.lib["parse"](self.files[name]))
            requested,all_codes = extract(text,j["kind"])
            check(list(requested)==j["fields"] and list(requested.values())==j["expected"] and
                  all(c not in text for c in self.secrets-{j.get("ticket")}),"answer or isolation error")
            self.keys[name] = requested,all_codes

    def score(self,job,ids):
        check(self.lib["valid_ids"](ids,64) and job==self.jobs[job["index"]],"changed request or IDs")
        target,all_codes = self.keys[job["name"]]
        end = next((i for i,x in enumerate(ids) if x in (151643,151645)),64)
        raw = self.tok.decode(ids[:end],skip_special_tokens=True)
        full = self.tok.decode(ids,skip_special_tokens=False)
        fields = re.findall(r"(?<!\d)\d{6}(?!\d)",raw)
        runs = re.findall(r"\d+",raw)
        expected = list(target.values())
        exact = raw.split()==expected
        correct = {k:i<len(fields) and fields[i]==v for i,(k,v) in enumerate(target.items())}
        detail = {}
        if job["kind"]=="single":
            label, = target
            detail = self.recall["grade"](self.tok,ids,label,all_codes,job["position"])
            check(detail["exact"]==exact and detail["visible_ids"]==end,"single-code score disagreement")
        elif job["kind"]=="list":
            prior = self.lib["quality"]["prior"]["score"](self.tok,ids,job["seed"])
            check(exact==prior["exact_answer"] and expected==prior["expected"] and
                  sum(correct.values())==prior["correct_positions"] and prior["answer_tokens"]==end,
                  "list score disagreement")
        else:
            case = dict(field_names=list(target),expected=expected,session="heldout")
            prior = self.lib["verify"]["score"](self.tok,ids,case)
            check(prior["exact"]==exact and prior["correct"]==correct,"journal score disagreement")
        foreign = self.secrets-{job.get("ticket")}
        observed = {k:fields[i] if i<len(fields) else None for i,k in enumerate(target)}
        return dict(exact=exact,fields=correct,correct_positions=sum(correct.values()),expected=target,
                    visible=bool(raw.strip()),visible_text=raw,visible_ids=end,
                    stop_id=ids[end] if end<64 else None,stopped=end<64,reached_limit=end==64,
                    format_ok=len(raw.split())==len(target) and all(re.fullmatch("[0-9]{6}",s)
                                                                  for s in raw.split()),
                    raw_runs=runs,raw_slot_correct={k:i<len(runs) and runs[i]==v
                                                  for i,(k,v) in enumerate(target.items())},
                    foreign_markers=any(c in full or c in raw or c in self.tok.decode(ids)
                                        for c in foreign),details=detail,
                    predictions_sha256=self.lib["quality"]["stamp"](ids)),observed,raw.strip()


def crossover(jobs,pairs):
    """Summarize the complete 2-by-2 per document. Journals and lists stay independent."""
    by_name = {p["name"]:p for p in pairs}
    check(len(by_name)==len(pairs) and set(by_name)<={j["name"] for j in jobs},"duplicate or foreign pair")
    documents = []
    for d in range(4):
        cases = [j for j in jobs if j["document"]==d]
        if not all(j["name"] in by_name for j in cases):
            continue
        def contrasts(arm):
            cells = {(j["fields"][0],j["position"]):int(by_name[j["name"]][arm]["exact"]) for j in cases}
            a,b = panel["AT"]
            return dict(total=sum(cells.values()),ash_minus_elm=[cells["Ash",p]-cells["Elm",p] for p in (a,b)],
                        later_minus_earlier={k:cells[k,b]-cells[k,a] for k in panel["LABELS"]})
        documents.append(dict(document=d,control=contrasts("control"),candidate=contrasts("candidate")))
    return documents

"""Recount eight archived prompts, all forced IDs and both field scores. No model or tokenizer."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import random
import re
from statistics import mean, median

BANK = Path(__file__).resolve().parents[2]/"docs/prefill/m5-backends"
PIN = "6e0f908177b19f3bf200540ab47a1242db817ffb34b14c1ffc56f863581dd505"
BUNDLE = "a5ffedfee79251c49bdb852eedae21a56ab8615502a9c8233b6508c269c34b89"
ARMS = ("original","os","mlx","llama")
NAMES = ("dictionary","logbook","program","routing")
ORDER = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
SCHEDULE = [(n,task,31075191+n+193*j,ARMS[k]) for n in (8192,32704)
            for j,task in enumerate(NAMES) for k in ORDER[j]]
GIB = 1 << 30


def require(ok,message):
    if not ok:
        raise ValueError(message)


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(bank):
    """Bind the complete small public input set before using a single verdict or clock."""
    bank = Path(bank).resolve(strict=True)
    files = ["positions.json","backends/plan.json","backends/plan.sha256","backends/verified.json"]
    files += [f"backends/{i:02}.json" for i in range(32)]
    raw = {}
    for name in files:
        path = bank/name
        require(path.resolve()==path and path.is_file() and 0<path.stat().st_size<65536,"archive input")
        raw[name] = path.read_bytes()
    require(fingerprint({name:sha256(b).hexdigest() for name,b in raw.items()})==BUNDLE,"archive changed")
    require(raw["backends/plan.sha256"]==(PIN+"\n").encode() and
            sha256(raw["backends/plan.json"]).hexdigest()==PIN,"plan pin")
    return {name:json.loads(data) for name,data in raw.items() if name.endswith(".json")}


def targets(task,seed):
    """Regenerate answer keys alone from the public task definitions."""
    rng = random.Random(seed)
    if task=="program":
        a,b = rng.sample(range(3,19),2)
        return [str((a+b)*rng.randint(2,6)+2*rng.randint(1,5))]
    if task=="routing":
        codes = rng.sample(range(100000,1000000),16)
        choices = [rng.randrange(2) for _ in range(8)]
        return [str(codes[2*i+choices[i]]) for i in rng.sample(range(8),4)]
    require(task in NAMES[:2],"task")
    codes = rng.sample(range(100000,1000000),8)
    return [str(codes[i]) for i in rng.sample(range(8),8)]


def score(row):
    ids = row["token_ids"]
    require(len(ids)==64 and all(type(t) is int and 0<=t<151936 for t in ids)
            and fingerprint(ids)==row["tokens_sha256"],"prediction stream")
    stop = next((i for i,t in enumerate(ids) if t in (151643,151645)),None)
    visible = ids[:stop]
    text = row["answer"]
    fields = text.split()
    expected = targets(row["task"],row["seed"])
    require(expected==row["expected"],"target drift")
    # All numeric outputs here use Qwen's one-ID digits and single-space token.
    # For prose, validate the digit sequences and rely on the pinned visible
    # transcript for the remaining characters. No tokenizer is reconstructed.
    symbols = "".join(str(t-15) if 15<=t<=24 else " " if t==220 else "?" for t in visible)
    numbers = re.findall(r"[0-9]+",text)
    require(numbers==re.findall(r"[0-9]+",symbols) and
            ("?" in symbols and not all(w.isdecimal() for w in fields)
             or "?" not in symbols and symbols.strip()==text),"ID / visible text mismatch")
    single = len(expected)==1
    legacy_fields = [text] if single else re.findall(r"(?<!\d)\d{6}(?!\d)",text)
    legacy = sum(a==b for a,b in zip(expected,legacy_fields))
    positional = [i<len(fields) and fields[i]==x for i,x in enumerate(expected)]
    exact = fields==expected
    require(row["exact_answer"] is exact and row["correct_positions"]==legacy,"frozen score")
    if exact:
        require(symbols.split()==expected,"exact claim not supported by IDs")
    # A seven-digit run occupies one slot. Do not silently shift the rest.
    widths = [len(x) for x in numbers]
    standalone = single and len(fields)==1 and fields==numbers
    good_format = standalone if single else fields==numbers and widths==[6]*len(expected)
    short = 0 if single else max(0,len(expected)-len(numbers))
    return dict(stop_index=stop,stop_id=None if stop is None else ids[stop],exact=exact,
                success=exact and stop is not None,format_ok=good_format,
                legacy=legacy,positional=sum(positional),correct_by_position=positional,
                omitted_code_slots=short,extra_codes=0 if single else max(0,len(numbers)-len(expected)),
                malformed_codes=0 if single else sum(w!=6 for w in widths),
                no_standalone_program_answer=single and not standalone)


def measure(row,mark):
    ttft,tps = row["ttft_s"],row["decode_tps"]
    require(all(type(x) in (float,int) and isfinite(x) and x>0 for x in (ttft,tps))
            and row["swapouts_pages"]==0,"clock or swap")
    forced = ttft+63/tps
    samples = row["resident_samples"]
    require(samples and all(type(x) is int and 0<x<=48*GIB for x in samples)
            and max(samples)/GIB==row["sampled_gib"] and
            forced<=row["ended_unix"]-row["created_unix"],"samples or duration")
    details,arm,n = row["details"],row["arm"],row["n"]
    stop = mark["stop_index"]
    if arm in ("mlx","llama"):
        require(details["predictions"]==row["token_ids"] and details["ttft_s"]==ttft and
                details["generation_tps"]==tps and isclose(details["generation_s"]*tps,63,rel_tol=1e-12),
                "decode intervals")
        if arm=="llama":
            require(details["first_eog_index"]==(-1 if stop is None else stop)
                    and details["cache_before"]==0 and details["cache_tokens"]==n+63,"llama stop or cache")
        else:
            require(details["answer_tokens"]==(64 if stop is None else stop) and details["answer"]==row["answer"]
                    and details["reused_tokens"]==0 and details["kv_end_offset"] in (n+63,n+64),"MLX stop or cache")
    else:
        require(row["reused_tokens"]==0 and row["cache_bits"]==4 and row["grouped_prefill"] is (arm=="os"),
                "native route")
    # Only endpoints are timed. Bound the first stop within this same
    # trace, charging the entire measured interval when no stop occurs.
    lo = forced if stop is None or stop==63 else ttft
    hi = ttft if stop==0 else forced
    return dict(ttft_s=ttft,decode_tps=tps,forced_engine_s=forced,peak_bytes=max(samples),
                stop_or_cap_interval_s=[lo,hi],correct_stop_interval_s=[lo,hi] if mark["success"] else None)


def rates(group):
    hits = sum(r["success"] for r in group)
    total = sum(r["forced_engine_s"] for r in group)
    lo,hi = [sum(r["stop_or_cap_interval_s"][j] for r in group) for j in (0,1)]
    return dict(attempts=len(group),correct_stopped=hits,forced_engine_s=total,
                correct_per_forced_engine_min=60*hits/total,
                same_trace_correct_per_stop_or_cap_engine_min_bounds=[60*hits/hi,60*hits/lo])


def summarize(group):
    require([r["task"] for r in group]==list(NAMES),"missing task")
    peak = max(r["peak_bytes"] for r in group)/GIB
    basic = rates(group)
    no_stop = sum(r["stop_index"] is None for r in group)
    wrong_stopped = sum(r["stop_index"] is not None and not r["exact"] for r in group)
    require(basic["correct_stopped"]+wrong_stopped+no_stop==4,"denominator")
    return dict(**basic,exact=sum(r["exact"] for r in group),wrong_stopped=wrong_stopped,
                stopped_format_ok_wrong=sum(r["stop_index"] is not None and r["format_ok"] and not r["exact"]
                                            for r in group),
                no_stop=no_stop,capped_exact=sum(r["stop_index"] is None and r["exact"] for r in group),
                bad_format=sum(not r["format_ok"] for r in group),
                stopped_bad_format=sum(r["stop_index"] is not None and not r["format_ok"] for r in group),
                **{k:sum(r[k] for r in group) for k in ("legacy","positional","omitted_code_slots",
                   "malformed_codes","extra_codes","no_standalone_program_answer")},
                mean_ttft_s=mean(r["ttft_s"] for r in group),
                median_decode_tps=median(r["decode_tps"] for r in group),
                sampled_peak_gib=peak,all_sampled_below_12_gib=peak<12,
                attempts_at_or_above_12_gib=sum(r["peak_bytes"]>=12*GIB for r in group),
                under_12_observed_correct_per_forced_engine_min=basic["correct_per_forced_engine_min"] if peak<12 else None,
                leave_one_out={t:rates([r for r in group if r["task"]!=t]) for t in NAMES})


def analyze(bank):
    plan = bank["backends/plan.json"]
    verified,positions = bank["backends/verified.json"],bank["positions.json"]
    require(plan["schedule"]==list(map(list,SCHEDULE)) and plan["host"]==dict(cpu="Apple M5 Pro",ram_bytes=48*GIB)
            and verified["status"]=="verified" and verified["plan_sha256"]==positions["plan_sha256"]==PIN,
            "study identity")
    prompts,rows,changes = {},[],[]
    for i,(n,task,seed,arm) in enumerate(SCHEDULE):
        row = bank[f"backends/{i:02}.json"]
        require((row["index"],row["n"],row["task"],row["seed"],row["arm"],row["plan"])==
                (i,n,task,seed,arm,PIN),"schedule")
        p = row["prompt_sha256"],row["record_positions"]
        require(prompts.setdefault((n,task),p)==p,"changed question")
        mark = score(row)
        identity = dict(index=i,n=n,arm=arm,task=task)
        rows.append(dict(**identity,**mark,**measure(row,mark)))
        if mark["legacy"]!=mark["positional"]:
            changes.append(dict(**identity,**{k:mark[k] for k in ("legacy","positional","correct_by_position")}))
    require(len({p[0] for p in prompts.values()})==8 and changes==positions["changes"],"distinct prompts or rescore")
    result = {}
    for n in (8192,32704):
        result[str(n)] = {}
        for arm in ARMS:
            table = summarize([r for r in rows if r["n"]==n and r["arm"]==arm])
            old = verified["lengths"][str(n)]
            a,b = old[arm],positions["lengths"][str(n)][arm]
            require(table["exact"]==a["exact_of_4"]==b["strict_answers_of_4"] and
                    table["legacy"]==a["correct_of_21"]==b["legacy_of_21"] and
                    table["positional"]==b["positional_of_21"] and
                    table["sampled_peak_gib"]==a["sampled_peak_gib"]==b["sampled_peak_gib"] and
                    table["median_decode_tps"]==b["median_decode_tps"] and
                    isclose(table["mean_ttft_s"],b["mean_s"],rel_tol=1e-12) and
                    isclose(table["forced_engine_s"]/4,old["extra"][arm]["mean_engine_s"],rel_tol=1e-12),
                    "publication mismatch")
            result[str(n)][arm] = table
    return dict(plan_sha256=PIN,input_receipt=BUNDLE,documents=len(prompts),attempts=len(rows),
                lengths=result,cases=rows,changes=changes,
                unavailable=dict(first_visible_s=None,correct_stop_s=None,energy_j=None,
                                 correct_per_joule=None,sustained_under_12_gib_per_min=None),
                clock="Prepared input to ID 64, including post-stop IDs. Bounds truncate these same traces only.")


def review(bank=BANK):
    return analyze(read(bank))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("bank",type=Path,nargs="?",default=BANK)
    print(json.dumps(review(p.parse_args().bank),indent=2,allow_nan=False,sort_keys=True))

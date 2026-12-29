"""Offline counterexamples on one previously scored synthetic list. No generator imports."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
LINK = HERE.parent/"ProjectOrderAttribution/review.py"
if LINK.resolve()!=LINK or sha256(LINK.read_bytes()).hexdigest()!="7e73acc81286d9d0a57a6c13996d4818db4a48c76a15a627d49eae18e72a2c35":
    raise ValueError("changed public receipt checker")
A = runpy.run_path(str(LINK))
check,eq,stops = (A[k] for k in ("check","eq","STOPS"))


def published(bank):
    # Permit new unrelated catalog entries. Resolve only the three pinned completed ones.
    catalog = json.loads((bank.parent/"catalog.json").read_bytes())
    eq(catalog["schema"],1,"catalog format")
    for key,(stamp,kind,_) in A["PINS"].items():
        idx = A["read"](bank/key/"index.json",stamp)
        eq(catalog["studies"][key],dict(stamp=stamp,kind=kind,registration=idx["study"]["pin"],
             stopped=False,measurements=len(idx["files"])),"wrong or unfinished registration")
    return A["load"](bank)


def bound(ids):
    """Earliest budget exclusion assuming individual digit IDs and single-ID separators."""
    check(len(ids)==64 and all(type(v) is int and 0<=v<151936 for v in ids),"stream")
    done = digits = 0
    first,with_stop,stop = None,None,None
    minimum = 55
    for i,t in enumerate(ids):
        if t in stops:
            stop = i
            break
        if 15<=t<=24:
            digits += 1
        elif digits:
            check(digits==6,"unexpected interior fragment")
            done,digits = done+1,0
        need = 8-done
        check(need>=0 and digits<=min(6,need*6),"unexpected list")
        # Complete the open run for free where possible. Require no more labels.
        minimum = (i+1) + 6*need-digits + max(0,need-1)
        if minimum+1>64 and with_stop is None:
            with_stop = i
        if minimum>64 and first is None:
            first = i
    return dict(first_blocks_eight=first,first_blocks_eight_plus_stop=with_stop,
                stop=stop,minimum_preserving_visible_prefix=minimum)


def compare(xs,ys,i):
    """Only score a disagreement reached by both histories, never a post-stop suffix."""
    check(len(xs)==len(ys)==64 and 0<=i<64 and xs[i]!=ys[i],"no opposing decisions")
    check(not stops_in(xs[:i]+ys[:i]),"decision after stop")
    diff = [k for k in range(i) if xs[k]!=ys[k]]
    return dict(index=i,choices=[xs[i],ys[i]],previous_differences=diff,
                equal_immediate_history=i-1-diff[-1] if diff else i)


def stops_in(ids):
    return any(t in stops for t in ids)


def bare(names):
    codes = A["reference"]("original")[0]
    return [220 if x==" " else 15+int(x) for x in " ".join(codes[k] for k in names)]


def contrast(plan,rows,a,b,i,completed):
    jobs = [plan["jobs"][k] for k in (a,b)]
    orders = [A["reference"](j["name"])[1] for j in jobs]
    xs,ys = [rows[k]["token_ids"] for k in (a,b)]
    expected = [bare(order) for order in orders]
    for ids,target in zip((xs,ys),expected,strict=True):
        eq(ids[:i],target[:i],"prior field, digit or separator already wrong")
    delta = compare(xs,ys,i)
    old = [set(order[:completed]) for order in orders]
    return dict(delta,questions=[j["name"] for j in jobs],correct_prior_fields_each=completed,
                same_completed_set=old[0]==old[1],
                same_remaining_order=orders[0][completed:]==orders[1][completed:],
                correct_choices=[x==t[i] for x,t in zip(delta["choices"],expected,strict=True)],
                trailing_equal_prompt_ids=32703-max(jobs[1]["changed_ids"]))


def analyze(data):
    audited = A["analyze"](data)  # frozen labels, grades, histories, attempted jobs and schema linkage
    plan,_,rows,_ = data["order-01"]
    ids = [rows[i]["token_ids"] for i in range(6)]
    capacity = {f'{j["group"]}_{j["name"]}':bound(seq) for j,seq in zip(plan["jobs"],ids,strict=True)}

    # G64 changed before a different output ID could have been fed back.
    x,y = ids[0],ids[3]
    eq(x[:4],y[:4],"different generated label")
    eq(x[:4],[39,68326,25,220],"unexpected Hazel label")
    check(not stops_in(x+y),"G64 capped contrast requires two pre-stop streams")
    g64 = compare(x,y,4)
    last = max(i for i in range(64) if x[i]!=y[i])
    g64.update(questions=["original","exchange"],label="Hazel",last_difference=last,
               equal_suffix_to_limit=63-last)

    # Index 42 is the next digit after six correct fields and a space.
    # Index 48 is the separator after seven correct fields.
    digit = contrast(plan,rows,1,5,42,6)
    separator = contrast(plan,rows,1,2,48,7)
    check(digit["same_completed_set"] and digit["same_remaining_order"],"not an order-only permutation")
    eq(digit["correct_choices"],[True,False],"wrong Birch comparison")
    eq(separator["correct_choices"],[False,True],"wrong boundary comparison")
    check(ids[1][48] in stops and ids[2][48]==220,"not a stop/space conflict")
    on = data["schema-01"][2][5]
    event,selected = on["schema_stop"],on["token_ids"]
    check(event["replaced"] and event["raw_id"]==ids[1][48] and
          selected[:49]==ids[1][:48]+[220],"wrong assistance")
    assisted = compare(selected,ids[2],49)
    for case,stream in (("original",selected),("exchange",ids[2])):
        target = bare(A["reference"](case)[1])
        check(stream[:55]==target and stream[55] in stops,"conditional last digit or stop")
    assisted.update(questions=["original_assisted","exchange_unassisted"],both_correct_at_49=True,
                    supplied_index_in_first=48,after_natural_stop_comparable=False)
    return dict(schema=1,documents=1,evidence=audited["evidence"],budget=capacity,
                g64_first_digit=g64,k32_birch=digit,k32_boundary=separator,assisted_only=assisted,
                crosses_measured=0,changes_scores=False,release_qualified=False)


def review(bank=A["BANK"]):
    return analyze(published(Path(bank)))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank",nargs="?",type=Path,default=A["BANK"])
    print(json.dumps(review(parser.parse_args().bank),sort_keys=True,indent=2))

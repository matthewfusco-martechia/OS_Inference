"""Can ordinary questions share the fixed-width prefix? CPU geometry only."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    "Engine.cpp":"855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    "ProjectPrefix.cpp":"df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
    "ProjectBudget.cpp":"42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    "Backend.hpp":"e1ad7e0247922c9e592038438853f274e261edb30d210a697981c7dc5b95536c",
    "include/OscillaEngine.h":"87152c71ef1f1d44cc7b6f0bbc7234f68f9ef07d094f0d5de5cc9ba07ef27c17",
    "include/OscillaProjectBudget.h":"d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98"
}
BASE = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
WORK = ROOT/"scripts/project/workload.py"
QUESTIONS = HERE/"questions.json"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def geometry(n):
    check(type(n) is int and 2048 < n <= 131072,"prompt length")
    last = n-1
    pieces = (last-1)//2048 + 1
    width = (last-1)//pieces + 1
    # Intersection of the ranges for a fixed piece count and width.
    lo = 2+max(2048*(pieces-1),pieces*(width-1))
    hi = min(131072,1+pieces*width)
    check(lo<=n<=hi,"bad bounds")
    return width,lo,hi


def complete(ids,cap):
    check(type(cap) is int and 0<=cap<=len(ids),"public cap")
    w = geometry(len(ids))[0]
    return min(len(ids)-1,cap)//w*w


def common(x,y,cap):
    if geometry(len(x))[0]!=geometry(len(y))[0]:
        return 0
    end = min(complete(x,cap),complete(y,cap))
    first = next((i for i in range(end) if x[i]!=y[i]),end)
    width = geometry(len(x))[0]
    return first//width*width


def costs(n,m,rows,hit):
    # Row arithmetic for 16 KiB pages. Hold a 41-ID chat with 64 outputs.
    # A replacement retains the original until the next answer commits.
    def pages(x):
        return (x+511)//512*512
    width = geometry(n)[0]
    shared = rows//width*width
    prefix = pages(shared)
    a = pages(n+64-shared)
    b = pages(m+64-hit)
    base = 512+prefix+2560
    return tuple(x*46080 for x in (base+max(2048,a),base+a+b,base+a+2*b))


def lines(sets):
    for cap,src,targets,counts in sets:
        for x,hit in zip(targets,counts,strict=True):
            values = (hit,*costs(len(src),len(x),cap,hit))
            yield (" ".join(map(str,values))+"\n").encode()


def native(root,sets):
    src = root/"Sources/OscillaEngine"
    check(all(digest((src/name).read_bytes())==pin for name,pin in SOURCES.items()),
          "wrong patch source")
    with tempfile.TemporaryDirectory() as tmp:
        binpath = Path(tmp)/"check"
        subprocess.run(["clang++","-std=c++17","-O2","-I",str(src/"include"),"-I",str(src),
                        src/"Engine.cpp",src/"ProjectBudget.cpp",HERE/"match.cpp","-o",binpath],check=True,timeout=90)
        # Use one seed mapping at a time. Untouched planes never hold values.
        with tempfile.TemporaryFile(mode="w+b") as f:
            for cap,source,targets,counts in sets:
                def line(values):
                    f.write((" ".join(map(str,values))+"\n").encode())
                line((len(source),cap,geometry(len(source))[0],len(targets)))
                line(source)
                for row in targets:
                    line((len(row),cap,geometry(len(row))[0]))
                    line(row)
            f.seek(0)
            output = subprocess.check_output([binpath],stdin=f,timeout=90)
        check(output==b"".join(lines(sets)),"C++ match differed")
        return output


def study(tok,library,questions,worktree=None):
    check(len(questions)==len(set(questions))==16 and all(x.strip()==x and x for x in questions),
          "changed question list")
    m,files = library["generate"](tok)
    check(library["manifest_bytes"](m)==library["FROZEN"].read_bytes(),"project drift")
    layouts = []
    checks = []
    records = []
    for n in library["SIZES"]:
        cap = library["PUBLIC"][n]
        def actor(name):
            c = next(job for job in m["cases"] if job["size"]==n and job["name"]==name)
            prompt = json.loads(files[c["path"]])
            return prompt,c["fact_offsets"][-1]+6

        a,_ = actor("baseline")
        b,_ = actor("agent_b")
        check(common(a,b,cap)==cap,"padded control")
        width,lo,hi = geometry(n)
        offsets = [delta for delta in range(-256,257) if geometry(n+delta)[0]==width]
        records.append(dict(ids=n,shareable=cap,width=width,nearest_lower=lo,nearest_upper=hi,
                            offsets_within_256=offsets,control=common(a,b,cap)))
        checks.append((cap,a,[b],[cap]))
        for layout in ("ticket","with_notes"):
            def variants(name):
                source,end = actor(name)
                before = source[:end]
                if layout=="ticket":
                    text = name+" private notes follow.\nMy private ticket number = "+library["SECRETS"][name]
                    before = source[:cap]+tok.encode(text,add_special_tokens=False).ids
                return [before+tok.encode("\n"+question+library["END"],add_special_tokens=False).ids
                        for question in questions]
            left,right = variants("agent_a"),variants("agent_b")
            allrows = left+right
            check(all(src[:cap]==a[:cap] for src in allrows),"wrong shared project")
            check(all(geometry(len(x))[0]==library["balanced"](len(x)) for x in allrows),
                  "independent width check")
            seed = [common(a,row,cap) for row in right]
            checks.append((cap,a,right,seed))
            pairs = []
            diagonal,joined = [],[]
            for i,src in enumerate(left):
                counts = [common(src,row,cap) for row in right]
                checks.append((cap,src,right,counts))
                pairs.extend(v for j,v in enumerate(counts) if i!=j)
                diagonal.append(counts[i])
                joined.extend(costs(len(src),len(y),cap,counts[j]) for j,y in enumerate(right) if i!=j)
            check(len(pairs)==240 and max(pairs)<=cap,"pair coverage")
            def counts(rows):
                return dict(total=len(rows),eligible=sum(x>0 for x in rows),all_authorized=sum(x==cap for x in rows),
                            rows=sum(rows),distribution={str(k):v for k,v in sorted(Counter(rows).items())})
            ceiling = 2560 << 20
            check(len(joined)==len(pairs) and all(x<=ceiling for x,_,_ in joined),"first agent admission")
            layouts.append(dict(base_ids=n,private=layout,cap=cap,
                                pair_admissions=sum(b<=ceiling for _,b,_ in joined),
                                replacements=sum(r<=ceiling for _,_,r in joined),
                                required_bytes=[min(x[1] for x in joined),max(x[1] for x in joined)],
                                lengths=[list(map(len,arm)) for arm in (left,right)],
                                widths=[[geometry(len(x))[0] for x in arm] for arm in (left,right)],
                                ordered_distinct=counts(pairs),same_question=counts(diagonal),
                                fixed_to_free=counts(seed),prepared_sha256=digest(library["encoded"](allrows))))
    outs = [v for _,_,_,vals in checks for v in vals]
    raw = b"".join(lines(checks))
    if worktree is not None:
        check(raw==native(worktree,checks),"native drift")
    return dict(schema=1,base=BASE,source=SOURCES,workload=digest(WORK.read_bytes()),
                program=digest(Path(__file__).read_bytes()),harness=digest((HERE/"match.cpp").read_bytes()),
                questions=digest(QUESTIONS.read_bytes()),tokenizer=m["profile_sha256"]["tokenizer.json"],
                controls=records,layouts=layouts,comparisons=len(outs),expected_counts_sha256=digest(raw),
                release_qualified=False,
                scope="Synthetic prepared ID lengths, no model calls or timings. Pairs share questions. "
                      "These counts are neither independent samples nor estimated product hit rates.")


def run(tokenizer,root=None):
    check(digest(WORK.read_bytes())=="b13f8c72861114dcdb6981be78320d0639d35be4460ed08f3558431a69b90841",
          "different fixture code")
    check(digest(QUESTIONS.read_bytes())=="0edbf9be91500b19baf92e8defc42e76fb85ca789b88db025291321e621093c3",
          "different question set")
    library = runpy.run_path(str(WORK))
    return study(library["tokenizer"](tokenizer),library,json.loads(QUESTIONS.read_bytes()),root)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--verify-cpp",type=Path,help="Full checkout at 888664c for a CPU comparison")
    a = p.parse_args()
    print(json.dumps(run(a.tokenizer,a.verify_cpp),sort_keys=True,indent=2,allow_nan=False))

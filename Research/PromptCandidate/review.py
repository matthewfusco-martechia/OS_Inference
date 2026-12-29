"""Secondary, offline rejection checks. All inputs need independent authentication."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

STAGE = "f8d19e7583df06f2f0fe792612eef4f9014bd5f0183e134c68a7f14da0b1289e"
REVIEW = "537cba8c5ad97d0e77322d758504f7eec60e98ff20811d0650a5c96ef96d1225"
DOCS = ("dictionary","logbook")
BASE = ("original","current","off","full","serial","mixed")
WAVES = ("serial","mixed","serial-check","mixed-check")
AUDIT = [(d,a) for d in DOCS for a in ("off","full","stride","serial-check","mixed-check")]
# Reverse both document and arm order in the second pass. Each document
# compares the alternative both before and after each of its controls.
COST = [(d,a) for d in DOCS for a in (BASE if d==DOCS[0] else BASE[::-1])]
COST += [(d,a) for d in DOCS[::-1] for a in (BASE if d==DOCS[1] else BASE[::-1])]


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def wire(data,ordered=False):
    return json.dumps(data,separators=(",",":"),allow_nan=False,sort_keys=ordered).encode()


def digest(data):
    return sha256(data).hexdigest()


def record(mode,csv,nonround):
    """Count semantic work from the four successive 512-row partitions."""
    need(mode in WAVES,"wave arm")
    pair=mode.startswith("mixed")
    audit=mode.endswith("-check")
    calls,tails,slots,last=([0]*i for i in (6,6,7,7))
    rows=blocks=slices=0
    for start in range(0,8191,2048):
        m=min(8191-start,2048)
        for role in (range(7) if not start else (3,5,6)):
            slots[role]+=39
            last[role]+=39*(m<2048)
        if not start:
            continue
        rows+=m*39
        blocks+=39
        for b,lo in enumerate(range(0,m,512)):
            # Mixed grid produces next context and this gate/up. Only
            # the seed has its own attention. Band three has the lone pair.
            size=min(m-lo,512)
            ops=[(1,size),(4,size)]
            if not pair or b==0:
                ops.append((0,size))
            if pair and b<3:
                ops.append((5,min(m-lo-512,512)))
            else:
                ops.extend(((2,size),(3,size)))
            for op,count in ops:
                calls[op]+=39
                tails[op]+=39*(count<512)
            slices+=4*39
    def meter(tap):
        active=not tap or audit
        z=[0]*6
        words=rows*(2*5120+2*17408) if tap and audit else 0
        n=slices if tap and audit else 0
        residual=nonround if tap else 0
        need(type(residual) is int and n<=residual<=words,"FP32 witnesses")
        return dict(blocks=blocks if active else 0,calls=calls if active else z,
                    tails=tails if active else z,bf16=rows*(6*5120+3*17408) if audit else 0,
                    joined=rows*5120 if audit else 0,fp32=words,nonround=residual,slices=n)
    return dict(schema=1,mode=mode,csv=csv,full=slots,full_tails=last,bulk_appends=40*4,
                base_sdpa=39,history=blocks,verified_views=blocks if audit else 0,
                live_words=rows*2*8*128 if audit else 0,reference_blocks=blocks if audit else 0,
                compact=meter(False),observed=meter(True))


def parse(line):
    data=json.loads(line)
    need(type(data) is dict and wire(data)==line,"noncompact or duplicate receipt")
    return data


class Reviewer:
    """Consumes (unaltered stderr bytes, 64 IDs). No model or process access."""
    def __init__(self,repo):
        path=Path(__file__).resolve().with_name("stage.py")
        need(digest(path.read_bytes())==STAGE,"stage drift")
        stage=runpy.run_path(str(path))
        directory=repo/"Research/ReaderBridge"
        stage["check"](directory/"stage.py",stage["BRIDGE"])
        stage["check"](directory/"review.py",REVIEW)
        self.r=runpy.run_path(str(directory/"review.py"))
        self.csv=self.r["S"]["CSV"]

    def decode(self,arm,pair):
        raw,ids=pair
        need(type(raw) is bytes and len(raw)<4096 and raw.endswith(b"\n"),"stream")
        if arm in WAVES:
            tag,sep,raw=raw.partition(b"\n")
            need(sep and tag.startswith(b"M5WAVE8 "),"missing wave receipt")
            receipt=parse(tag[len(b"M5WAVE8 "):])
            observed=receipt.get("observed")
            need(type(observed) is dict,"observer")
            expected=record(arm,self.csv,observed.get("nonround"))
            need(wire(receipt,True)==wire(expected,True),"wrong wave work")
        elif arm!="original":
            prefix=self.r["expected"]("off" if arm=="current" else arm)
            need(raw.startswith(prefix),"control proof")
            raw=raw[len(prefix):]
        need(raw.startswith(b"TIMED_STATE "),"missing timed receipt")
        s=parse(raw[len(b"TIMED_STATE "):-1])
        fixed=dict(self.r["FIXED"],route="ref" if arm=="original" else "m5extended")
        hashes=self.r["HASHES"]
        need(set(s)==set(fixed)|set(hashes)|set(self.r["TIMES"]) and
             all(type(s[k]) is type(v) and s[k]==v for k,v in fixed.items()),"state geometry")
        need(all(type(s[k]) is str and len(s[k])==64 and s[k]!="0"*64 and
                 set(s[k])<=set("0123456789abcdef") for k in hashes) and
             s["active_sha256"]!=s["prompt_after_sha256"],"digests")
        need(type(ids) is list and len(ids)==64 and
             all(type(i) is int and 0<=i<151936 for i in ids) and
             digest(wire(ids))==s["tokens_sha256"],"predictions")
        t=[s[k] for k in self.r["TIMES"]]
        need(all(type(v) is int and 0<v<2**63 for v in t) and
             t[0]<t[1]<=t[2] and t[3:]==sorted(t[3:]) and t[-2]<t[-1] and t[5]<360*10**9,
             "clock domains")
        return s

    def compare(self,current,trial,arm):
        ref=self.decode("current",current)
        target=self.decode(arm,trial)
        need(all(ref[k]==target[k] for k in self.r["HASHES"]) and current[1]==trial[1],"parity")
        if arm in ("off","full","stride","current"):
            self.r["compare"](current,trial,"off" if arm=="current" else arm)
        return target

    def budget(self,anchors,audits,cost):
        """Rejection arithmetic only, on independently admitted successful records.

        A partial or failed parent is ineligible even if these numbers would pass.
        The reference for each document must be its verified TimedState current.
        """
        need(set(anchors)==set(DOCS) and
             len({self.decode("current",anchors[d])["prompt_sha256"] for d in DOCS})==2,
             "two authenticated controls required")
        seen={digest(pair[0]) for pair in anchors.values()}
        totals={}
        for base,actual,schedule in ((0,audits,AUDIT),(len(AUDIT),cost,COST)):
            need(type(actual) is list and [(d,a) for _,d,a,_ in actual]==schedule,
                 "order or missing attempts")
            for slot,(index,d,a,pair) in enumerate(actual,base):
                need(type(index) is int and index==slot,"registered slot")
                s=self.compare(anchors[d],pair,a)
                stamp=digest(pair[0])
                need(stamp not in seen,"duplicate observation")
                seen.add(stamp)
                if schedule is COST:
                    totals.setdefault(d,{}).setdefault(a,[]).append(s["first_ns"])
        # Reindex by physical arm order, not attempt number within document.
        by_order=[{a:sum(totals[d][a][i^j] for j,d in enumerate(DOCS)) for a in BASE}
                  for i in range(2)]
        by_doc={d:{a:sum(totals[d][a]) for a in BASE} for d in DOCS}
        total={a:sum(b[a] for b in by_order) for a in BASE}
        def condition(t):
            m=t["mixed"]
            return m*100<=97*t["current"] and m<min(t[a] for a in ("full","off","serial"))
        return dict(prepared_ns=total,by_order=by_order,by_doc=by_doc,
                    cost_conditions=all(map(condition,by_order)) and
                    all(t["mixed"]<=t["current"] for t in by_doc.values()),
                    saved_vs_original_pct=round(100*(1-total["mixed"]/total["original"]),4),
                    audit_observations=len(audits),cost_observations=len(cost),
                    release=False,dispatch=False,timing_authority=False)

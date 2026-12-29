"""Geometry-only replay. Never issues a credential or optimizer decision."""
from pathlib import Path
import json
import runpy

r = runpy.run_path(str(Path(__file__).resolve().with_name("render.py")))
need = r["require"]
PAGE, MIB, U64 = 16384, 1 << 20, (1 << 64)-1
LIMIT = 2560 * MIB
W = (64,8,8,64,4,4)
EVIDENCE = {
    "rk-32704-01/summary.json":"a21be340871cae57989108776c706d1b16ef84f3ad4b59297129c540d6808b47",
    "rk-32704-02/summary.json":"fd755c0b2d2cc04b9d23d0aebd66e6ff96debc224a1f4458547b8adf81f6cd34"
}


def extents(pitch,i):
    need(type(pitch) is int and pitch in (16448,16896,16384,2560) and
         type(i) is int and 0 <= i < 240, "plane")
    stride = pitch * W[i%6]
    raw = 8 * stride
    wrap = ((raw+PAGE-1)//PAGE)*PAGE
    return stride,raw,wrap,wrap+(0 if pitch==16384 else PAGE)


def bank(pitch):
    return sum(extents(pitch,i)[3] for i in range(240))


def peak(a,b,extra=0):
    need(a in (16448,16896) and b in (16448,16896) and
         type(extra) is int and 0 <= extra <= U64, "request")
    mapping, first, second, chat = map(bank,(16384,a,b,2560))
    # Charge both paused work and a full future ticket at the nested boundary.
    # Replacement is a deliberate refusal, excluded from the accepted peak.
    total = mapping + first + second + chat*2 + extra
    need(total <= U64, "sum overflow")
    return dict(restore=mapping+chat+extra,a=mapping+first+chat+extra,
                nested=mapping+first+2*chat+extra,b=total,
                room=LIMIT-total,within_kv_only=total<=LIMIT)


def report():
    r["pins"](r["ROOT"],r["SUPPORT"])
    new = r["render"](candidate=True)
    reviewed = runpy.run_path(str(r["ROOT"]/(r["EA"]+"estimate.py")))
    results={}
    for a in (16448,16896):
        for b in (16448,16896):
            p = peak(a,b)
            need(p['b']==reviewed['bounds'](a,b)['total'],"reviewed owner mismatch")
            results[f"{a}/{b}"] = p
    docs=r["pins"](r["ROOT"]/"Review/docs/prefill/project-cycle2/evidence",EVIDENCE)
    stopped={}
    for name,text in docs.items():
        d=json.loads(text)
        need(d['fresh_only'] is True and d['quality_prerequisite'] is False and
             d['complete'] is False and d['restoration_tested'] is False and
             d['live_admission'] is False and d['terminal']['reason']=='busy', "unexpected RK status")
        stopped[name.split("/")[0]]=dict(verified=d['terminal']['verified'],
              reason=d['terminal']['reason'],forced_ids=d['forced_ids'],pending=d['quality']['pending'])
    copy=sum(extents(16448,i)[2] for i in range(6))
    # One potential packed-key concatenation before dequantization. No allocator
    # observation, no assertion that all temporaries coexist, no KV double count.
    k=[(32704*8*w+PAGE-1)//PAGE*PAGE for w in W[:3]]
    return dict(source=r["inventory"](new),fresh=stopped,bytes=results,
                active_once=(16352 + 2*16415 + 2303)*48640,
                replace_a=peak(16448,16448,bank(16448))['b'],
                one_more_packed_layer=copy,layer_copy_margin=peak(16448,16448,copy)['room'],
                last_key_concat_pages_bytes=sum(k),scratch_upper_bound=None,
                live=False,archive_qualified=False,performance_credit=False)


if __name__ == "__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))

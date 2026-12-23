"""Regression fixtures use small recorded examples. Never run the model here."""
import copy
import json
from pathlib import Path
import runpy

src = Path(__file__).parent
compare = runpy.run_path(str(src / "summarize.py"))["compare"]
night = src.parent.parent / "results/night1"
old = json.loads((night/"trials.json").read_text())
plan = json.loads((night/"plan.json").read_text())
def trial(mode,phase):
    r = next(i.copy() for i in old if i["phase"]==phase and i["n"]==8192 and i["mode"]==mode)
    r.update(samples=60,build=mode)
    return r
a, b, c = trial("original","holdout"), trial("grouped","holdout"), trial("grouped","audit")
def eligible(rows):
    return next(x for x in compare(rows,old,plan)["summary"] if x["phase"]=="holdout")["eligible"]
assert eligible([a,b,c])
assert not eligible([a,b])
assert not eligible([a,b,dict(c,cache_sha256="0"*64)])
assert not eligible([a,dict(b,answer="changed"),c])
assert compare([b,c],old,plan)["unpaired"] == [b["id"]]
compiled={k:"e"*64 for k in ("attention.h","attention.inc","gemm.h")}
fresh=dict(b,prefill="attn",metal_sha256=compiled)
audit=dict(c,prefill="attn",metal_sha256=compiled)
assert eligible([a,fresh,audit])
try:
    eligible([a,fresh,dict(audit,metal_sha256=dict(compiled,**{"attention.inc":"f"*64}))])
except ValueError as exc:
    assert "Metal source" in str(exc)
else:
    raise ValueError("Mismatched shaders accepted")
for change in [dict(prompt_sha256="changed"),dict(token_ids=b["token_ids"][:-1]),
               dict(swapouts_pages=1),dict(reused_tokens=512),dict(tokens_sha256="bad")]:
    try:
        eligible([a,dict(b,**change),c])
    except ValueError:
        continue
    raise ValueError(str(change.keys()))
print("Positive, incomplete, wrong-answer, changed shader, modified cache, token, prompt, reuse and swap checks passed.")

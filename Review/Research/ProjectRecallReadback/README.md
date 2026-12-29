# K16 answer and cache readback

Use this after the [primary replay](../ProjectRecallTrial/README.md). The public dependencies include order-01, k32-02, choice-01 and the frozen Python helpers. The readback needs neither weights nor tokenizer. It does not authorize a launch.

```sh
python3 -I -B -S Research/ProjectRecallReadback/test_check.py -v
```

```python
from pathlib import Path
import json, runpy

api = runpy.run_path("Research/ProjectRecallReadback/check.py")
plan = json.loads((Path(data) / "plan.json").read_bytes())
counts = api["planes"](data, plan, doc, pin, evidence, stopped)
html = api["view"](name, doc, link, table)
```

Here `data` is the sealed redacted directory, `doc` is its authenticated replay report, and the caller supplies both external checksums and the terminal failure flag. `validate(plan, doc, pin, evidence, stopped)` returns the same counts from the report alone. Prefer `planes` for the catalog. It also checks the evidence inventory, attempt chain, observed IDs, callback sequence, operand samples, all recorded plane lists and their roots, canonical K32 shadow, and the pinned verifier’s command and failure checks. A summary cannot reconstruct absent hashes, partition counts or changed layer-zero values. The hashes attest recorded observations. Raw KV contents cannot be regenerated from them.

The independent decoder accepts decimal IDs 15–24 and spaces before the first ordinary stop. The six-digit filter gives **8/8 official and 0/8 literal slots** when a stray one-digit number precedes an otherwise perfect list. The exact, format and length gates reject that synthetic example. Unknown visible tokens receive no independent slot or strict credit. An exact-looking answer ending at the cap, a changed stop, a malformed prefix or a post-stop change in a control cannot qualify.

Differences split into three disjoint intervals through the earlier stop inclusive, then through the later stop inclusive, then the forced tail after both. A cap leaves no common forced tail. Counts use zero-based indices. The three orders repeat one logbook. The separate dictionary can veto an otherwise passing series. Only the logbook has earlier K32 active-state roots. The report preserves the first failure and excludes any unattempted suffix from measured totals.

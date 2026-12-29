# Session report adapters

[check.py](check.py) calls the original supervisors in-process. It contains no launch
action or catalog lookup. Accept only externally pinned, sanitized exports. Resolve
every parent by its exact kind and both hashes in a trusted inventory, refusing
missing, ambiguous or stopped parents. Never look up a folder specified by a trial.

~~~python
from pathlib import Path
import json
import runpy

api = runpy.run_path("Research/ProjectSessionPanels/check.py")
api["inventory"](kind, [p.name for p in folder.iterdir()])
plan = json.loads((folder / "plan.json").read_bytes())
required = api["requirements"](kind, plan)
# prior returns (data_directory, plan_digest, evidence_digest)
parents = {k: prior(bank, p, e, (role,)) for k, (role, p, e) in required.items()}
doc = api["replay"](kind, folder, pin, evidence, parents, tokenizer, stopped)
status = api["validate"](kind, doc, pin, evidence, stopped)
panel_html = api["view"](kind, name, doc, link, table)
~~~

Use absolute directories and the coordinator's registered tokenizer for real replay.
The returned report keeps the original fields and adds `session` containing the
registration, file digests, evidence digest and stop flag. This is the catalog's
derived report. Leave any original data/verified.json intact. The original
supervisors still perform the full raw receipt and dependency replays.
`validate` checks the derived report for rendering and cannot establish the
provenance of a supplied summary alone. Retain the catalog's own report digest.

| Kind | Required parent roles and kinds | Evidence |
|---|---|---|
| live-budget | timed → timed-state, footprint → launch-footprint, natural → natural-state | Digest of the canonical filename-to-digest map |
| long-handoff | short → sustained-chat, g64 → warm, parent → shared-k32, receiver → receiver, control and screen → warm-keys | SHA-256 of registry.json |
| long-handoff with sustained G64 | Same roles plus sustained_g64 → sustained-long | Same seal as above |

The short and G64 warm archives are already pinned by the handoff supervisor.
Their external copies must match the original public directories byte for byte.
The G64 sustained link is mandatory whenever recorded in the registration.

## Import and score constraints

* **live-budget** uses plan.json and contiguous 00 through 03 triplets of
  .started, .json and .outer. All three suffixes contain JSON. A final
  nonzero wrapper receipt with a documented missing result may stand alone
  or with its marker. An attempted slot lacking its wrapper receipt, a
  clean unfinished prefix or a post-failure continuation cannot be imported.
  Use stopped=true only for a confirmed first failure. Both known wrong
  32K stops remain wrong even if all four observations verify. A rejected
  candidate cannot take credit for the original arm. Status is
  `veto`, `stopped` or `not_bounded`. No authorization follows.
* **long-handoff** requires exactly plan.json, registry.json, verified.json
  and 00.json through 02.json. Use stopped=false. A sealed final hold is
  distinct from a missing process. A passing functional screen counts 19
  correct tasks in 20 attempts, including one deliberately cancelled attempt
  with no success credit. The G64 comparison keeps its four wrong A answers
  separate. Four loaded windows do not establish p95.

Pass the full list of bare names to `inventory` before collapsing names into
a set. It rejects duplicates and any additional files. The catalog remains
responsible for its usual path, payload and source integrity checks. Return
the adapter report directly from replay so a second generic CLI replay
cannot omit dependencies or treat a wrapper failure as a completed study.

## Portable tests

~~~sh
python3 -I -B -S Research/ProjectSessionPanels/test_check.py -v
~~~

Tests use synthetic telemetry and clocks, pinned public controls, and a
digit-only decoder. The K32 reverse ancestor uses the same stand-in as
ProjectLongHandoff's CPU tests. The linked cancellation control, 16-job
warm verification, handoff and optional sustained G64 comparison are replayed
over disposable records. The live-budget examples use synthetic parent
records and the original verifier. No hardware, model or active captures
are needed. Passing these tests establishes the software checks only.

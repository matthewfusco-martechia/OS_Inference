# 32K transfer stopped during the controls

**No transfer score.** One original control completed on the M5 Pro. The shadow control stopped at the load check. Keep the original and shadow attempts in the record and leave all 19 later positions unrun. The first failure record identifies load and collection phase only. It cannot establish whether CPU, GPU or another concurrent workload caused the refusal.

## What the study was testing

The [earlier fit trial](../../Review/docs/prefill/project-cycle2/evidence/fit-trial-01/verified.json) motivated a test of whether fitting four-bit cache coefficients could improve six more previously scored requests. Each triplet uses 32,704 inputs and 64 forced predictions on a single Qwen3-14B build with key groups of 32 and value groups of 64. The first path disables fitting, the shadow path computes the fit but retains the original cache, and the fitted path applies it.

The initial reordered control has no weight in the transfer score. All three paths must match their own earlier controls. Later triplets require the original and shadow results to match each other exactly, including active state. Keep prior correct answers, independently score the fitted answers and stop at the first failed requirement. The six subsequent inputs cover both agents, a baseline, a long chat, a dictionary and a second logbook. The reserved confirmation set stays closed.

## Result and decision

| Position | Observed outcome |
|---|---|
| 00, original | Zero reuse. All 64 IDs and the complete active-state record matched the [reference](../../Review/docs/prefill/project-cycle2/evidence/fit-trial-01/data/00.result.json). |
| 01, shadow | Load refusal. No prediction stream or score. |
| 02–20 | Unrun, including the first fitted control and all six transfer questions. |

The sealed receipt replayed as a resource hold even though the outer recorder exited successfully. There is no measured change to accuracy, latency or memory. Keep the natural completion and follow-up studies blocked. In a separately registered experiment, preserve both load readings and the triggering condition without weakening admission. Do not reuse either consumed position.

Run `python3 -I -B -S Research/FitTransferHold/test_hold.py` from this branch. The [aggregate evidence](summary.json) hashes the original prediction list and active-state object as sorted, compact JSON without a trailing newline. Tests check the public control, failure index, full schedule accounting and zero scoring contribution. The local device receipts remain private.

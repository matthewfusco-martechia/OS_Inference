# Independent fresh Qwen controls

The archived [comparison plan](../PrefixComparison/plan.py) at `0f6822b`
has three gaps. A fresh reader with no donor can collect those controls
independently of the paired chat worker. That hypothesis still needs a
physical test. The two existing failed 32K controls for the earlier edit
and agent A remain failed and outside this study.

| Prepared IDs | Case | Project | Read rows | Expected allocated KV bytes |
|---:|---|---|---:|---:|
| 8,192 | edit_before | Orchard | 8,192 | 401,080,320 |
| 8,192 | foreign_scope | Willow | 8,192 | 401,080,320 |
| 32,704 | foreign_scope | Willow | 32,704 | 1,509,949,440 |

Each Willow prompt has the exact digest of the corresponding Orchard
baseline. Checking only the prompt would miss a substitution of the owner.
The reviewer also checks the expected arm, account and project scope,
checkpoint and execution binding. The edit has 4,095 common rows with the
donor. Even the first complete chunk must be read again in this control.

## Offline result

From this directory run `python3 -I -B -S -m unittest discover -s . -v`.
The tests compare the archived inventory and frozen inputs with the Swift
source and exercise the reviewer with invented predictions and a stand-in
decoder. The same-prompt Orchard substitution fails the owner check. The
tests keep wrong answers, foreign values and truncation out of the correct
set. A missing audit, malformed record or inconsistent clock is invalid.
The [original scorer](../../scripts/project/verify.py) remains unchanged.

**Hold all three measurements.** No Swift build, device run, model,
physical memory sample, latency comparison or new correct answer was
obtained. The byte values above are capacity calculations for 64 output
slots, rounded up to 512 rows at 46,080 bytes per row. They exclude the
separate chat reserve, weights, workspace and other process costs.

## Physical prerequisites

- Keep the [legacy worker](../PrefixWorker/README.md) held. This source
  template has no entry point or installed owner. It runs no paired chat
  and cannot prove cross-request isolation. Leave the standard reader,
  fallback and existing startup safeguards in place.
- After the standard fresh and empty-archive checks pass, require an
  independently reviewed build, frozen Qwen3-14B 4-bit checkpoint and
  tokenizer, and an authenticated single-use owner for each process. Check
  the complete immutable input before submission. Bind consumption, private
  descriptors and withdrawal to the registered arm. Use one exclusive device
  queue with the existing power, load, wired memory, no-swap, timeout and
  process checks. Retain failures and incomplete attempts.
- Record lifetime memory, setup and cleanup separately. Include all 64
  possible output positions in capacity. The first visible text must fall
  within the independently decoded prediction interval. The inclusive stop
  precedes the synchronous return and the separate branch audit. Retain
  raw predictions and active cache evidence privately with the owner.
- Require complete correct output through a single final stop, zero grant
  and reuse, matching committed state, clean retirement and independently
  checked process exits. Serialize withdrawal against the final decision.
  The offline reviewer cannot authorize or publish a result. Subsequent
  comparisons must independently match the entire prediction sequence
  and active cache against the retained reference. Keep cache-hit results
  separate from fresh first-token timing.

## Review of failed observations

A synthetic wrong answer exposed a timing gap at revision `21e96d2`.
The callback had already stopped at tick 50. The reviewer accepted a
first-visible report at 51 without flagging the contradiction. It still
rejected the answer for quality. The observer also discarded nine usage
fields after checking them in Swift, limiting independent review.

The revised template retains the reader's actual chunk width, generated
count, selected prefix length, active byte count, shared rows and bytes,
private rows, agent-private bytes and total private bytes. Require each
value from the original record. Never fill an older record from expected
values. The Python reviewer recomputes them for a single empty reader.

For every answer the reviewer checks that the callback ends at the first
stop or exhausts the full limit, and locates the first visible prediction
using decoded prefixes. Preserve failed results with both consistency
flags. An inconsistent result cannot supply a service timing. An otherwise
correct answer with contradictory visibility is rejected. The tests cover
wrong answers, empty visible text, truncation, stop at position 64, missing
fields and accounting drift. These checks use synthetic observations.
Physical references and independent tokenizer verification remain pending.

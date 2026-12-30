# Automatic selection of authorized checkpoints

**Offline only.** Run `python3 -I -B -S test_policy.py` and `python3 -I -B -S test_reader.py` here. Ten checks pass.
The first run exposed a charge lookup on empty dictionary values. Summing
the checkpoint keys fixes that failure. The reserve and one-byte refusal
checks now exercise the corrected total.

The hypothesis is that exact matching over multiple public checkpoints
can spare unchanged chunks after an edit while retaining the final input
for evaluation. For each synthetic shape the same prompt with permission
set to zero serves as the no-reuse control. Counts are planned rows.

| Input | Control | Unchanged | Edit at last authorized token |
|---|---:|---:|---:|
| 8,192 | 0 | 6,144 | 4,096 |
| 32,704 | 0 | 30,660 | 28,616 |

The small fixture checks 182 edit and grant combinations. Only full
chunks before the first mismatch qualify. The host must authenticate
the grant, scope, generation and checkpoint metadata independently.
Writer identity must cover precision, arithmetic, layout and build.
Digests check synthetic bytes against trusted metadata. The pool retains immutable bytes. It does not map device KV or issue credentials.

The serialized owner reserves the full private bound even on hits.
It evicts idle entries least recently used first, with no partial eviction
on a deficit. Revocation blocks new grants immediately. A cancelled
reader stays charged until the host confirms quiescence and calls
`retire`. No private tail becomes public. Real backing release, transient
restore costs and process memory still require independent observation.

**Hold device promotion.** Replay of both published combined screens
compares finish times for switches 11 versus 10 using integer arithmetic.
One of eight groups per length exceeds the 10% limit. Retain 8K index
24 (+33.44%) and 32K index 15 (+17.84%). Agent A also failed the
original exact score in every loaded 32K case. Faster chat cannot
compensate for either failure.

Next, require correct unassisted background controls and repeat both
orders of the failing arrivals under the existing exclusive queue.
Compare no reuse, eligible hits and edits separately with exact predictions,
active state and natural answers. Require cancellation and isolation,
both chat p95 clocks versus matched idle, background finish within 10%,
reservation accounting and process peaks including startup. No timing,
capacity, fresh-read or release credit follows from this prototype.

## Byte-backed CPU follow-up

The synthetic reader now consumes restored immutable key and value pairs
through a bounded view and reserves only the remaining private rows.
Each pair occupies eight bytes. The reader computes scalar linear attention
over every active row. A separate calculation uses sums of keys, values
and products to check all eight predictions. The final prediction remains
outside the active cache.

Eight cases passed across the two lengths, covering no edit and edits at
zero, the final authorized position and the first private position.
Every tested prediction and active digest matched fresh execution.
Projection positions started at the expected boundary in every case.
Unchanged private reservations fell from 65,592 to 16,440 bytes and
from 261,688 to 16,408 bytes. The donor still occupies 49,152 or 245,280
bytes. These are logical synthetic KV reservations, excluding test input,
external archive ownership, Python objects and temporaries.

Two readers fit exactly in 224 usable bytes in the small cancellation
fixture. The nested request finished with a distinct private answer.
Cancelling after four predictions retained the 96-byte donor and retry
matched fresh execution. Revocation drained it. Invalid restores failed
closed and an independent fresh request reproduced the control.
The gate rejects identical wrong predictions, missing time, cancellation
and a synthetic 11% delay. It accepts exactly 10% given correct predictions
and equal active digests. Historical failures remain open. The fixed
eight-step fixture cannot assess natural stop, MLX fallback or Qwen quality.

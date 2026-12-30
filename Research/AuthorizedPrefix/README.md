# Automatic selection of authorized checkpoints

**Offline only.** Run `python3 -I -B -S test_policy.py` here. Six checks pass.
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
Digests check synthetic bytes against trusted metadata. The policy
retains metadata only. It does not map KV or issue credentials.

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

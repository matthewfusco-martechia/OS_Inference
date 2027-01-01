# Synthetic attention audit replay

This study reproduces two Swift source buffers and checks one fabricated
123-event transcript. It uses the unchanged [AttentionRelay](../AttentionRelay/README.md)
generator, the [public bridge](../../Review/scripts/first_read/M5AttentionNext.swift)
and a [local socket helper](Channel.swift.in). All checks run offline.

## Why measure this separately

In the [earlier 32K profile](../../Review/Research/ProjectAttentionBudget/README.md),
resident attention occupied 15.633 to 15.981 seconds of a 44.965 second request,
depending on overlap. The proposed change lets one group calculate the next
scores while another updates the output from the previous scores. The groups
would exchange 7.515 TB of data on chip and synchronize 408 million times
across a full prompt. Those are logical counts. The effect on elapsed time
is unknown.

**Hold the existing reader.** First require an untimed physical audit
of 15 long shapes, three short fallbacks and the corresponding conversion
results. Each long trace samples the final tile of one head. The tests
below cannot vouch for the other tiles. A separate timing comparison would
need at least 10% lower summed shape medians, lower totals in both orders
and no increase in maximum memory growth for any shape. Only matched fresh
requests could then establish first-token performance.

## Reproduce

From the repository root with Python 3.11 or later, run

```sh
python3 -I -B -S Research/RelayAudit/test_source.py Research -v
```

Ten tests verify exact generation and reversal, the startup and completion
barriers, physical strides and all 18 synthetic geometries. They reject
each of the 123 single-event omissions, reordered or duplicated events,
altered input and reference identities, changed output comparisons, trace
errors, excess memory fields and attempts to include timing. Even identical
changes to both copies of a fixture fingerprint fail.

[compose.py](compose.py) takes the public Research directory explicitly.
`portable(research)` returns the two in-memory files and the operator digest.
`recover(research, files)` recovers both original Swift buffers exactly.
`replay(research, raw, pin)` checks the original parser with the new source
identities, then requires the single [synthetic fixture](../AttentionRelay/test_panel.py)
with its updated operator digest. The hashes in the fixture represent
labels. No captured tensors or measurements enter the study.

| Reproduced item | SHA-256 |
|---|---|
| M5Relay.swift | `850f12658b2aef9ab4fb7f65bc039d27e7278f6e02262a4283400476f65a4b3f` |
| RelayBench.swift | `ea05d656e41a6bb89a8db25953b35bf2fc0402b3749535e3fc31dbc12140ee02` |
| Operator identity | `f7b37274a5a5e831639b1f53a3b71d9c721d887362736e10f03078ed4dd32379` |

## Limits

The audit removes the timing loop. Its [layout checks](Layout.swift.in)
force evaluation and the [entry point](Main.swift.in) waits for admission
before application GPU calls. The Metal header is absent. Only its
previously published digest contributes to the operator identity. This
replay cannot establish compilation, hardware behavior, peak memory,
numerical parity or speed. It authorizes no execution or routing change.

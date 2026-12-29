# Which part of an older cache changed the answer?

[Three K32/V64 requests](../../docs/prefill/project-cycle2/evidence/older-01/verified.json) used the same previously scored 32,704-token logbook and sham field order. The model answered freely. A reference and a control retaining an unused BF16 copy matched for all 64 IDs, stop and active cache. The treatment read the original BF16 key for 32,640 older prompt positions at six predeclared layers during generation. Other rows kept the standard representation.

| Measured quantity | Reference | Unused copy | Read BF16 keys |
| --- | ---: | ---: | ---: |
| Correct positions | 6/8 | 6/8 | 6/8 |
| First stop, zero-based | 48 | 48 | 48 |
| ID differences before or at the first stop | 0 | 0 | 0 |
| ID differences beyond the stop | 0 | 0 | 1 |
| Changed active planes at the common 42-ID cut | — | 0/240 | 216/240 |
| Peak process sample, GiB | 10.788 | 11.154 | 11.155 |
| Swap-outs | 0 | 0 | 0 |

The only different ID was at position 62 of the forced 64-ID trace. The model still returned Elm in Birch’s place, then stopped. A changed internal state did not restore either position. These six layers cannot establish the behavior of every cache strategy. The intervention was a research probe with extra mappings and instrumentation. Exclude these runs from the fresh-read timing target.

## Independent value-only test

The [value trial](../ProjectOlderValues/README.md) may start only from a valid scored key failure. This check reconstructs the exact successor registration from its predecessor, including the original orders, checkpoint, executable inventory, selected layers, first differing ID and witnesses. It rejects reuse of the key executable or the key sidecar as value evidence. Each new control must match the original key control’s active state. Any interrupted attempt stays visible.

Use `python3 -I -B -S Research/ProjectOlderCheck/test_review.py -v` from the review root for model-free tests. In the full catalog run, the original collector authenticates the raw inputs and scores. The readback checks the parent relationship, plan, report, stop boundary and witness identities. It cannot establish output equivalence on unseen work or make this path eligible for release.

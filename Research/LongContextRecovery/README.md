# Four layers of exact BF16 values at 32K

**Decision — disabled.** The component layout passes CPU checks. Accuracy, physical peak and latency are unknown. There is no runnable model command, build step, registration, or change to the application and its fallback. The archived source subset suffices to reconstruct four components in memory. A complete host and independent validation remain prerequisites for a physical test.

## Testable hypothesis

For fresh 32,704-ID reads on the 14B YaRN profile, retain the projected BF16 values in the primary cache for layers **5, 15, 25 and 35**, counting from zero. Take the higher middle index in each block of ten layers. This choice fixes coverage and cost before any trial. It uses no question, row, token or predicted answer to select precision.

Each selected layer keeps all values from its first prompt chunk through its last decode row. Both the MLX prompt pass and Metal decoder read that representation. The other 36 layers keep affine4 V64. All 40 use the existing K32 pack formula. Retaining values may preserve small contributions lost in quantization. In an example V64 group with extrema 0 and 15, a BF16 quarter rounds away. A synthetic round trip preserves the quarter. This establishes a possible source of loss only. Changes in earlier attention also affect later activations and keys.

[FieldStability](../../Review/Research/ProjectFieldStability/README.md) reports that G32 and K32 each scored 47/48 on the core, yet G32 lost strict completion on two project questions. The [digit observer](../../Review/docs/prefill/project-cycle2/evidence/digit-01/verified.json) records a Birch minus Cedar score of +5.25 for K32/V64 and −4 for K32/V32 at index 43 on a common prefix. The subsequent stop decisions have different histories. [K-only](../../Review/docs/prefill/project-cycle2/evidence/hsk-01/verified.json) and [joint](../../Review/docs/prefill/project-cycle2/evidence/lh-01/verified.json) BF16 earlier-chunk histories each dropped the second dictionary to 6/8. These results justify a no-loss check. They cannot identify effective layers or predict a gain.

## Ceiling on reviewed evidence

| K32/V64 answers | Correct positions | Strict and stopped |
|---|---:|---:|
| Core | 47/48 | 7/8 |
| Three orders of one logbook | 21/24 | 1/3 |
| Distinct questions after merging the repeated original | 61/64 | 8/10 |

The [first errors](../../Review/docs/prefill/project-cycle2/evidence/choice-01/verified.json) follow correct histories. Original stops at index 48 instead of continuing, with a raw deficit of 3.375. Sham takes a wrong digit at 42 with a deficit of 4.5. Exchange is exact. The maximum remaining gain here is **three positions and two complete answers**. A result on this one reordered document cannot establish generalization. The intervention makes no change to the prompt, greedy decoder, stopping criterion or scorer.

## Capacity and work

| Charge at a 33,792-row pitch | K32/V64 | Four BF16 V layers |
|---|---:|---:|
| Bytes per row | 48,640 | 54,528 |
| Primary KV in MiB | 1,567.5 | 1,757.25 |
| Future 2,560-row private chat reserve in MiB | 118.75 | 133.125 |
| Modeled workspace in MiB | 342.375 | 437.25 |
| Total in MiB | 2,028.625 | 2,327.625 |
| Remaining within 2,560 MiB | 531.375 | 232.375 |

Workspace charges two full dense K/V pairs and two updates of the largest layer at full pitch. The mixed total is 2,440,691,712 bytes. All allocations use whole 16 KiB pages. The 240 logical descriptors hold 232 disjoint planes and eight empty coefficient slots. Selected layers store a single BF16 V plane. Eight selected layers would leave just 28.25 MiB under these assumptions. Nine would exceed the cap. Only the four-layer mask is proposed. The reserve covers 2,048 input and 256 output rows rounded up to 512-row pages. This reader rejects shared or warm sessions.

The largest K32 sample in the paired public studies was 11,582,948,288 bytes. Adding 189.75 MiB of persistent storage alone leaves 1,102,986,304 bytes to the separate **12 GiB process ceiling**. Temporary lifetimes, allocator retention, layout copies and observation overhead need measurement. A single logical sweep per decode row adds 12,143,222,784 bytes over 63 steps, counting each K/V head once. Hardware traffic and time are unknown.

## Reproduce offline from the Intelligence root

~~~sh
D=Research/LongContextRecovery
python3 -I -B -S "$D/test_recovery.py" -v
python3 -I -B -S "$D/review.py"
python3 -I -B -S "$D/components.py" | shasum -a 256
~~~

The component receipt including its newline hashes to `700898e27dc67ae58b5781186b51e81c687d7f7ac46ac335d9b3769a71edb2b2`. `components.render()` returns the reader, engine, dispatcher and shader as bytes from pinned reviewed sources. `layout.py` checks capacity, addresses and BF16 storage. `review.py` authenticates published summaries and plan hashes, prints only aggregates and keeps absent measurements null. No prompts, weights or tokenizer are needed.

## Conditions before any separately authorized test

1. Verify the complete host, source and build receipts independently. Enforce the same checkpoint, registered public input hashes, serial queue, power, memory, sampling and no-swap gates as the controls. Reject missing measurements, mixed modes, silent fallback, reused sessions, over-budget allocation or a process peak at or above 12 GiB. Include all overlapping allocations. Keep failed launches.
2. Require a fresh same-binary `k32` control before each `k32-vbf4` request. Reproduce its 64 IDs including forced tails and same-profile active planes at prompt and decode end against independent controls. Require typed snapshots of 32,704 and 32,767 active rows, excluding padding. Verify unchanged prompt planes before layer 5 and K at layer 5. Compare selected V bits with the pre-pack BF16 inputs, including native writes, and prove real operand reads. Require 68 selected-layer prompt writes including final singletons and 252 selected decode appends and reads. Preserve the prompt prefix after decode. CPU tests alone cannot certify dispatch or compiler behavior.
3. First check the scored project baseline and second dictionary, then original, sham and exchange. The historical `held_out_dictionary` label here identifies a previously measured job. Stop at the first evidence error, regression or incomplete recovery. Preserve all 48 correct original prefix IDs and 42 correct sham prefix IDs. Require exact ordered answers with stop 151645 at index 55 for eight fields or 27 for four. Use the frozen official scorer plus `review.answer()` as an additional veto. Never credit output after stop. Retain the original failures.
4. Only after separate review, protect the other five already scored controls in `review.REST`. No searches over masks, retries, new inputs, protected evaluations or release qualification follow from this check. Timing claims would require their own paired measurements.

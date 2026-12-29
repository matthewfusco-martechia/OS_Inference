# Does retaining more precision recover the last field?

On the **original order** of one logbook, the full BF16 cache recovered Elm at the end of the answer. On a second, previously scored dictionary, BF16 lost Maple and Elm. K32/V64 and BF16 each answered seven of the eight questions exactly. Substituting one profile for the other would exchange failures.

| Cache | Correct positions | Exact answers | Exact with stop | Reached stop | Largest sample |
| --- | ---: | ---: | ---: | ---: | ---: |
| G64 | 28/48 | 4/8 | 4/8 | 7/8 | 10.75 GiB |
| K32/V64 | 47/48 | 7/8 | 7/8 | 8/8 | 10.79 GiB |
| BF16 | 46/48 | 7/8 | 7/8 | 8/8 | 14.24 GiB |

The [earlier precision comparison](../../docs/prefill/project-cycle/evidence/precision/verified.json) and [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json) used identical prompt hashes, checkpoint inputs and all 512 G64 predictions. G64 in the table refers to the earlier comparison. Four requests share a synthetic project. The four station questions include two previously **answered** questions called `held_out_*` in the old registry. All eight requests are development evidence. No new confirmation input is read.

**What differs.** K32 and BF16 had identical IDs through the first stop on six requests and all 64 IDs on three. At zero-based index 48 in the logbook, K32 stopped and BF16 continued. The second dictionary differed from index 0. A policy that always reproduced BF16 predictions could not preserve all K32 successes. No BF16 input here pairs with the reordered questions. These are separate binaries and runs, with no common active-state digest or timing comparison.

**Natural stopping.** Each full-document run forced 64 predictions. The grader uses only the prefix before the first stop, keeps the original whole-six-digit positional extraction, and separately requires exact ordered text and a stop for completion credit. It recognizes the observed digit and space IDs, treating the two labelled G64 outputs as containing non-answer text. The [G64 smoke](../../docs/prefill/project-cycle2/evidence/c-smoke-32704-01/verified.json) and [shared K32](../../docs/prefill/project-cycle2/evidence/sharedk32-32704-01/verified.json) fresh controls also have actual natural runs. All six matched their own forced stream through the stop. Inclusive counts for A, B and private chat were 21, 28, 7 for G64 and 28, 28, 7 for K32. G64 A remained incorrect. The 160-ID chat is separate from the 32,704-ID project chat. No independent natural logbook run is inferred.

## Bounded next test

The previous layer-major reader still expanded quantized earlier chunks. A separate diagnostic could process the 16 prompt chunks layer by layer and keep that layer’s original BF16 keys and values available for its later chunks. Keep K32/V64 writes, the final singleton query and ordinary decode unchanged. This changes how the model reads earlier chunks. It does **not** reproduce the full BF16 path.

At 32,703 rows one hidden array costs 319.37 MiB and one layer’s BF16 K/V costs 127.75 MiB. The existing standalone K32 cache is 1,567.5 MiB. These are logical sizes. Retaining all queries adds another 319.37 MiB, and pending outputs, views, graph lifetimes and allocator pools can increase the peak. Stream queries in bounded groups, verify release at each layer and measure high-water and resident counters. The earlier 10.79 GiB sample gives no guarantee of staying below 12 GiB. Do not assume a cache from this prefill policy is reusable by the old reader.

First reproduce the original K32 route and a layer-major control using rounded history. Require all 64 IDs and canonical prefill and final cache digests to match on each input before comparing a changed arm. Prove direct BF16 reads on past rows with unchanged causal limits. Protect the already answered second dictionary first, then require recovery on the sham and original logbook and retention on exchange. Stop on the first safety failure, unexplained drift, lost field, lost exact answer or failed recovery. Keep every spent attempt. Even success would require separate no-loss checks on the other seen cases and timing review. This is a proposal only.

## Offline replay

From the review root, with Python 3.10 or later and the published folders linked above plus `docs/prefill/project-verification/manifest.json`, run

```sh
python3 -I -B -S Research/ProjectPrecisionCrossover/review.py
python3 -I -B -S Research/ProjectPrecisionCrossover/test_review.py -v
```

For integration call `runpy.run_path("Research/ProjectPrecisionCrossover/review.py")["review"]()`. An optional first argument supplies the `docs/prefill` root. The reader pins the published study indexes, selected records and reports. It checks the fresh controls only, leaving other service cases to their primary replays. The JSON omits prompts, answer text and prediction streams. No model, tokenizer package or accelerator is required.

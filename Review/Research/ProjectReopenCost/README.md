# When does saving a project recover its cost?

**For the v9 synthetic 8K midpoint edit, the second return clears the measured cost by only 34 ms through visible text, or 29 ms through process exit.** Another 58 ms write after the first return would erase both margins. For this scenario, assume at least three returns if each change needs a paid write. The experiment never wrote an edited project back, so this is a sensitivity check. It provides no guarantee of a third-visit win.

The [existing scorecard](../../scripts/project/scorecard.py) already projects returns through the last visit's first visible text. This review adds full completion, repeat writes and the effect of a changed-width miss. It uses the archived warm-file CLI runs. Every first visit and every intervening visit includes process startup, generation of 64 predictions, audits and exit. Final visible text is measured from process launch. Exit includes the forced continuation after the first stop.

## Matched v9 processes

| Project | First fresh → save, exit s | Identity + write s | Reopen scenario | Reused IDs | Fresh → return, visible s | Fresh → return, exit s | Net after one return, visible / exit s |
|---|---|---|---|---:|---|---|---|
| [8K](../../docs/prefill/project-cycle/evidence/v9-8192/8192-restart) | 11.565 → 14.399 | 2.781 + 0.058 | Unchanged | 6,144 | 9.189 → 5.514 | 11.565 → 7.867 | +0.840 / +0.863 |
| 8K | Same save | Same | Midpoint | 4,096 | 9.190 → 7.753 | 11.578 → 10.146 | −1.398 / −1.403 |
| [32K](../../docs/prefill/project-cycle/evidence/v9-32704/32704-restart) | 53.226 → 56.240 | 2.802 + 0.316 | Unchanged | 30,660 | 49.915 → 7.417 | 53.226 → 10.761 | +39.484 / +39.451 |
| 32K | Same save | Same | Midpoint | 16,352 | 48.675 → 31.658 | 52.023 → 35.013 | +14.004 / +13.996 |

Each row describes an alternative use of one save. The v9 files cost about 270 and 1,347.4 MiB. An edit one ID before or after the midpoint was measured in a live reader only. There is no matched disk cost for an early edit. The separate all-public one-token boundary study has different lengths and permissions and is excluded.

Across the 8K midpoint blocks, the measured-cost return counts were two for v4, one for v7, two for v9, two with the serial writer and one with the parallel writer in the paired verification study. These runs have different launch conditions. In v7 at 32K the initial save even finished **4.83 s earlier** than its fresh control. This cannot establish a negative write cost.

## Decision arithmetic

Let P be the full save time minus the first fresh process time. Let V and E be fresh minus reopen seconds through visible text and exit respectively. For k returns, time saved through final text is `(k−1)E + V − P`. Through final exit it is `kE − P`. Count the first strictly positive margin, excluding the initial visit. For the first measured pairing k is one. Higher counts repeat the same observed costs without estimating future workloads.

* `observed_cost` uses P. `stage_floor` substitutes the larger of P and measured identity plus write. This guards against a fast initial process hiding the paid work. No statistical confidence level is implied.
* `rewrite_after_each` also subtracts the measured write interval from E on each completed return. It assumes the identity check on reopening can be reused. A final write happens after visible text. Actual update cost, future hit lengths and deletion costs are unknown.
* `width_sensitivity` combines the v7 restart and miss observations on the same binary and power. It charges the higher of the two initial stage floors once. For h compatible returns in n, require `h × hit gain − (n−h) × miss loss > charge` through exit. A width change added 2.332 s at 8K and 3.149 s at 32K. Out of ten hypothetical returns the minimum compatible counts were four unchanged or seven midpoint hits at 8K and one or two respectively at 32K. Actual hit frequencies were never measured.

Zero-hit attempts get no payback credit. Both changed widths transferred 52 bytes. The damaged and absent archive cases have unknown read counts. At 8K they cost an additional 2.851 and 2.888 seconds through exit. The corresponding 32K agent answers were wrong and had a slow fresh control.

## Checks and limits

From the research root, run the following commands. In the public layout prefix the directory with `Review/`.

~~~sh
D=Research/ProjectReopenCost
python3 -I -B -S "$D/test_review.py" -v
python3 -I -B -S "$D/review.py" --check
~~~

[review.py](review.py) uses only Python 3 standard libraries. Pass `--evidence PATH` for a relocated project-cycle evidence directory. Omit `--check` to print [report.json](report.json). The checker pins nine summaries and verifies the source map and every input it consumes. It pairs by run, command, prompt, all 64 IDs and active digest. It uses the sealed task scores. Across 15 saves and 55 return attempts, 29 comparisons meet the common binary, common power, exact-answer and reuse conditions for a cost calculation. Multiple returns share controls. These are not independent samples.

In the report, paired clocks list fresh first. Net times and return counts list visible text then process exit. Positive margins favor saving. Null projections denote an excluded comparison or no strict win. Times are rounded for display after integer-nanosecond decisions.

**Keep persistence opt-in and experimental.** The matching v9 32K restart processes sampled up to 10.692 GiB, with one missed poll. The broader v9 32K study reached 13.023 GiB and missed agent A and project chat. The parallel 32K verification study also missed agent A. The prototype restart reached 17.676 GiB. Sampling cannot rule out short peaks. The scripts grant synthetic permission. User consent, signed-host isolation, cold-file behavior, recovery, deletion and edited re-save costs remain unverified. No calculation here qualifies a release.

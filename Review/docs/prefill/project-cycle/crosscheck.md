# Independent project evidence checks

From the repository root, run these checks against complete classic phases of a single size and executable. Supply the compact file-map digest from the original registration for the same subset. The digest changes when phases are added. The example uses the initial archived 8K pilot.

```bash
src=docs/prefill/project-cycle/evidence/prototype
python3 -I -B -S scripts/project/cycle_crosscheck_test.py
python3 -I -B -S scripts/project/cycle_crosscheck.py \
    "$src"/8192-{controls,restart,agents,cancel} \
    --pin b3fc87ff1b7a88ac2d5d2163cba48ac8bacd9b700e229a811d82eee8c830609c \
    --legacy docs/prefill
```

To score the four fresh controls as well, omit `-S` and pass `--tokenizer PATH` with tokenizers 0.22.2. The checker reads raw plans, output IDs, active-cache digests and process samples. It does not use prior summary verdicts. Keep the full registered replay for fixture regeneration, privacy checks and chat ordering. Unpinned exploratory output requires a separately retained file-map hash for later integrity checks.

## Reading the numbers

* Launch to visible equals time from process start to the request plus time from the request to visible text. Each comparison uses the same prompt and executable. A local fresh control for the edit takes precedence. Model files may be warm. These measurements exclude app rendering.
* The two-visit calculation adds the entire save process to each individual reopen. Its reference adds the entire first fresh baseline process to the corresponding fresh visible time. This is an accounting scenario with one return visit. The save's first visible token arrives before storage work finishes.
* The restart phase has one save and three restores. Thus it compares four completed nonfresh requests to fresh controls, while the reopen-only denominator covers three. Every comparison checks 64 predictions through and beyond the first stop and the active cache through the last consumed token. A matching prediction stream can reproduce a wrong answer.
* Cancelled requests contribute their partial IDs separately. A preservation flag records what the probe checked. The independent evidence includes the prior response and matching retry, without separate snapshots of cancelled state. Rates divide completed requests or their forced predictions by the full process elapsed time, including all starts, cancellation work and diagnostics.
* The monitor replaces mapped resident bytes with the larger of mapped resident and wired bytes, using total wired as a floor. Its maximum is a sampled process estimate. Brief peaks can escape detection. A late missed poll may race process exit. Retained KV counts include padding and previous slots. Process peaks from different launches must stay separate.
* Legacy scheduling uses first prediction after initialization on battery and two documents per length. Its cache audits cover the dictionary prompt only. The original ran in a later block. Compare scheduling variants against the paired current control. Legacy task counts are the registered per-document scores checked for agreement across matching ID streams.

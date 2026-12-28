# K32 width and evidence checks

Run from the repository root with Python 3.10 or newer.

```sh
python3 -I -B -S Research/ProjectWidthReview/review.py
python3 -I -B -S Research/ProjectWidthReview/test_review.py
```

The default input is the published K32-02 package. Optional inputs must be complete packages already checked by ProjectOutcomes catalog replay. Pass each directory and the independently registered SHA-256 of its `index.json`. Omit unavailable studies. Nothing scans adjacent directories.

```sh
python3 -I -B -S Research/ProjectWidthReview/review.py "$K32_PACKAGE" \
  --repeat "$REPEAT_PACKAGE" "$REPEAT_INDEX_SHA" \
  --active "$ACTIVE_PACKAGE" "$ACTIVE_INDEX_SHA" \
  --fast "$FAST_PACKAGE" "$FAST_INDEX_SHA" \
  --native "$NATIVE_PACKAGE" "$NATIVE_INDEX_SHA"
```

The same API works in an offline bundle containing this file and the specified packages.

```python
import runpy
review = runpy.run_path("Research/ProjectWidthReview/review.py")["review"]
facts = review(root, repeat=(repeat_package, repeat_index_sha))
```

Run the primary replay first. It reconstructs the redacted prompts and text, verifies full stdout, and scores the generated answers. This supplemental check verifies published hashes, prompt and profile associations, route, recorded allocation and sample peak, prediction arrays, stop boundaries and observed logical cache roots. It never loads weights or opens a tokenizer. The tests use the public initial screen and synthetic follow-ups in memory.

| Evidence | Matching requirement | Active KV coverage |
|---|---|---|
| Repeat | Same binaries, reverse order, all nine original G64 and K32 pairs | None |
| Active | K32 baseline twice at each length | Same-profile prefill and final planes |
| Fast | Four 32K K32 prompts on reference and native paths, separate audits and timings | Four audited pairs only |
| Native | Each of eight 32K prompts compared to its original G64 and K32 streams | None |

All 64 predictions must match the original in the **same** profile. Five of the nine original pairs had identical first-stop sequences and diverged afterward. In total 426 of 1,152 IDs followed the first stop. This is why visible scores alone cannot establish parity. Only the initial responses count toward quality.

The two cache studies use disjoint prompts. The checker rebuilds each root from 240 plane digests and compares the full receipts within the same audit domain. No cross-study cache equality can be inferred. A matched token stream cannot prove that unobserved KV contents agree. No archived raw tensor data are available to regenerate a plane digest.

Timing compares K32 with G64 in each width study and native with reference K32 in Fast. Negative deltas mean lower time. The two clocks end at the first ID and the forced 64th ID. Audits never contribute times. The 8K initial pair lost on both clocks, so the original no-mean-loss requirement remains unmet. Missing studies appear as null. No averaging across studies, natural-stop time, confirmation or release decision is inferred.

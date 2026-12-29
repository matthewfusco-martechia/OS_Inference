# Do the K32 controls agree across studies?

This report compares the **controls** for three question orders on one previously seen logbook. The published [order study](../../docs/prefill/project-cycle2/evidence/order-01/verified.json) fixes all 64 prediction IDs and the answer grades. It has no active cache snapshots. The [choice observer](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) supplies three verified off/on control pairs. These two reports alone support **zero** comparisons to precision interventions.

From the repository root, use Python 3.10 or later.

```sh
python3 -I -B -S Research/ProjectPrecisionJoin/review.py
python3 -I -B -S Research/ProjectPrecisionJoin/test_review.py -v
```

The CLI reads just those two public reports, pinned by canonical JSON digests. Tests add hypothetical records in memory. To include later studies, pass the authenticated, replayed ProjectOutcomes bank with entries of the form `study_name: (kind, summary, verified_report)`.

```python
import runpy
join = runpy.run_path("Research/ProjectPrecisionJoin/review.py")["review"]
result = join(bank)
```

Each supplied intervention contributes three planned comparisons, one per order. `compared` counts only two-sided, valid control pairs. `matched` requires agreement on both logical K32/V64 cache roots, after 32,704 prompt rows and after 63 decoder appends. A changed prefill or final state is named in `unexplained`. The latter snapshot includes forced work after the ordinary stop. Neither snapshot establishes the cache contents at the stop itself.

Inspect `studies[kind].pairs` for each order. Only a matching pair is `eligible` to describe equal control snapshots. The join checks prompt identity, the entire forced ID digest, the first stop and frozen grade, and both controls within each study. It never compares the BF16 intervention as a control. A subsequent failed candidate leaves its valid control comparison intact and its failure visible in `first_failure`. Missing studies are marked absent. Unattempted, failed, invalid, partial and unlinked controls contribute to `unavailable`. Ambiguous registrations, changed public anchors and broken schedules raise an error.

The primary verifiers remain responsible for the underlying plane hashes, provenance and safety checks. This secondary check cannot establish historical order-study cache equality, score a recovery, approve another experiment or support a timing or deployment decision.

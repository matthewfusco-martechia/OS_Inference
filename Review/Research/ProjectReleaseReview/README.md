# Release and retained-chat trace checks

Run this read-only check after the frozen background or retained verifier succeeds. It binds the complete primary result to the external plan hash, evidence stamp, start marker, single event and trace. A start without a terminal receipt stays excluded. Two attempts with the same executable may have identical plans. Keep the evidence stamp for the intended launch separately.

```sh
R=Research/ProjectReleaseReview
python3 -I -B -S "$R/test_review.py" -v
python3 -I -B -S "$R/review.py" "$DATA" --kind "$KIND" \
    --pin "$PLAN" --stamp "$STAMP" --verified "$FULL_PRIMARY_JSON"
```

Use `background` or `retained` for `KIND`. Provide the complete JSON printed by the primary replay, including its stamp. A compact catalog summary omits required fields. For integration, call this after checking the primary replay exit code, before reducing the report.

```python
if k in ("background", "retained"):
    review = runpy.run_path(str(SRC / "ProjectReleaseReview/review.py"))["review"]
    review(folder, meta, doc)
```

Every registered answer starts with a visible digit. The synchronous `Turn.token` callback must therefore record visibility between the first and second callback timestamps. Tied boundary ticks are allowed. The parent yields before token one in the layer case or after token eight in the decode cases. A cancelled parent never resumes. A cancelled child still finishes before the parent.

`Turn.finish` samples MLX peak memory after setting each end timestamp. Check the high-water mark in completion order, including cancelled turns. In a nested trial this places turn 4 before turn 3, even if their end ticks tie. The staged paths clear the allocator cache without resetting the peak counter. Equal readings are valid. Compare no readings across process boundaries or with independently sampled process residency.

The validator preserves primary holds. It cannot authenticate an untrusted receipt, establish erasure of inactive cache rows or qualify timing or deployment. The stdlib tests use the existing synthetic clock fixtures and transient synthetic receipts only.

# Checking 32K answers after a private warmup

The published [G64 screen](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/index.json) completed all 40 requested turns. Only 28 were correct at the first stop. This is **three questions about one project**, 2/3 correct and 5/9 requested positions correct. The first three requested facts are shared between A and B.

| Question | Input IDs | Stopped-correct repeats | Positions |
| --- | ---: | ---: | ---: |
| A | 32,704 | 0/12 | 0/4 |
| B | 32,704 | 12/12 | 4/4 |
| Private chat | 160 | 16/16 | 1/1 |

A gives a wrong early code, omits the middle code and gives the late and private codes one place early. Its final code is present despite an empty last slot. The separate K32 control differs at ID 4. To credit that recovery here the measured warm service must match its own fresh answers and states every time. The two missing codes must appear, and the other two must return to the right positions.

The two agent prompts share 30,660 public IDs. Only B receives that prefix. A and B have distinct private endings. The same separately authorized chat prompt is used across widths and for the reset warmup, without project reuse. The 16 preload answers count only as checks. The [K32 path](../ProjectSharedKeys/README.md) also uses live BF16 attention for the short prompt where G64 quantized it. No cross-width equality of cache bytes, cause, tail latency or release eligibility follows.

## Offline use

From the repository root, print G64 with K32 pending, then run the synthetic mutations.

```sh
R=Research/ProjectWarmAnswers
python3 -I -B -S "$R/review.py"
python3 -I -B -S "$R/test_review.py" -v
```

After the primary WarmKeys replay verifies the complete screen and its prerequisite chain, add the sealed **screen** data directory and externally registered hashes.

```sh
python3 -I -B -S "$R/review.py" --screen "$DATA" "$PIN" "$STAMP"
```

Or call `runpy.run_path("Research/ProjectWarmAnswers/review.py")["review"](screen=(data, pin, stamp))`. The optional `root` argument points to `docs/prefill`. Keep the pinned ProjectSharedAnswers helper, verification manifest and published k32-02, c-smoke-32704-01, sharedk32-32704-01 and w-screen-32704-01 packages.

Missing or unfinished service and any mismatched ID, slot or active-state receipt invalidate the comparison. Keep the primary failure record. Without a sealed screen the K32 result and changes remain null. A measured answer can be correct despite missing its service window. Check `warm_screen_passed` separately from `k32_quality_verified`. The primary replay owns executable provenance, authorization, cancellations, scheduling and resource guards. This companion checks observed replies and reported commitments. It cannot inspect live tensors or infer physical erasure.

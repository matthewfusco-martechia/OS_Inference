# Missing mapped-file counter at startup

The four-layer memory ownership study depends on a separate check of the fitted cache arithmetic. That prerequisite built cleanly on the M5 Pro, then stopped in its first observation. Keep both the ownership study and the full graph on hold.

## What happened

We tested whether the synthetic implementation would match the safe reference under the existing 12 GiB process guard. The test required a complete reference match, two agreeing memory estimates, continuous observation and a clean exit. The build succeeded. The first footprint sample at 0.198 seconds contained only the total row. The supervisor terminated and reaped the child at about 0.257 seconds. The child returned no output. The outer status was 1 and the original reason was recorded as unverified.

The [existing estimator](../../scripts/project/report.py) needs the mapped-file row to account for wired pages. Offline replay of the saved sample reproduced its missing-counter exception. The original supervisor recorded a generic failure for that exception subclass. There is no numerical verdict and no evidence that the 12 GiB threshold was exceeded. Keep this attempt spent. The separate short attention prelaunch swap incident is a different study.

## Conservative diagnostic

[check.py](check.py) names the missing counter before calling the unchanged estimator. It rejects an incomplete sample without inventing a zero row or treating a later observation as a replacement. A valid sample must still agree with an independent estimate and stay strictly below 12 GiB. The diagnostic has no dispatch path. Future supervisors should retain this specific reason and require complete coverage before accepting a result.

The diagnostic rejected the original incomplete sample and reproduced the two sampled peaks across all 27 valid observations from the [serial migration check](https://github.com/matthewfusco-martechia/OS_Inference/tree/2fe7028560ac3a7f277a1a73106508f67073bcf7/Research/MigrationProof). Those observations cover a different executable and do not validate the synthetic implementation.

Run `python3 -I -B -S Research/StartupFootprint/test_check.py` from this branch. Fixtures use synthetic numbers and the observed pattern of missing fields. Real process captures stay private. For the next independent calibration, record first complete memory coverage and first computation separately. Require the full counter set before any computation, retain startup failures, and keep ongoing swap and power checks.

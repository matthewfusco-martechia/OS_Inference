# One wrong opening digit at 32K

The [published paired diagnostic](../../Review/docs/prefill/project-cycle2/evidence/diag-k32-02/verified.json) supports checking whether the remaining error came from early termination or the opening prediction. Across 16 previously scored edits on four documents, G64 got 12 exact answers and K32 got 15. Every previously correct answer stayed correct.

On document 1 with Elm at offset 14,050, both readers returned six digits followed by EOS 151645. Both made the same first-digit error. The two streams first diverged at prediction 1, counting from zero. G64 missed all six digits. K32 matched the last five. **The answer still earns zero exact credit.** Replacing a stop condition cannot repair an opening prediction already made.

The four edits on this document had the same target. K32 succeeded with Elm at 18,138 and with Ash at either position. These related observations do not identify a causal mechanism. If an independent diagnostic becomes eligible, compare the first greedy prediction and target margin across these four known edits before evaluating each complete free answer. Keep the original metric and the prior three passes. No assisted continuation or post-stop prediction can supply missing credit.

Run `python3 -I -B -S Research/ElmDiagnostic/test_first_digit.py`. This reads only the pinned published report. The [K32 transfer retry](../FitTransferRetry/README.md) has a separate population and denominator. No new input, model execution, timing or transfer result is claimed.

# Opening digit margins on four known edits

**Disabled. No observed logits or new scores.** [ElmRepeatability](../ElmRepeatability/README.md) found that the two readers emitted the same wrong first digit on early Elm in document 1. This study asks how far the target and rival logits were apart when the decisions diverged. The original [diagnostic](../../Review/docs/prefill/project-cycle2/evidence/diag-k32-02/verified.json) supplies predictions and answer labels. It has no margins or active-plane receipts for this contrast.

## Question and controls

Use only the four 32,704-ID document-1 edits at archived indices 8–15. Each reader saw Ash and Elm at offsets 14,050 and 18,138. These are dependent edits of one seen document. Preserve the three exact responses per reader and the failure on early Elm. The interrupted study, completion panel, fitted-cache transfer and all other inputs are out of scope.

| Prediction | Target ID | Rival ID | Evidence to collect |
| --- | ---: | ---: | --- |
| 0 | 16 | 17 | MLX last-row logits and the first emitted token |
| 1 | 19 | 21 | Native Metal logits, consumed token, winner and feedback |

The target comes from the common expected answer. The rival uses the G64 answer annotated as Maple. Matching one digit does not identify a retrieved station. At indices 12 and 13 the shared first token is 17. The observed IDs already predict the sign of each margin for a unique winner. The unknown quantity is **the magnitude of target minus rival**. Check whether the opening deficit is smaller with K32 on early Elm, whether it remains negative, and how large the second-step change is after identical first-token feedback. Record the same two raw differences for all three successful edits. Interpret each decision separately. Different arithmetic profiles can change the whole prompt state. No causal attribution, confidence, gain or timing claim follows.

## Reproduce offline

Run from the repository root with Python 3.10 or newer.

```sh
python3 -I -B -S Research/ElmProbe/probe.py
python3 -I -B -S Research/ElmProbe/overlay.py
python3 -I -B -S Research/ElmProbe/test_probe.py
```

The first command reads the pinned report and diagnostic plan and verifies just the eight registered output streams. The second renders disabled edits in memory against two pinned public reference files and prints their digests. Fourteen tests exercise synthetic vectors, control ordering, exact predictions, first-stop scoring, cache equivalence, rejection of ambiguous or incorrect winners, and the source locations. Synthetic margins have no empirical meaning.

## Capture boundaries

For the extended Qwen3-14B affine4 path, [PromptReader.swift](../../Review/Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift) obtains the last logit row from `model.nextTokenLogits`. The inert Swift edit names that exact slice as the argument to the existing argMax. Its disabled callback is after evaluation and extraction of the greedy ID. A real observer must prove that the original evaluated row can be retained and copied in its native dtype without a second projection, conversion or graph change. If the lazy runtime cannot establish this, stop. Recomputing logits cannot attest the original choice.

The native engine consumes that first ID at position 32,704. [MetalBackend.mm](../../Review/Sources/OscillaEngine/Metal/MetalBackend.mm) projects into shared scratch and dispatches the BF16 argmax. The disabled edit follows the [ChoiceMargin](../../Review/Research/ProjectChoiceMargin/README.md) same-command blit pattern for step zero, after the greedy dispatch and before command submission. A CPU read of scratch after waiting could see a later step. A real collector must retain a separate 311,296-byte page initialized to 0xff through completion. The copy includes 151,936 BF16 scores, four parameter words, the result, the consumed slot and next slot. No token, cache, projection, reduction or scheduling instruction is replaced in Metal.

Both sinks are nil. These public reference files establish insertion points only. They do not reconstruct the paired diagnostic executables. Still missing are the authenticated matched G64 and K32 source and build overlays, the MLX materialization proof, host-owned page transport, a G64 exporter for the active-state format, and an independently supervised collector. The existing [active cache reader](../../Review/Research/ProjectActiveKV/logical.py) covers K32 and V32. G64 uses 46,080 bytes per row, while K32 uses 48,640. Check the G64 serialization against real buffers before considering it eligible. No compilation or runtime equivalence was tested.

## Independent in-memory contract

The coordinator must separately bind a fresh process and reviewed build to each attempt, raw prompt hash, checkpoint, power, load, zero swap deltas, startup coverage and memory guards. Keep both observer modes in the same matched build per profile. Preserve every failure and stop immediately. No registration, launcher or persistent custody is provided here.

Feed `Study.accept(row)` one private row at a time, all eight off controls in archive order before any on row, then the same order again. The row carries index, mode, prompt digest, group, parent stage digest, all 64 IDs, state, scores, zero reuse and assisted false. The test fixture shows the exact shape. The state follows the v1 layout with 240 ordered digests per snapshot at 32,704 and 32,767 active rows and the rechecked prompt root. Rebuild both roots, then require identical full state within each off/on pair. Do not compare G64 to K32 for byte equality. The scorer cannot authenticate device bytes from exported digests alone.

Off controls carry null scores. On rows supply the MLX winner and raw little-endian BF16 or FP32 row and the complete Metal page. The scorer scans the entire vocabulary, rejects nonfinite values or tied maxima and checks the winner against emitted IDs and feedback. Keep vectors private and ephemeral. Call `finish()` only after all 16 observations. Any rejected row closes that instance. The six visible digits followed by EOS 151645 determine the existing exact score. Check all forced-tail IDs for equivalence only. Even an apparent repair invalidates the observer comparison.

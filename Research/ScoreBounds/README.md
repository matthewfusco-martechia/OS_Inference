# Which score changes could repair the two first errors?

Drop a final-logit conversion experiment limited to a few adjacent BF16 values. A change confined to stopping also leaves the first sham error intact. Preserve the K32 controls and test the already proposed four-layer mixed reader under its existing gates. This note grants no device work.

From the repository root, use Python 3.11 or later.

```sh
python3 -I -B -S Research/ScoreBounds/test_bounds.py -v
python3 -I -B -S Research/ScoreBounds/bounds.py
```

The script reads four pinned public `verified.json` summaries in the `Review` snapshot and the matching argmax source. It checks parent links, observer-off/on streams and state digests, first stops, ordering and the original positions. It has no data argument or launcher. The core project baseline and second dictionary use their official summaries. The three questions on one logbook share a source document. The original question in K32-02 is counted once. The five checks total **33/36 positions and 3/5 strict completions**. These questions were selected for diagnosis.

## Conditional arithmetic

Each row holds the original prompt and preceding predictions fixed. Those IDs were freely emitted. This is a calculation on one recorded decision at a time, with no supplied history or generated alternative. Only the original scorer determines success.

|Decision, zero-based|Observed condition|Smallest symmetric radius in adjacent BF16 steps|Same with a strict lead|Minimum raw radius with ties / strict|
|---|---|---:|---:|---:|
|Sham 42|First error after 42 correct IDs, desired digit third|9|10|2.25 / 2.5|
|Original 48|First error after 48 correct IDs, space second|9|10|1.75 / 1.875|
|Original 43|Correct second digit, lose to the runner-up|11|11|2.75 / 2.75|
|Original 42|Correct opener, lose to the runner-up|26|26|6.5 / 6.5|
|Exchange 42 and 48|Correct, lose to each runner-up|49 and 82|49 and 82|10.625 and 15.5|

The radius limits each contender's individual movement, allowing opposite directions. If the winner and competitor are `d` representable values apart, a tie requires at least `ceil(d/2)` steps. The lower vocabulary ID wins a tie. A strict lead or a higher-ID challenger requires `ceil((d+1)/2)`. At each first error the desired ID is lower, and the gap is 18 steps. On sham the new score can also beat the intervening runner without moving it. The raw-radius calculation searches BF16 cut points independently because spacing changes across 32. The step and raw minima can require different cut points.

With other logits fixed, the **9–10 step** interval is an arithmetic possibility for these two decisions under different perturbations. It protects only the four sampled correct comparisons on their recorded histories. No common perturbation, full successful trajectory or architectural error bound follows. Sham 48 is excluded because the consumed history was already wrong. The K32/V32 contrast freely changed the original second digit at 43 on the same 43-ID history. Birch moved −2.25 and Cedar +7.0 raw units. Their later stop probabilities cannot be compared at a common history. A neural precision change can move scores far beyond the radius of a final rounding change.

## Conditional next experiment

Only after an independently verified complete mixed win on these five requests, ask whether dense V must remain resident **during generation**. Hold the mixed prefill fixed, including its last singleton and prediction 0. At that boundary pack just the four complete V planes at layers 5, 15, 25 and 35 into the standard affine4 V64 layout. Generate with the ordinary K32/V64 native operations. The EarlierValue study targets 39 layers of historical prefill on a different input and keeps the singleton unchanged. The proposed comparison isolates the generation side of this specific mixed reader.

* Run a separately reviewed, fresh executable. Retain all original controls. Use the five existing inputs in their registered order, with ordinary K32, unchanged full mixed, and boundary repack on that same build. Require independent off/on observer parity for each. Refuse an incomplete parent, silent fallback, partial sampling, power or queue changes, swaps or a failed control. A prefill error at ID 0 cannot be repaired by this handoff. No trial is authorized here.
* Compare all 64 IDs and both logical snapshots on each unchanged route to its verified parent. Both mixed arms must have exactly the same 232 pre-handoff prompt tensors and first prediction. In the repacked arm compare all 228 unchanged planes by role and canonical active bytes across the new framing. Verify every converted plane against an independent V64 pack on the same mixed projected inputs and observe actual packed reads and writes. Recheck the full 240-plane prompt region after native drain. Never compare mixed-derived late K against unrelated K32 state. Keep the prompt owner immutable and a distinct writable suffix. No sharing or persistence.
* Preserve every original field, raw slot, visible text condition, privacy check and strict stop. Require 4/4 at stop 27 or 8/8 at stop 55, 48 intact opening IDs on original and 42 on sham. Preserve both unassisted historical misses, all 64 IDs for parity and the first failure. Withhold further work upon any loss. Success supports testing whether the four dense planes can be retired before decode on this scope. A regression implicates the generation-side change as a whole. Neither result identifies an individual layer or establishes generalization.

The observed-mode estimate starts with 2,473,172,992 bytes from MixedWriteProof, including the larger native tail and the 2,560-row chat reserve. Four full-pitch packed destinations add 74.25 MiB. A single live 2,044-row copy plus packed temporaries add 5.125 MiB with 16 KiB page rounding. The total of 2,556,403,712 bytes leaves **122.0234375 MiB** below the 2,560 MiB limit. Extra owners, duplicated destinations, workspace, new witnesses or retained graph buffers must be separately charged. Require independently established lifetimes and a process peak below 12 GiB. No room for a full second dense copy is assumed.

Packing reads 267,911,168 and produces 75,350,016 logical bytes once. With one traversal per KV head and step, returning to V64 removes 5,888 logical operand bytes per attended row. This gives 10,599,930,880 fewer bytes at 55 native steps or 12,143,222,784 at the full forced 63. Dense storage is recoverable only after every owner and borrow expires. These are payload calculations. Runtime traffic, release and speed remain unmeasured.

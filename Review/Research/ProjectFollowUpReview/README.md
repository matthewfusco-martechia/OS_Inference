# Localizing the aligned 16K follow-up

The [aligned result](../../docs/prefill/project-cycle2/aligned/verified.json) remains a **miss**.
Its standard two-turn invocation produced the expected one-ID reply, amber (15221).
The first non-whitespace text arrived at 424.070541 ms against a strict limit of less than 300 ms.
The callback itself arrived at 424.048958 ms. Only 21.583 microseconds elapsed between them.
The surrounding benchmark has other independent gates. Nothing in this folder changes any verdict.

## Evidence and interpretation

Run from the project-cycle2 root. These two commands need only Python's standard library.
Archive analysis reads the checked process streams and verified summaries. The source test
can also use the pinned sibling native checkout if the local Swift sources differ.

~~~bash
R=Research/ProjectFollowUpReview/probe.py
"$PY" -I -B -S "$R" archive
"$PY" -I -B -S Research/ProjectFollowUpReview/test_probe.py -v
~~~

| Saved screen | First turn first ID (s) | Three subsequent callback intervals (ms) | Follow-up first visible (ms) | Separate fresh full first ID (s) |
|---|---:|---:|---:|---:|
| [v7](../../docs/prefill/project-cycle/evidence/m1-v7/verified.json) | 19.685 | 210.772 | 172.547 | 20.137 |
| [v9](../../docs/prefill/project-cycle/evidence/m1-v9/verified.json) | 19.679 | 197.744 | 176.047 | 20.141 |
| [aligned](../../docs/prefill/project-cycle2/aligned/data/processes.jsonl) | 22.927 | 572.402 | 424.071 | 23.379 |

Three intervals equal 3 divided by the first turn's delivered-ID rate. This excludes
the EOS prediction. The three saved executable hashes differ. Both adjacent longer
measurements slowed too. The archived boundaries establish AC power and unchanged
swap-out counts around this process. They provide no sub-turn temperature, clock,
fault, contention or GPU attribution. A high utilization sample from a preceding
benchmark cannot establish load at this later instant. An exact answer and a prefix
hit likewise cannot establish why the elapsed time increased.

For the aligned command, [compare.py](../../scripts/compare.py) checks first_text_s.
The probe starts the turn clock **before** nextPrompt applies the chat template and
copies history. The 16,384-token document plus four delivered IDs yielded 16,388
reused IDs. The 16,414-token second prompt has 26 residual IDs including the ChatML
closing tokens. Both turns retained 2,894,069,760 bytes of BF16 KV capacity
(17,664 rows × 40 layers × 8 heads × 128 elements × K and V × 2 bytes).
No larger reservation was needed. Updating active slices can still entail memory
traffic. At MLX LM f718469 the short prepare returns the entire 26-row input.
There is still a logits pass over these new rows with access to the retained context.
The first callback happens before the native feedback loop begins. The terminal
prediction, native drain, CLI JSON serialization, process launch and model load
are outside this turn's first-text metric.

Review these source locations in the sibling project-interactive-check at a21dc7f.

* Apps/BaselineBench/Sources/oscilla/Command.swift, lines 82–109, for the clock.
* Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift, lines 38–66, for history, callback and text.
* Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift, lines 131–154 and 173–236, for match, reserve and evaluation.
* mlx-swift-lm/Libraries/MLXLLM/LLMModel.swift, lines 25–57, for the short-prompt handoff.
* Sources/OscillaEngine/Engine.cpp, lines 130–170, for the first callback before gpu.begin.

## Diagnostic result on AC

The [sealed archive](../../docs/prefill/project-cycle2/evidence/follow16-01/verified.json) retained three launches without a swap-out change and with all model checks intact.

| Observed clock | Instrumented first | Standard | Instrumented last |
|---|---:|---:|---:|
| First ID on the initial document, seconds | 25.84 | 24.68 | 24.89 |
| Follow-up visible text, ms | 665.871 | 202.251 | 199.036 |
| Evaluate and read first prediction, ms | 661.093 | Uninstrumented | 194.714 |
| First ID to visible, µs | 44.92 | 19.29 | 20.83 |
| Page-ins across both snapshots | 7 | Uninstrumented | 0 |

The 466.38 ms difference in prediction evaluation accounts for 99.9% of the 466.84 ms difference in the two instrumented waits. Evaluating a lazy graph can charge earlier work to that clock. The measured difference does not demonstrate a GPU kernel bottleneck or a page-fault cause. The middle uninstrumented observation came in below 300 ms. This localization study cannot overturn the original aligned result.

The [offline wrapper](replay.py) reads only the small exported folder and the previously checked anchors. It rejects extra files, noncanonical records, changed boundaries and a changed seal. The registration and row receipts are kept outside the data directory in the [study index](../../docs/prefill/project-cycle2/evidence/follow16-01/index.json). Run the complete catalog replay before relying on a new export.

~~~bash
python3 -I -B -S Research/ProjectFollowUpReview/replay.py replay \
  docs/prefill/project-cycle2/evidence/follow16-01/data \
  --pin 3a4ab57ba73c07bee8b42f0d622c103ad336eb796a76e31001b774aa68fe30a1 \
  --evidence 6aa8a9ea376b68d7bec417651f69c044cf74dde1af83fc4b5b44803ac407768f
~~~

## Optional operator diagnostic

The next commands require the established exclusive lock wrapper in LOCK, the approved
local Python in PY, the original standard aligned 14B directory in STANDARD_MODEL,
and an existing private, physical .build directory. The aligned six-file profile
is checked before and after the series. Pre-reading the files may warm the file cache.
The normal storage, power and workload readiness checks still apply. Set PIN from
the printed build result and preserve it separately.

~~~bash
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R=Research/ProjectFollowUpReview/probe.py
SLOT=follow16-01
bash "$LOCK" "$PY" -I -B -S "$R" build "$SLOT"
bash "$LOCK" "$PY" -I -B -S "$R" collect "$SLOT" --pin "$PIN" --model "$STANDARD_MODEL"
"$PY" -I -B -S "$R" replay "$SLOT" --pin "$PIN"
~~~

[stage.py](stage.py) checks the exact native revision, Swift files, fixture bytes,
stock executable and the 82-entry inventory of existing Release inputs. It links
the three small overlaid Swift sources in a new module against existing objects,
including OscillaCore, OscillaEngine and OscillaKernels. Resource bundles use links.
The module cache is temporary. There is no package resolution or Xcode rebuild.
The diagnostic binary has a different build identity. Timer observations and
module optimization may affect it. The middle invocation uses the pinned stock
binary directly. All three children run the identical two-turn command. There is
no full benchmark or extra fresh comparison in this study.

[probe.py](probe.py) registers **phase, stock, phase**. It refuses a second
collection to the same raw path, including after interruption. Keep incomplete
slots. The operator should preserve the printed plan pin, plan.json, rows.jsonl
and seal.sha256 together. Replay uses those small files and the checked anchors.
The seal detects accidental edits. It is a local checksum with no independent
attestation of the device. Each process has a 120 s guard checked on the power
monitor cadence. The guard requires unchanged model metadata, stable staged hashes,
AC, no observed swap-out change, ordered process boundaries, the exact original
prompts and replies, matching KV allocation, and monotone host intervals.

## Reading the intervals

Raw elapsed_ns are cumulative monotonic offsets from the original start of
each turn. Replay reports **differences in milliseconds** ending at each key.

| Interval ending at | Host scope since preceding endpoint |
|---|---|
| assembled | Prompt closure including history and template on the second turn |
| matched | Generation entry, validation, reusable-prefix scan and width decision |
| reserved | Existing cache reservation and offset reset |
| ready | Input tensor creation and cache selection |
| prepared | model.prepare, including chunk work and cache wait on the initial document |
| graph | nextTokenLogits and argMax graph construction, including any implicit work |
| predicted | Existing eval(prediction) and first scalar read |
| cache | Collection and existing eval of the 80 KV planes |
| buffers | Offset checks, no-copy view validation and borrowed pointer assembly |
| callback | Native validation, prefix assignment and first callback |
| visible | First callback processing, token decode and non-whitespace check |
| native_return | Remaining native generation and drain **after** first visible text |

These clocks are host observations. MLX can execute lazily or overlap commands.
There are no added synchronization points. Post-turn memory deltas use the
existing process snapshots. Faults, pageins, cowFaults, majorFaults and
minorFaults are count differences. compressed and physFootprint are byte differences.
They span both snapshots including late EOS and bookkeeping, so they cannot
isolate an individual kernel or the pre-callback interval.

If the delay recurs on both outer runs, inspect the largest pre-visible component
and check whether the stock observation is consistent. A dominant predicted
interval would justify examining the actual 26-row MLX dependency chain. A large
assembled or matched interval would instead direct attention to CPU preparation.
If stock alone is slow, the two outer observations disagree, or all three are
fast, the original cause remains unresolved. This tiny series cannot establish a
tail rate or erase the archived failure.

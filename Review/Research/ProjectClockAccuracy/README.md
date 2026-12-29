# Time to a correct answer

This is an offline companion to [ProjectBackendObserver v2](../ProjectBackendObserver/README.md). It adds no prompts, launches, profile changes or scoring rules. It can replay a complete, stopped or deliberately sealed partial observation. The fixture times in its tests are artificial.

## Run

From the checkout root with Python 3.10 or newer, the portable tests need the pinned ProjectBackendObserver Python sources including its synthetic test helpers, ProjectBackendClocks/wire.py, ProjectBackendQuality/review.py and its 36 public inputs. Tests use a temporary directory here and do not load models or run child engines.

```sh
R=Research/ProjectClockAccuracy
python3 -I -B -S "$R/test_score.py" -v
```

An optional private integration test uses the exact original harness sources and ProjectBackendClocks generator. It renders the overlay in memory, inspects the native arguments and stop sites, and exercises the staged Python iterator with fake modules and an inert descriptor across both prompt shapes. This does not compile native code or validate actual framework behavior.

```sh
python3 -I -B -S "$R/test_sender.py" --source "$CHECKOUT" -v
```

For real observations, pass the sealed directory, external plan and evidence hashes, and the approved common tokenizer to the observer's offline Python environment. First-text budgets are optional positive integer milliseconds, with one `--visible-ms` per deadline. There is no default target.

```sh
"$PY" -I -B "$R/score.py" "$D" --pin "$PIN" --evidence "$STAMP" --tokenizer "$T"
```

For integration after authenticated replay, use the complete report from `ProjectBackendObserver/replay.py::replay`. The pure report API does not authenticate raw evidence again. The CLI does.

```python
import runpy
api = runpy.run_path("Research/ProjectClockAccuracy/score.py")
card = api["review"](report, pin, evidence, visible_budgets_ns=())
```

## Interpret

Every configuration × length × policy has four scheduled requests and 21 requested fields. `task_disposition` distinguishes correct stops, wrong stops, capped exact and wrong responses, failed attempts, unrun tasks and historical exclusions. `legacy` and `positional` keep the registered extraction and whitespace scores separate. No new answer credit comes from an assistant's later forced tokens. A resource failure can withhold a correct observed answer. The failure entry makes that visible.

| Clock or count | Interpretation |
|---|---|
| Engine first ID and stop | Child elapsed since beginning work after GO, in that runtime's own monotonic domain. |
| Prepared first ID, text, answer | Parent GO to the respective host event. Includes local transport. |
| Launch first ID, text, answer | Parent immediately before process creation through receipt or decoding. Includes startup. |
| Correct waits | Only a visible strict answer ending at the first ordinary stop qualifies. The host endpoint is stop receipt. A cap without a stop ends at the last decoded prefix and receives no completion credit. |
| Correct per observer minute | 60 billion × credited completions divided by all four summed launch-to-observer-end durations in ns. Includes failed launches, wrong and capped answers, drain, teardown and reap. Unavailable if any cost is unknown, excluded or unrun. |
| Forced work | 252 additional IDs over the four summed child first-to-last intervals, only for a fully measured forced group. Includes work after an early stop. |
| Optional visibility budget | `within` counts timely first text. `within_and_correct` also requires eventual success. `correct_by_deadline` requires the complete correct stop by that deadline. Launch and prepared origins stay separate. |

`valid_waits` shows the observed count and sum even for incomplete groups. A total requires all four values. `conditional_correct` and `correct_waits` never substitute zero latency for failure. A reported timeout charges its elapsed time. An orphan start has unknown duration. An interrupted CPU-only exclusion is a spent administrative marker without an engine time. Observer minutes exclude queue waits, inter-process gaps, model hash checks and external services. No sustained rate, UI display time, energy, power efficiency, deployment approval or ranking is inferred.

Read `availability` before comparing groups. The limit is strictly below 12 GiB. Historical 32K MLX-LM samples exclude that entire arm under both policies. Zero comparable 32K MLX-LM attempts supply no latency, success-rate or throughput estimate. Late polls may raise the conservative memory charge but earn no coverage. Sampled peaks cannot rule out transients.

These are whole configurations. OS and MLX-LM use affine4 with different execution paths. llama.cpp uses GGUF Q4_K_M and q4_0 KV. Callback placement, lookahead, host decoding, startup and quantization can all change a result. Keep natural and forced runs separate even for identical visible prefixes.

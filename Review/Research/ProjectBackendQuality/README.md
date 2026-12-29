# Which first reads actually finished correctly?

**Original OS delivered the first ID fastest on all eight documents. llama.cpp finished twice as many answers correctly at each length.** The difference comes entirely from one additional correct logbook at each length. Neither configuration solved a program or routing request. These are four specific configurations on one M5 Pro. llama.cpp used different quantized weights and cache arithmetic. MLX-LM changed its chunk size at 32K. Each document ran once per configuration.

## Decision table

Each row covers four attempts and 21 requested fields. The first three counts partition the attempts. Format violations and short code lists overlap those outcomes. The fields column gives the original scorer then the whitespace-position scorer. Peak is the largest sampled resident estimate in GiB. The final columns count correct stopped answers per engine-minute, charging **all four attempts**.

| Input | Configuration | Correct + stop | Wrong + stop | No stop | Bad format | Short lists | Fields | Peak | Forced 64 | Same-trace stop bounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | Original OS | 1 | 3 | 0 | 2 | 1 | 9 / 14 | 9.50 | 1.327 | 1.327–1.642 |
| 8,192 | OS with M4 tuning | 1 | 3 | 0 | 1 | 1 | 15 / 15 | 8.91 | 0.359 | 0.359–0.378 |
| 8,192 | MLX-LM | 0 | 4 | 0 | 3 | 0 | 10 / 13 | 11.76 | 0 | 0 |
| 8,192 | llama.cpp | 2 | 2 | 0 | 0 | 0 | 19 / 19 | 9.11 | 1.827 | 1.827–2.147 |
| 32,704 | Original OS | 1 | 2 | 1 | 2 | 1 | 14 / 14 | 10.75 | 0.289 | 0.289–0.301 |
| 32,704 | OS with M4 tuning | 1 | 2 | 1 | 2 | 1 | 13 / 13 | 11.24 | 0.0667 | 0.0667–0.0673 |
| 32,704 | MLX-LM | 0 | 3 | 1 | 3 | 1 | 14 / 14 | **14.97** | 0 | 0 |
| 32,704 | llama.cpp | 2 | 1 | 1 | 1 | 0 | 18 / 18 | 10.34 | 0.336 | 0.336–0.346 |

The same-trace intervals for original OS and llama.cpp are disjoint at both lengths. **Removing just the logbook reverses the forced-rate ranking.** With three attempts apiece, original OS yields 1.768 vs 1.215 correct per forced engine-minute at 8K and 0.384 vs 0.224 at 32K. Each then solves only the dictionary. The small panel cannot support a general ranking. The 32K MLX-LM run exceeds the 12 GiB sampled screen on all four documents. Its under-budget result is unavailable. All four attempts stay in its descriptive scores.

## What a completion means

A success requires the original whitespace-exact answer before the first Qwen stop (151643 or 151645) and an observed stop. All eight successes stopped at zero-based index 55. No answer was exact at the cap without a stop. The four 32K program attempts all reached the 64-ID cap while explaining the calculation. Later forced IDs never contribute to quality.

The original code-list score drops malformed values before matching positions. The positional score keeps each whitespace field. Two malformed seven-digit values in the 8K logbook change original OS and MLX-LM from 1 to 6 correct positions each. Labels change the 8K MLX-LM routing score from 2 to 0. The 32K MLX-LM dictionary includes a ninth code and fails strict scoring despite all eight requested positions being correct.

A valid format requires the requested count of six-digit numbers without labels, or one standalone program number. A short list has too few numeric runs, with a malformed run still occupying a slot. All five short lists lack one slot each. This cannot establish which record the model omitted. Program explanations are marked separately. None of these diagnostic counts changes either published score.

## Clocks and the next measurement

Each observed engine duration is TTFT plus 63 divided by the measured decode rate. It starts with prepared inputs and a loaded model. It includes every ID after a stop and excludes startup, queueing, UI and time outside those clocks. For a stopped trace, the stop event is between the first and last host ID times. A capped trace consumes its full recorded interval. Summing those bounds and dividing 60 times the success count by each endpoint gives the final column. These are deterministic bounds on prefixes of the recorded traces. They cannot predict a separately executed natural-stop run.

For the correct 32K dictionary, the stop lies between 48.969 and 51.690 seconds for original OS, and between 86.050 and 89.387 seconds for llama.cpp, rounded to milliseconds. Exact completion times and first visible text were never recorded. The archive also lacks a shared energy counter and continuously enforced memory budget. Sampling can miss peaks. Correct answers per joule and sustained correct throughput under a memory cap remain unavailable.

**The most useful next measurement is a monotonic timestamp for each host-delivered ID with explicit first stop and first visible text.** Pair natural-stop trials with a separate forced-ID fidelity run. Record completion or failure, final queue drain, peak memory under a common enforced budget and integrated joules on the same interval. Keep every attempted task in the denominator.

## Reproduction

~~~sh
python3 -I -B -S Research/ProjectBackendQuality/review.py docs/prefill/m5-backends
python3 -I -B -S Research/ProjectBackendQuality/test_review.py -v
~~~

Call `review(Path(bank))` in review.py. The default bank is [the public archive](../../docs/prefill/m5-backends/backends/verified.json). Only positions.json, backends/plan.json, plan.sha256, verified.json and 00.json through 31.json are needed. The script pins all 36 files, reconstructs expected answers from the public seeds, checks full ID hashes, first stops, pre-stop digits, numeric replies, clocks, sample maxima and both published scores. For prose it uses the pinned visible transcript after checking its digit runs. It neither regenerates prompts nor independently decodes arbitrary prose. No tokenizer, model or additional study is required.

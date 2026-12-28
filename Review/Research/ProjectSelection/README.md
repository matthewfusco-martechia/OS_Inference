# Choosing a fresh-read control

**Keep the four historical research controls. No candidate qualifies for release.** This offline review covers OS Inference with Qwen3-14B affine4, 4× YaRN, BF16 current rows and affine4 history in groups of 64. It measures prepared input to first greedy ID after loading with zero token reuse. It excludes launch, tokenization, rendering and later decoding.

## Same-device goals

Each row averages the dictionary and logbook once. The [report](report.json) retains exact decimal seconds. The target waits are 0.70 and 0.40 times that row's original mean. The means lie on a half-nanosecond grid. Rounding archived floating-point means to that grid removes under one picosecond of representation error and does not imply a clock with that accuracy.

| Host and input | Research control | Original s | Current s | Maximum s for 30% | Maximum s for 60% | Correct fields |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M5 Pro 48 GiB, 8,192 | m5extended | 9.0461154375 | 8.030479771 | 6.33228080625 | 3.618446175 | 15/16 |
| M5 Pro 48 GiB, 32,704 | m5attnl | 48.8485555 | 43.518528188 | 34.19398885 | 19.5394222 | 4/16 |
| M4 24 GiB, 8,192 | daysyncsb | 71.772088979 | 50.5676162915 | 50.2404622853 | 28.7088355916 | 14/16 |
| M4 24 GiB, 32,704 | dayarchlb | 382.6607476875 | 271.175365854 | 267.86252338125 | 153.064299075 | 5/16 |

The M5 Pro ran on battery. The original ran in a separate block after the scheduling screen. Every new scheduling variant lost both paired documents. The older AWS M4 archive does not establish power equivalence. A single missed sample and possible unsampled memory spikes limit memory claims. Matching outputs preserve existing retrieval errors. The two hosts can give different answers to the same prompt.

## Option decisions

* **M4 packed kernel.** Retire the 8K variant after one win in two. At 32K keep a research lead only. The first pair saved 0.411% on average and the reverse of the same two documents saved 0.284%. The first current arm reached 18% prelaunch GPU activity. The primary candidate still missed 30% by 2.1994 seconds. The original and candidate dictionary caches agreed. That study did not directly audit the current arm's cache. A new screen would need its own controls, matched idle readings and unseen prompts.
* **M4 scheduling.** All 24 jobs remain pending, comprising eight audits and sixteen timed jobs. The registration carries expected results from earlier controls. Changing a Metal header can change results even when the binary is identical. Neither that registry nor an isolated shader run on another Mac supplies M4 observations.
* **M5 Pro on AC.** Use the separate original and current controls in each block. Retire residual writes at both lengths. At 8K the candidate averaged 8.263% faster than the installed control but lost the dictionary. Against the matched bridge it averaged 2.283% slower and lost the logbook. At 32K it lost the logbook. Retire the 32K K/V layout after one document win despite 119/120 synthetic wins.
* **Synthetic attention.** Lookahead and adjacent pairs each lost all 120 long pairs. Pause both. Each arm's sum across 15 long-shape medians includes conversion and synchronization. The three short cases cover correctness only. No whole-prompt time follows from these timings.

## Eligibility

An archived control identifies which comparison to repeat. Before advancing any future option, require matched hardware, model and tokenizer, position and cache settings, compute width, power, build, prepared IDs and output budget. Use isolated complete trials and reversed arm order. Check all 64 predictions including positions after a stop, the unchanged field scorer, active cache bytes and digest, and actual fallback. Require both documents to win against current and matched parents, zero new swap-outs and a sampled peak below 12 GiB. Repeat on unseen documents in reverse order and report variability. Keep packaged Mac acceptance and the separate 4B regression mandatory.

The optional Python function `lookup(repo, profile)` accepts a complete `profile` from an archived row. A byte-equivalent canonical JSON profile identifies only its historical control. Unknown hardware, missing or changed fields, unrecognized lengths and unavailable evidence yield no research selection. Every result returns `unmodified_reference` for release. The study has no engine hook or launcher. Model identity hashes the sorted compact JSON mapping of the four non-tokenizer file digests in the project manifest. The tokenizer has its own digest. Build identity hashes the complete current spec including headers and settings. These pins define the required review profile. The older compact records cannot attest the contents of each model file on each historical run.

## Reproduce offline

Use Python 3.10+ and the [19 pinned JSON inputs](inputs.json) at their listed relative paths, about 110 kB. The nine scheduling and low-precision inputs match revision `f00d709`. The remaining files are the project manifest, six native results and three AC registrations. No Git, weights, prompts, tokenizer package, raw token IDs or private machine paths are required. The review trusts prior verified reports for underlying token and sampling checks. It rechecks source identities, geometry, parity fields, audit links, paired wins and thresholds without rerunning inference.

```sh
D=Research/ProjectSelection
python3 -I -B -S "$D/test_selection.py" --repo ../project-session
python3 -I -B -S "$D/selection.py" --repo ../project-session | cmp - "$D/report.json"
```

Use `--repo .` inside the evidence checkout. The report command rejects missing or changed evidence. Tests cover every modified input, a missing and redirected file, unsupported devices, changed cache settings, malformed plans and exact threshold boundaries.

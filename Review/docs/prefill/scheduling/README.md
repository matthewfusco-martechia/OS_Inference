# Qwen3-14B prompt scheduling on M5 Pro and M4

This experiment changes which independent workgroup receives each output tile. The original weights, cache format and reduction order within each output stay fixed. The schedules run in isolated benchmark builds with the existing MLX fallback. No app or production selector changes are part of this study.

**Keep the current M5 Pro settings.** None of the four proposed changes won either timed document. All 512 candidate predictions matched their current controls across eight timed comparisons. These are repeated tests on four distinct prompt inputs. Each candidate also matched the active dictionary cache and all 64 audit predictions at its length.

## M5 Pro results

Each mean combines one dictionary and one maintenance log. Time to first token starts with prepared token IDs. File import, tokenization and display are outside the measurement. The Mac was on battery. These are paired measurements on this device, with the candidate order reversed for the second document.

| Input and schedule | Dictionary | Logbook | Mean | Change in wait vs current | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K current | 8.033 s | 8.028 s | 8.030 s | — | 9.530 |
| 8K blocked matrix | 8.209 s | 8.043 s | 8.126 s | +1.19% | 9.530 |
| 32K current | 43.669 s | 43.368 s | 43.519 s | — | 10.958 |
| 32K blocked matrix | 43.966 s | 43.461 s | 43.713 s | +0.45% | 10.957 |
| 32K attention bands | 44.520 s | 44.253 s | 44.387 s | +2.00% | 10.949 |
| 32K combined | 44.526 s | 44.397 s | 44.461 s | +2.17% | 10.950 |

The [8K replay](m5/8192/verified.json) and [32K replay](m5/32704/verified.json) verify every prediction, memory sample estimate and audit digest against the registered builds and archive. All 18 launches reported zero initial GPU activity and zero swap-outs. Clock differences were under one millisecond per job. The 323 timed memory samples put every route below 12 GiB. The small peak differences are insufficient evidence of a memory advantage.

All routes returned 15/16 fields at 8K and 4/16 at 32K under the original scoring rule. The [field audit](../low-precision/fields.json) explains why the 32K dictionary's malformed first number shifts the other fields. The schedules preserved those same errors. No claim about general intelligence follows from agreement here.

The [previous layer timings](../balance/README.md) suggested investigating both feed-forward work and attention. Changing group order alone leaves the number of dot products and attention updates unchanged. The next experiment should measure actual GPU time and memory traffic per stage before spending another round on tile ordering. Keep the current kernels as the controls.

## Progress against the original engine

We reran the original M5 Pro engine on battery after the schedule comparisons. The four additional baseline runs used the same two documents and the same clock and output checks. The [recomputed summary](m5/summary.json) shows progress against that baseline. The order of these baseline runs was fixed, so the paired screen above is the better measure of the scheduling changes.

| Input | Original | Current | Less time waiting | Target |
| --- | ---: | ---: | ---: | ---: |
| 8K | 9.046 s | 8.030 s | 11.23% | 3.618 s |
| 32K | 48.849 s | 43.519 s | 10.91% | 19.539 s |

Neither length reached the 60% target. The previous optimizations account for the gains over the original engine. The new schedules added latency in this screen.

## Decision criteria

The target is a **60% reduction in time to first token**, measured from prepared prompt IDs to the first generated ID. This requires a 2.5× speedup over the original route on the same device. The [earlier measurements](../low-precision/README.md) set the following targets. These figures predate this experiment.

| Device | Prompt IDs | Original | Previous research route | Target at most |
| --- | ---: | ---: | ---: | ---: |
| M5 Pro | 8,192 | 9.036 s | 8.030 s | 3.615 s |
| M5 Pro | 32,704 | 49.210 s | 43.250 s | 19.684 s |
| M4 | 8,192 | 71.772 s | 50.568 s | 28.709 s |
| M4 | 32,704 | 382.661 s | 271.175 s | 153.064 s |

Measure each candidate against a fresh current run under the same conditions. Time both documents with zero reused tokens. Reverse arm order on the second document. Check every one of 64 greedy predictions per document, including positions after a stop, and compare the dictionary's active cache byte count and digest separately. Require zero swap-outs, a sampled peak under 12 GiB and a win on both timed documents before advancing to unseen prompts. Sampled peaks can miss very short spikes.

These tests catch regressions on the selected documents. The [original routes also make mistakes](../low-precision/fields.json). Matching their output cannot establish general model quality. A screen winner still needs reversed-order repetitions on unseen documents before any dispatch change.

## Device-specific changes

| Device | Matrix | Long-context attention |
| --- | --- | --- |
| M5 Pro | Group 8 row tiles and 16 output panels. Reverse the second half of each block so the two halves can reuse panels. | Visit descending bands of eight query tiles, keeping five query heads that share a KV head together. |
| M4 | Visit complete feed-forward tiles in Morton order within 8×8 gate/up and 4×4 down squares. Keep edge tiles and CPU widths unchanged. | Visit up to 16 descending query tiles for each group of five heads and alternate KV-head order between bands. |

Metal controls the order in which groups actually execute. Locality in the grid gives the scheduler an opportunity to reuse data. It does not guarantee a cache hit. No CPU matrix offload was introduced on the M5 Pro after the [prior precision study](../balance/README.md).

The M5 short route uses its existing attention implementation. Only the 32K route uses the resident kernel being reordered. The first chunk retains the original attention path. The M4 uses the grouped prompt route at both lengths. Its matrix adapter redirects the two call sites in the pinned wrapper to select tile addresses before entering the original accumulation loop. Edges keep their original pointers. The separate M4 CPU-width study is excluded here.

## What was checked offline

- [M5 host enumeration](maps.json) compiled the integer remaps from the staged Swift shader strings as C++ and checked 97,280 workgroups across 12 changed grids and 10 control grids. It checks output coverage and tails, without compiling the GPU shaders.
- [M5 matrix layouts](matrix.json) and [attention layouts](attention.json) verify the 64-row matrix tiles and 15 historical attention chunks, including the 59-row final attention tile.
- [M4 matrix layouts](m4-matrix.json) cover all five deployed projection shapes. The [M4 attention checks](m4-attention.json) include incomplete query bands, five short slices and 21 long slices.
- [M5 8K](m5-8192-plan.json) and [M5 32K](m5-32704-plan.json) register 18 jobs, including six audits. The [M4 plan](m4-plan.json) registers 24 jobs, including eight audits. Each plan identifies the exact binaries and settings. Its job count is a plan, not a result.

## M4 shaders on the M5 Pro

The AWS M4 screen still needs a hardware run. We used the M5 Pro to compile and compare the M4 Metal headers against their installed M4 counterparts on the same GPU. The [shader probe](m5/m4-shaders/cross.json) used seeded BF16 inputs and compared every byte before calculating the output digests. All 5 matrix cases and 26 attention cases matched, covering 573,830,400 BF16 values. These are isolated calculations. They say nothing about M4 latency, full-model predictions or its cache.

To repeat this check in private pbench after staging M4, run `schedule_m4_probe.py --stage` with the appropriate device option. Build the short and long programs via `bash scheduleprobe8192/build.sh` and `bash scheduleprobe32704/build.sh`. Run each directory's `bench` executable under the serial lock with `OS_CORE_QUEUE=1`. Append their outputs in that order and use `schedule_m4_probe.py --verify FILE` with the matching device. The replay checks each digest and rejects the wrong hardware label.

## Reproduce

Run the offline checks from the engine repository. They need no model weights or GPU.

```bash
(cd docs/prefill/scheduling && shasum -a 256 -c SHA256SUMS)
python3 -I -B -S scripts/first_read/schedule_archive_test.py
python3 -I -B -S scripts/first_read/schedule_verify_test.py
python3 -I -B -S scripts/first_read/schedule_result_test.py
python3 -I -B -S scripts/first_read/schedule_report.py
```

The benchmark steps below need the pinned private pbench tree, its original sources, runtime bundles, checkpoint, tokenizer and vocabulary from the earlier study. Set `SRC` to the absolute path of this repository's `scripts/first_read` and `OSCILLA_MODEL_DIR` to the checkpoint directory. Use a separate clean working tree for each attempt. Keep only one model job running per machine, using the existing inference lock and an idle host. Check battery and thermal state before each job. The M5 verifier rejects power changes within one length and wall versus uptime gaps over half a second. It labels battery-powered comparisons separately.

### M5 Pro

From the private pbench directory, stage and build the following targets. The compiler builds the Swift and C++ host paths. MLX compiles the shaders at runtime.

```bash
set -eu
python3 -I -B -S "$SRC/schedule_stage.py" 8192 matrix
for mode in matrix attention combined; do
    python3 -I -B -S "$SRC/schedule_stage.py" 32704 "$mode"
done
python3 -I -B -S "$SRC/schedule_mapping.py"
for bin in m5schedms m5schedml m5schedal m5schedcl; do
    bash "build$bin.sh" "$bin"
    bash "build${bin}diag.sh" "${bin}diag"
done
```

Inside the serial benchmark queue, create a new registry per length. Retain each digest at registration. For an 8K screen, the six job indices are 0 through 5. For 32K they are 0 through 11. Use the pinned benchmark Python environment. Run the following commands one job at a time with an idle check before advancing.

```bash
export OS_LOCAL_M5_QUEUE=1 OS_CORE_QUEUE=1 HF_HUB_OFFLINE=1
pin=$(python3 -I -B -S "$SRC/schedule_run.py" "$OUT" --init --length "$N")
backend/venv/bin/python -I -B "$SRC/schedule_run.py" "$OUT" --pin "$pin" --index "$INDEX"
# After the last job
python3 -I -B -S "$SRC/schedule_verify.py" "$OUT/records" --pin "$pin"
```

The unchanged recorder has one instrumented slot called `core`. For a current-route audit, the adapter validates the pinned current diagnostic binary and records its public role as the reference. The raw report remains private. The replay recomputes sampled memory estimates and checks power, clock continuity, route markers, the complete output and cache against the archived inputs.

For the separate original-engine comparison, run `schedule_original.py "$BASE" --index I` using the benchmark Python and queue environment, once for each index from 0 to 3. Use a new directory and a stable power source. Pass the original records directory and each paired screen's records directory and plan digest to [the baseline replay](../../../scripts/first_read/schedule_original.py). The [report script](../../../scripts/first_read/schedule_report.py) repeats this comparison from the archived records.

### AWS M4

Stage with `python3 -I -B -S "$SRC/schedule_m4.py" --stage` from the private pbench directory. Preserve the returned digest. Transfer the staged directory and relative resource links to the existing M4 fallback workspace. Each variant has its own headers beside its executable. Leave `OS_TILES_DIR` unset. The scripts do not provision resources or extend a host rental.

Inside the serial queue on the 24 GiB M4, run `OS_CORE_QUEUE=1 python3 -I -B -S m4schedule/job.py --pin "$PIN" --index "$INDEX"` from that workspace, advancing from 0 through 23. Each launch checks previous results and refuses to overwrite prior attempts. A failed prediction, cache or memory check stops the screen. Replay a copy of the M4 plan and compact reports locally with `python3 -I -B -S scripts/first_read/schedule_m4_verify.py "$OUTPUT" --pin "$PIN"`. The M4 replay uses the sampled peaks in the reports.

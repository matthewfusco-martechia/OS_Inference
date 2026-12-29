# Pointwise convolution as an ordered projection

This is a synthetic rejection test on the M5 Pro. It changes no reader, default, cache or model. The only favorable outcome is a reason to test real packed projections later.

## What changes

The [original probe](../ProjectSquare/stage.py) supplies the untouched 16×32×16 rectangular control and the installed helper as a separate untimed oracle. The [candidate](point.metal) expresses a 64×64 projection as a spatial width of 64, a 1×1 convolution and 64 output channels. All 128 threads contribute to one cooperative FP32 destination. There are two K16 operations per loop, first channels 0–15 and then 16–31 of the repeated fixture. Multiplying a given row by a given output consumes the same BF16 words in the same source order. MPP can choose different internal rounding or reject the pipeline.

Both methods fill 8 KiB of threadgroup inputs once per dispatch tile, then repeatedly use the same two K16 panels. For channel k, row r, output c and panel s, the left index is 1024s + 16r + k. The candidate stores the right input at 1024s + 64k + c instead of 1024s + 16c + k. That transposition is timed. The control loads cooperative inputs. The convolution has ordinary threadgroup inputs, so its compiler may read them again at every step. Both arms must write every FP32 output. A kernel can lose even with the same matrix instruction throughput.

[Header checks](stage.py) include the [prior tensor and matmul SDK pins](../../scripts/first_read/project_collective_stage.py) and the public MPP umbrella, convolution declaration and implementation. In the reviewed SDK, MPPTensorOpsConvolution2d.h lines 22–43 specify NHWC/HWIO and full-threadgroup scope, lines 62–97 define multiply-accumulate and lines 133–169 expose the cooperative destination. Its implementation header lines 2743–2778 admit BF16 inputs in threadgroup memory with an FP32 cooperative destination, and lines 4681–4692 admit a rank-four store. The actual Metal 4 library and pipelines must compile under the registered run. The interface promises neither different issue hardware nor higher throughput. No private runtime entry point is called.

## What would count

For K=5,120 and 17,408, dispatch 2,048 and 512 threadgroups respectively. The original dyadic CPU oracle, cancellation patterns across K8 and K16 and dense mixed BF16 use eight distinct seeds. The latter two take their reference from the unchanged helper. The mixed digest must also match [collective-01](../../docs/prefill/project-cycle/evidence/collective-01). For each fixture run helper, control and candidate. A poisoned output is compared bitwise in full on every command, including timed commands. The cancellation fixture has a same-run oracle only. This compares final FP32 words, including signed zeros. It cannot establish intermediate equivalence on arbitrary operands.

The timed mixed pairs run AB BA BA AB BA AB AB BA, with A the rectangular control. A complete trial checks 262,144,000 words across 50 commands. A row records [K, fixture, method, words, digest, GPU ns, host ns]. Fixture IDs 0, 1, 2 and 3 are dyadic, cancellation, mixed and timed mixed. Methods 0, 1 and 2 are control, pointwise and oracle. The digest covers all eight unique reference tiles. The host checks every repetition. GPU intervals include preparation inside the kernel and the output store. Host intervals also include command construction, submission and completion. Compilation, input generation, poisoning and validation are outside both times.

Require ≥6 of 8 paired GPU wins on **each** K. In the pooled sample and separately in **both orders**, require faster GPU medians at both K, weighted candidate rate >32.84 useful TOP/s and weighted time cut >4.99%. For each arm compute rate per shape as 2 × 4096 × K × threadgroups divided by median GPU time. Weight inverse rates by 47,104 and 17,408, the K=5,120 projection columns and the equivalent down cost. Their proportions are the same for both lengths. The weighted cut compares these costs.

The [prior AC transfer](../ProjectFreshArchitecture/README.md) put 6.675 and 27.112 seconds in projections under an exclusive interval assumption. A 3% reduction in the [AC-02 current waits](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) would cost about 3.72% and 4.99% less projection time given unchanged remaining work. The [padded rates](../ProjectMixedOperands/README.md) would be about 32.84 and 32.77 TOP/s. We take the stricter screen at each step. The 60% original-baseline goal would require about 82.83 and 226.79 TOP/s if projections alone changed. **No measured wait savings follow from this arithmetic test.** Repeated operands omit fresh panel traffic, actual affine4 unpack, tail stores, fused SwiGLU, activation memory and synchronization across the reader. Before any whole-prompt trial require real-weight and intermediate parity with all those costs included, then separate checks of exact predictions, active state, quality and memory. Keep the intact route on any failure.

## Reproduce

From the research root, the portable tests need Python 3.11+, ProjectSquare and its existing pinned dependencies. For the optional dry checks set PB to the frozen source root. Only M5PackedSource.swift and M5AttentionNextSource.swift are read there. These steps neither compile nor create a stage.

~~~sh
D="$PWD/Research/ProjectPointwise"
python3 -I -B -S "$D/test_probe.py" -v
S="$PB/sourcem5attnl"
python3 -I -B -S "$D/test_probe.py" --source "$S" -v
python3 -I -B -S "$D/stage.py" --source "$S" --dry
~~~

Both dry and stage print manifest SHA-256 697f6b0ba6874c475659ea5cd4d83d55b2bff3c42d3d90f5f8d8a6367cbd7fd8 and Metal SHA-256 aa54bb5d1e379799212050423ded83e97c4409867c8ba4c0667798fadcf2c527. The generated Metal and compiler diagnostics stay private.

Only the coordinator may use an absent OUT under the existing exclusive M5 queue. Both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE must already be 1. Use the 48 GiB M5 Pro on AC, no swap-outs, unchanged reviewed SDK. The host build precedes registration. Metal compilation happens only inside the single-use trial.

~~~sh
python3 -I -B -S "$D/stage.py" --source "$S" --stage "$OUT"
bash "$OUT/build.sh"
PIN=$(python3 -I -B -S "$D/run.py" register "$OUT")
echo "$PIN"
python3 -I -B -S "$D/run.py" run "$OUT" --pin "$PIN"
~~~

Retain the registration externally before the run. Its records directory contains plan.json, trials.jsonl and clock.json. The run prints evidence_sha256 as SHA. A recorded device failure exits nonzero after the terminal JSON. Codes 21 and 22 designate Metal library and pipeline refusal, 24 a nonfinite control or output mismatch, 124 a timeout. Keep the verified prefix. Never retry a spent registration. A missing clock, corrupted stream, invalid controls, swap-out or power violation is unverified and ineligible. An earlier host build failure has no registered measurement.

Offline replay accepts only the records directory with the matching pins. No SDK or model is required.

~~~sh
python3 -I -B -S "$D/run.py" replay "$OUT/records" --pin "$PIN" --evidence "$SHA"
~~~

The Python equivalent is replay(folder, pin, evidence). A genuine stopped attempt returns complete=false, the terminal code, checked prefix and no rates. Replay validates the registered host's word-check receipts. It cannot independently observe device arithmetic.

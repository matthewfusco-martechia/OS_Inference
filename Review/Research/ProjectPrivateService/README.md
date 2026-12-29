# Project only the private ticket's last 32 hidden rows

This isolated G64 experiment targets absolute private service time on the M5 Pro. The proposed change runs **all prompt rows through every transformer layer**, including final normalization. Only the input to the untied vocabulary projection is shortened. The original binary and live schedulers are untouched. This folder contains no hardware result for the proposed change.

## Why the two private tickets differ

The [fixture generator](../../scripts/project/workload.py#L78) uses 128 prompt IDs at 8,192 and 160 at 32,704. It fills different amounts of text before the same ticket question. Both stop after the same seven IDs. Their prompt and active-state hashes differ. Keep them separate.

[diagnose.py](diagnose.py) checks the published files against fixed indexes, matches both warm binaries and the M5 Pro host, then reconstructs service as first visible text minus the actual inbox claim. Direct arrivals carry zero held and paused KV. Each run includes the common private preload, a verified reset and one measured request with zero reuse.

| Panel | Measured private input | Direct observations | Mean private service | Active rows after seven IDs | Allocated KV |
|---|---:|---:|---:|---:|---:|
| [8K warm](../../docs/prefill/project-cycle2/evidence/w-screen-8192-02/verified.json) | 128 | 4 | 182.211 ms | 134 | 22.5 MiB |
| [32K warm](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/verified.json) | 160 | 4 | 234.989 ms | 166 | 22.5 MiB |
| [8K service](../../docs/prefill/project-cycle2/evidence/s-screen-8192-01/verified.json) | 128 | 8 | 175.966 ms | 134 | 22.5 MiB |

The two warm panels used the same executable and protocol. Service grew by 29.0% alongside a 25% increase in input rows. Their timings include different launches, inputs and machine conditions. The separate service screen includes both evaluation policies. In its conventional idle arm the two evaluation intervals alone averaged 174.073 ms. The aggregate first wait contains transformer work, cache creation, the final head, argmax and synchronization. It cannot isolate their elapsed costs. The old measurements do not support attributing the whole difference, or an exact 243 ms mean, to the longer background.

The service reader at f14223154e73c4d9586515cda609b7d44890f64d uses ProjectReader.swift lines 174–190 and 835–919. The ordinary short tail requires an empty mapping, zero shared rows and capacity rounded to a multiple of 512. The 512 rows are physical capacity. MLX LM f718469, KVCache.swift lines 1462–1468 and 1579–1580, slices active keys and values to the offset. AttentionUtils.swift routes multi-row prefill through those active views. There is no 8K or 32K prompt-history attention for this ticket.

## A bounded piece of unnecessary work

Qwen3.swift lines 155–175 and 202–234 return normalized hidden rows and apply the untied lm_head to all of them. Only the last vocabulary row reaches argmax. Across all 16 previous 8K service measurements, the active MLX byte difference from admission to native buffers was exactly 62,488,580. This equals 512 × 46,080 bytes of KV, 128 × 151,936 × 2 bytes of BF16 logits and one four-byte scalar. This consistency check cannot independently identify allocations or their lifetime, or establish process peak savings.

The [26-row analysis](../ProjectShortLogits/README.md) is important here. The pinned mlx-swift 7ede4fd6 source, quantized.cpp lines 89–103, 832–859, 1076–1082, 1166–1213 and 1906–1937, predicts the following for a transposed affine4 head with K=5,120, N=151,936 and group size 64 on an eligible NAX machine. Below 13 rows the vector reduction changes. At 13–32 rows there is one 32-row tile. Reducing 26 to 13 buys no tile. At 128 and 160 rows the full head uses two or three 64-row tiles. The last 32 hidden rows remain a matrix operation. At least 4,748 nominal 32-column tiles enter the split-K heuristic even with one row tile, so split-K stays at one. K blocks remain 64 wide with FP32 accumulation. Changing the row tile can still change numerical behavior, so the full final BF16 vector is mandatory evidence. No measured kernel trace confirms the inferred dispatch.

| Input rows | Inferred head threadgroups, full to test | Logical logits bytes omitted | Logical head operations omitted | Fraction of all linear operations |
|---:|---:|---:|---:|---:|
| 128 | 4,748 → 2,374 | 27.820 MiB | 149.36 billion | 4.17% |
| 160 | 7,122 → 2,374 | 37.094 MiB | 199.15 billion | 4.45% |

The operations count credits multiply and add separately. It includes all 40 layers' seven linear projections and the head in the denominator, excluding attention, normalization, embedding and elementwise work. A three-tile 160-row projection has 192 row slots, with masked residual rows. Other quantized products choose their own split and reduction. No conclusion about a fixed amount of physical padding, bandwidth, latency or whole-request memory follows from these logical counts. All 40 layers and all 240 cache planes keep the original work and capacity.

## Exactness and measurement

[stage.py](stage.py) accepts the pinned project-private-service sibling and creates only a new disposable slot. It checks the seven dependency sources again at build time. The operator supplies the original pinned Release products. The collector independently binds the compiled binary. Dependency source pins alone cannot prove which object code was linked.

The conventional private evaluation remains [1,240] and the ring depth is two. A new OS_PROJECT_PRIVATE_HEAD switch selects full or tail32 within one service build. Absence leaves the existing service behavior. Both measured arms and all preloads use the same authority, admission, checkpoint lease, 512-row private allocation and callbacks. The original full nextTokenLogits remains the implementation of every preload, both agents and the full arm. Only an admitted, zero-share private call on the correct Qwen geometry can select tail32. It uses the model's own Qwen3ModelInner on the complete input, slices its last 32 normalized rows and calls the same QuantizedLinear leaf. It changes no module or parameter. Neither the sender nor any agent receives a chat tensor. Any first-use cost of that tile stays in the candidate measurement.

The preload and measured turn each check the actual final row supplied to greedy selection. All 151,936 BF16 words must be finite. A SHA-256 covers all 303,872 little-endian bytes including signed zeros. Only the digest crosses the reset. The live proof must equal the unmodified full reference in that process **before any callback**, and the replay requires one identical vector digest across all 16 processes at that length. The verification runs after evaluation and before conversion to native buffers. Its time stays in the service interval. The extra check_start_ns and check_end_ns clocks are included in views_and_scalar. These are digest comparisons of every word, with no tolerance or token-only shortcut. A mismatch, invalid shape or stale authorization fails the request. Keep the failed attempt and hold the candidate. Fall back to the existing service for subsequent independent work, with no in-place retry of a partially populated cache.

[study.py](study.py) reuses the [frozen service replay](../ProjectPathCheck/service.py), natural references, sender, sampler, lock, ACK and authorization controls. Per size, four blocks pair both variants at idle and under A's prefill with B waiting at 250, 1250, 1250 and 250 ms after open. Arm and load order are balanced. All 16 original full-head preloads remain charged in process time, with 112 separately counted IDs. The private clock includes all work after pickup to visible text. Scheduled and actual submission waits keep sender lateness and queueing. The single PROJECT_PRIVATE_HEAD marker adds checked vector identity, actual row geometry and proof clocks to the original warm and service fields.

Require 32 natural state matches, 560 delivered IDs at 8K or 504 at 32K, complete callbacks, the original seven chat IDs and both verified cache digests for the given size. The wrong 32K A answer remains a failure in all eight loaded observations. Require each of idle and loaded private service to save at least 3 ms on average and win at least three of four matched pairs on both private and submission clocks. Mean first callback, scheduled first text and submitted first text must all improve in each mode. All loaded interruptions must serve and resume during A prefill. Last output time may grow by at most 2% per mode. Require no increase in each maximum sampled resident, MLX peak, lifetime RSS and lifetime footprint, sampled peak below 12 GiB, zero missed polls and zero swapouts. Report the MLX active deltas separately. A measured_gate at 32K cannot advance the incorrect answer. Neither length establishes a p95 or release result. Simultaneous idle and busy improvements can even leave the busy-to-idle ratio unchanged.

## Reproduce

From the coordinator checkout. The optional Swift test uses a model-free BF16 fixture. The service dependency source check is read-only.

~~~bash
R=Research/ProjectPrivateService
BASE="$PWD/../project-private-service"
XCODE="$PWD/../qwen-prefill/Apps/BaselineBench/.build/xcode"
python3 -I -B -S "$R/diagnose.py"
python3 -I -B -S "$R/test.py" --base "$BASE" --xcode "$XCODE" --swift
~~~

Only the device owner should perform the following separately authorized steps. Use the [original setup](../ProjectPathCheck/SERVICE.md), a new private OUT and a fresh D per length, an approved Release tree, exclusive AC queue, original F, model M, tokenizer T and Python PY. Expected generated source SHA-256 is 01919d41e2a77d836b7d13ad3ce709acffc45cf73dde139297b306af7f0573a5.

~~~bash
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --xcode "$XCODE"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" head service
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --xcode "$XCODE" --check
N=8192
head_probe() {
    bash "$LOCK" "$PY" -I -B "$R/study.py" "$@" --native "$OUT" --tokenizer "$T" \
        --model "$M" --fixtures "$F" --binary "$OUT/.build/project/head/project-probe"
}
head_probe init "$D" --n "$N" --profile screen > "$D.begin"
pin=$(tail -1 "$D.begin")
for ((i=0;i<16;i++)); do
    head_probe run "$D" --pin "$pin" --index "$i" || exit 1
done
"$PY" -I -B "$R/study.py" seal "$D" "$D.sealed" --tokenizer "$T" --pin "$pin" > "$D.stamp"
"$PY" -I -B "$R/study.py" replay "$D.sealed" --tokenizer "$T" --stamp "$(tail -1 "$D.stamp")"
~~~

The first two launches are the full and candidate idle safety pair. Stop on mismatch, cancellation, process error or resource guard failure. Preserve private started markers and do not retry failed indices. Use partial with the original root, pin and tokenizer for completed observations. After an intact 8K safety review, register N=32704 separately with the same binary and new D. Compare neither arm to a different private prompt. A timing rejection stands independently at each length.

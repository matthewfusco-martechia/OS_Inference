# Two independent histories and one foreground chat

Can an authorized second agent reuse the first agent’s public rows **while a private question interrupts the first agent**? This diagnostic uses an opt-in Swift/C++ host based on the narrower OS_Inference project pilot. The ordinary app and CLI stay unchanged.

## What the switches do

| Sharing | Priority | Service |
| --- | --- | --- |
| Off | Off | Run agent A, agent B and chat serially, starting with empty state. |
| On | Off | Keep serial service. B may reuse a verified prefix after A publishes it. |
| Off | On | Answer privately while A is paused. Process B independently. |
| On | On | Answer during A, resume it and allow B to read only the authorized, compatible prefix. |

The two background tasks arrive together. A private synthetic ticket can arrive during the first prefill chunk or after predicted ID 8 or 20. The reader finishes a layer or drains the decode ring before switching. Only one GPU lane is active. The commands specify a simulated arrival point. They cannot demonstrate simultaneous app clients, signed application performance, persistence or tenant-level isolation.

The reader may share 6,144 of 8,192 or 30,660 of 32,704 tokens. The first equal token beyond that boundary belongs to the private suffix. An unrelated project, an edit before the boundary or a changed compute width disables publication and lookup. At 32K, two independent branches exceed the ordinary 2,560 MiB KV budget. An attempted B must defer without callbacks. Only after A finishes can the synthetic owner retire that slot, recheck the other state and retry B. This is an explicit owner policy for these experiments. It does not authorize general eviction. Total time includes failed work and cleanup. A 2,560-token foreground reserve is part of the background admission calculation.

## Registered workloads

* **smoke** uses six fresh controls, two loaded cases with 64 mandatory predictions per turn, one cancellation contract and five queues with ordinary stopping. Only the read-250 case covers all four switch combinations.
* **screen** pairs two types of projects, four combinations of arrival and chat length, and four switch settings. Ten fresh controls precede the 32 queues. The 1,024-ID ticket repeats only its own filler. The long and short inputs use the same answer key. Compare each queue only within its own workload.
* **safety** adds changed widths and edited documents. The retry contract cancels B after four ID callbacks, verifies the prior slot snapshots, retries B, then forgets the project and denies generation, audit and reset. It is limited to combinations that can retain both histories.
* **short-read**, **short-decode**, **long-read** and **long-decode** each require 100 matched idle and loaded pairs after six independent controls. Pair order reverses on every other trial. The read offsets permute 100 distinct delays from 50 to 1,436 ms. Generation uses 50 arrivals at each of two ordinals. Results by length and workload remain separate.

The 100-pair criterion is loaded p95 at most 1.10 times solo p95. The nearest-rank p95 is the 95th of 100 ordered observations. Chat latency starts at arrival and ends on the first visible token. A separate clock measures service through the final emitted ID. The process clock also includes loading, auditing and exit. A diagnostic ACK after reporting prevents the probe from exiting in the middle of a memory poll. The ACK takes place outside the user wait. Sampled residency may miss brief spikes, and it differs from the KV admission ledger.

## Build and capture

Use OS_Inference revision 17f588fd5390862e688b91859d83eeaf2ef7096e in the adjacent project-combined checkout. Set XCODE to the previously approved Release dependency directory, M to the registered Qwen3-14B-4bit-128K checkpoint, PY to the interpreter containing tokenizers 0.22.2, and LOCK to the host's exclusive benchmark launcher. Run these commands from the coordinator research checkout. The launcher's job includes the shared OS lock, free space, AC, memory pressure and idle GPU checks. The environment flags alone do not provide isolation.

~~~bash
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R=Research/ProjectCombinedCheck/study.py
F="$PWD/.build/fixtures"
T="$M/tokenizer.json"
P="$PWD/../project-combined/.build/project/combined/project-probe"
bash "$LOCK" bash ../project-combined/scripts/project/build.sh "$XCODE" combined combined
"$PY" -I -B scripts/project/workload.py --tokenizer "$T" --output "$F"
"$PY" -I -B Research/ProjectCombinedCheck/test_study.py "$T"
~~~

Reuse a prepared F if it already exists. The collector rebuilds the exact fixtures in memory and checks all files. Use a separate new D per workload, input length and repeat. Set N to 8192 or 32704. Choose a registered PROFILE above. Init checks the native source inventory and all ten model inputs.

~~~bash
bash "$LOCK" "$PY" -I -B "$R" init "$D" --tokenizer "$T" --model "$M" \
    --fixtures "$F" --binary "$P" --n "$N" --profile "$PROFILE"
# Save the printed SHA-256 separately as PIN. Run each zero-based I once, in order.
bash "$LOCK" "$PY" -I -B "$R" run "$D" --tokenizer "$T" --model "$M" \
    --fixtures "$F" --binary "$P" --pin "$PIN" --index "$I"
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
~~~

The collector will reject an attempt to overwrite a partial process. Retain the reason for any interruption and make a new registration for a new attempt. A missing sample remains a reported miss. Paired measurements with incomplete evidence cannot qualify a route.

## Independent replay

Preserve the printed archive digest as STAMP separately from OUT. The following command verifies the registered commands, observations, admission costs, callback order, all output IDs, active KV digests and the saved report. It requires the local tokenizer and research checkout with the original control evidence. No model tensors or hardware runners are used in replay.

~~~bash
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

Every loaded answer must match the corresponding fresh run. The first three original inputs are also checked against the earlier stop-aware pilot. The natural answer must be the exact forced prefix through its stop. Each active KV length equals prompt size plus the number of emitted IDs minus one. Full outputs and token clocks are retained for audit. A successful reproduction of a wrong answer is still a wrong answer.

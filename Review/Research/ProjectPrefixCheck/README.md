# Can B's earlier first ID survive a matched host check?

Use the 32,704-ID synthetic two-agent pilot. Only the second agent can use the
resident path. Keep A's first-ID wait as a negative control. A has unchanged
compute and reaches its first ID before either the foreground trigger or B.

## Why use separate processes?

The original bridge adds an execution suffix for resident attention. The lease
binds that execution into the owner scope. A live job must use the exact mapping
object, active owner, grant, width and complete 30,660-row match. Moving a mapping
between arms in one reader would break those checks. Preparing a kernel once
for multiple B turns would also change the cost of first use.

Every invocation starts empty with a new lease. In loaded runs A publishes
the granted rows, private chat interrupts A at decode ordinal 1 or 8, and B
runs once using the same authorized input as its matched partner. The stock
and resident mappings are independently produced. Every active history must
match the corresponding unshared control by digest, including public rows.
This verifies equal active content by the frozen hash protocol. No physical
mapping, grant, saved KV, or kernel warmup passes from one arm to the next.
Ordinary system and shader caches can still affect adjacent processes.

## Registration

The inputs are the original Orchard fixtures. Only in memory, rotate the 151
complete lines of B's private build notes left by 19, 61 or 101 lines and
replace its six-digit ticket. The rotations move 1,901, 1,861 and 1,843 IDs
respectively including the ticket changes. The tokenizer, script and Swift
loader independently bind the resulting prompt hashes. The whole public span,
the other two prompts, question, fact offsets, width 2,044, response format
and stop limit 64 stay fixed. B sees 2,043 live BF16 rows before the original
single-token prediction step. The original B answer is ineligible.

| Indices | Input | Job |
|---|---|---|
| 0–2 | 0, 1, 2 | Unshared direct B only. Stock scope and no prefix. |
| 3–5 | 0, 1, 2 | Loaded audits, ordinal 1, stock and resident words on the same inputs. |
| 6–9 | 0 | Ordinal 1. Stock, resident, resident, stock. |
| 10–13 | 1 | Ordinal 8. Resident, stock, stock, resident. |
| 14–17 | 2 | Ordinal 1. Stock, resident, resident, stock. |

One fresh process per index. Direct controls require all four B answers correct,
natural stopping, the exact private reservation, only slot 1 committed, final
active hash, owner denial and reader retirement. Each audit compares all
3,020,000,256 finite BF16 words in expanded K, V and attention output across
39 layers. Each loaded job must match the direct B IDs and complete active
digest and both previously frozen independent A and chat controls. A's
previous 32K task miss remains a miss. Never count a cross-ticket marker,
unsupported fallback, changed coverage or failed route as a successful probe.
The original unsupported-input fallback remains in the native code.

Preserve all six clean pairs and the original screen decision. Require
uninterrupted sampling under 12 GiB, AC and zero swap-outs. Require on-time
chat and actual native resumption. B must win 5/6 or better and save at least
3% of mean first-ID time. Both orders and every single-pair omission must
improve. B's visibility and completion, and the last completion, must all
improve. Allow at most 3% A and 10% intended chat deterioration.

Additionally scale each resident B wait by the matched stock A wait divided
by resident A wait. Compare the sum against the sum of stock B waits.
Require at least 3% adjusted saving and five adjusted wins. Adjusted savings
must remain positive for each order, trigger, input and single-pair omission.
Each input must improve unadjusted too. This is a conservative sensitivity
test under a proportional-host assumption. A and B have different workloads
and run at different times. A pass supports further study, with no attribution
of a specific GPU kernel gain and no release qualification. A failure stops
the transfer. Do not rerun a started case or discard a slow pair.

## Prior evidence and cost

The [previous screen](../../docs/prefill/project-cycle2/evidence/b-screen-32704-01/summary.json)
passed its original rule. The new CPU checker reproduces the independent
sensitivity calculation on that archive. B improved 5.10% raw and 0.0141%
scaled, with +2.75% and −2.44% by execution order after scaling. Unchanged A
improved 4.735%. These figures motivate the additional comparison and leave
the prior decision intact.

Under serial service with everything else fixed, B first-ID work occupies
4.578 of 61.128 stock seconds to last ID. Even removing this entire interval
saves at most 7.49% of that whole queue. The raw 233.5 ms difference alone
would save 0.38%. No fresh-read improvement follows. Prior screen processes
averaged 64.7 s including startup. Budget roughly 20–25 minutes for 18 processes
plus build and any queue delays. The inherited timeout per process is 640 s.

## Owner reproduction

Work from the coordinator checkout with the [original sender setup](../ProjectCombinedCheck/README.md).
Use the same interpreter PY, tokenizer T, registered checkpoint M, original fixture
directory F, exclusive launcher LOCK, Xcode Release directory XCODE, and pbench PB
containing sourcem5attnl. Use fresh, separate D and OUT directories. The sensitivity
source is optional for the tests and unused by the collector.

~~~bash
CHECK="$PWD/Research/ProjectPrefixCheck"
S="$(cd ../project-prefix-attention && pwd)"
test "$(git -C "$S" rev-parse HEAD)" = b57e65250a9781a417e0c9c75bb682ded8d4d2d4
R="$CHECK/check.py"
P="$S/.build/project/prefix-check-01/project-probe"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$PY" -I -B "$CHECK/test_check.py" --tokenizer "$T" --native "$S" --pbench "$PB" \
    --sensitivity ../project-quality2/Research/ProjectPrefixSensitivity/sensitivity.py
python3 -I -B -S "$CHECK/stage.py" --native "$S" --pbench "$PB" --dry
~~~

The stage generator recreates prefix-01 in memory and pins the prior manifest
388d72d46ef3948177f1c9534f84ede6799a43e34a42e8d798f0474a7dcc050a.
Only the generated interactive entry and build script change. The expected
prefix-check-01 manifest is
7c9d136c7a58fafadaf56e9e4c61043251d0fff9a7df261cb1c11551b0f7032b.
Stage to that new slot once. The original build and source files stay untouched.

~~~bash
python3 -I -B -S "$CHECK/stage.py" --native "$S" --pbench "$PB"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
bash "$LOCK" env CHECK="$CHECK" bash "$S/.build/project/prefix-check-01/build.sh" "$XCODE"
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n 32704 --profile cross --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
~~~

Save the printed PIN outside D. Keep each matched pair consecutive on the
same AC queue. Review the reported pair gaps. Use the existing single-job
launcher for each command. No scheduling changes or extra lock are needed.

~~~bash
for ((i=0;i<18;i++)); do
    bash "$LOCK" "$PY" -I -B "$R" run "$D" --index "$i" --pin "$PIN" --native "$S" \
        --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F" || break
done
"$PY" -I -B "$R" partial "$D" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
# Save STAMP separately and replay without weights.
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

The sealed report separates controls, audits, the original clean decision
under summary.screen and the additional comparison under summary.scaled.
Only summary.advance combines both. No raw prompt or KV payload is exported.

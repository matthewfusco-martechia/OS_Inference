# Receiver study inputs after a checkout move

[check.py](check.py) authenticates three existing 32K study paths against the frozen [Review tree](../../Review/Research). It runs no shell command, writes no stage, takes no lock and opens no executable or model weights. Every response keeps `can_launch=false`. Keep the separate supervisor, fixture, checkpoint, Release object and build checks.

## What has been checked

The coordinator independently passed the original tokenizer-based **parent** checks for Late Receiver, Shared Packed and the Warm Keys cancellation control. In-memory composition also reproduced all three registered stage digests from the original external inputs. These were offline checks. They confer no device permission, measured speedup or child-study result.

| Study | Planned processes | Generated files | Verified source inputs |
| --- | ---: | ---: | --- |
| [Late Receiver](../../Review/Research/ProjectLateReceiver/README.md) | 5 | 29 | Combined reader at `17f588f` |
| [Shared Packed](../../Review/Research/ProjectSharedPackedCheck/README.md) | 10 | 34 | Same combined tree and the seven pinned Swift files under `sourcem5attnl` |
| [Warm Keys](../../Review/Research/ProjectWarmKeys/README.md) | 1 control, then 16 screen | 41 | Same combined tree and warm reader at `a311ca2` |

The source checker requires the exact files. An export can be moved. The current checkout's native sources and the copy under Review both fail the combined inventory check. The two native inventories use different canonical encodings inherited from their original registrations.

## Receipt checks

Use Python 3.10 or later. All supplied paths must be absolute and physical. Commands below assume the checkout root. The default Receiver package is `Review/docs/prefill/project-cycle2/evidence/receiver-32704-01`. Until it is present, pass `--receiver /absolute/path/to/receiver-32704-01` to the tests, parents or replay. Point to the **package** with index, summary, verified report and data directory. The input location never supplies Python code.

```sh
python3 -I -B -S Research/ReceiverInputs/test_check.py
python3 -I -B -S Research/ReceiverInputs/check.py parents late
```

Without a tokenizer, `pins_only` checks the registered publications, raw file hashes and prerequisite links. Receiver's index SHA-256 is `748cbb2811061792868894c6a371cc7904c0518c39ee5d58a9ce7234d481cab0`. Its plan is `1fe8f65330b1f8f2f4bc1d2a87f9946a5300986527a1de703a42388956900cac` and its evidence seal is `9518083bb80226f84f9022d810a01917f8deeea55b84caed574af09f3fe31b6c`. No parent eligibility is awarded for a hash match alone.

Use the registered offline Python environment with `tokenizers==0.22.2` and the original tokenizer file for full replay. Keep the existing dictionary dependency available for Packed's earlier scored station controls. The frozen parent functions rebuild their respective controls and reject failed prerequisites. Look for `parents_replayed=true` and `parent_eligibility_verified=true`.

```sh
"$PYTHON" -I -B Research/ReceiverInputs/check.py parents late --tokenizer "$TOKENIZER"
"$PYTHON" -I -B Research/ReceiverInputs/check.py parents packed --tokenizer "$TOKENIZER"
"$PYTHON" -I -B Research/ReceiverInputs/check.py parents warm-control --tokenizer "$TOKENIZER"
```

All three require the 14-process Shared Keys study and both directions of the five-process Receiver study, including 126 matched predictions, six matched active states and eight cancelled deliveries. Late requires the distinguishing digit and its feedback boundary. Packed additionally requires K32-02 and the complete FastK32-02. The first failed FastK32 attempt stays excluded. Warm Keys replays the published G64 screen and preserves its earlier wrong answer.

Before a Warm Keys screen, supply the sealed **data directory** of the new cancellation control, its two externally retained pins and the separately checked binary digest for the proposed screen. The screen and control must use the same dedicated K32 executable. A declared digest is only an identity comparison. This module never inspects the executable.

```sh
"$PYTHON" -I -B Research/ReceiverInputs/check.py parents warm-screen --tokenizer "$TOKENIZER" \
  --control "$CONTROL" "$CONTROL_PIN" "$CONTROL_SEAL" --candidate "$BINARY_SHA256"
```

## In-memory source checks

Each command calls the original pinned generator's `compose` function and verifies the generated file map and full manifest digest. Supply the original paths or byte-exact exports. No assumed sibling path or fallback is used.

```sh
python3 -I -B -S Research/ReceiverInputs/check.py sources late --combined "$COMBINED"
python3 -I -B -S Research/ReceiverInputs/check.py sources packed --combined "$COMBINED" --pbench "$PBENCH"
python3 -I -B -S Research/ReceiverInputs/check.py sources warm-control --combined "$COMBINED" --warm "$WARM"
```

## After independent collection

Supply the exact sealed child **data directory** and independently retained hashes. Never point to a private attempt directory. For a Warm Keys screen, the binary identity is also read from its pinned plan. An optional `--candidate` must agree.

```sh
"$PYTHON" -I -B Research/ReceiverInputs/check.py replay late --tokenizer "$TOKENIZER" \
  --receipt "$DATA" "$PIN" "$SEAL"
"$PYTHON" -I -B Research/ReceiverInputs/check.py replay packed --tokenizer "$TOKENIZER" \
  --receipt "$DATA" "$PIN" "$SEAL"
"$PYTHON" -I -B Research/ReceiverInputs/check.py replay warm-control --tokenizer "$TOKENIZER" \
  --receipt "$CONTROL" "$CONTROL_PIN" "$CONTROL_SEAL"
"$PYTHON" -I -B Research/ReceiverInputs/check.py replay warm-screen --tokenizer "$TOKENIZER" \
  --control "$CONTROL" "$CONTROL_PIN" "$CONTROL_SEAL" --receipt "$DATA" "$PIN" "$SEAL"
```

Exit 2 rejects missing, stale or unverifiable input. Exit 1 preserves a replayed stop, performance miss or service-window miss. A stopped Late or Packed result retains its first failed index. Warm replay requires complete sealed results. Preserve partial attempts separately. Exit 0 indicates success only for the requested check. Nothing here qualifies p95, release or a live launch.

The tests use small synthetic receipts, altered identities and the public Review dependencies. Before Receiver publication one optional check skips unless `--receiver` is supplied. The tests simulate delegation to the original verifiers without using a model or the tokenizer. The separate coordinator checks above exercised the real parent verifiers and source generators.

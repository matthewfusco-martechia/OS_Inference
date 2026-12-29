# A veto before choosing a fresh reader

**No current optimization can advance.** This is a read-only supplement to
[AdaptiveDispatch](../ProjectAdaptiveDispatch/Policy.cpp) and the
[existing launcher](../ProjectAdaptiveLaunch/launch.py). The former's
Compare is a proposal for a bounded offline replay. It can pass when both
arms give the same wrong reply. The policy does not observe free pages.
Its direct C++ callers can also supply a higher ceiling than
[the Python bridge](../ProjectAdaptiveLaunch/native.py) accepts.
[LiveBudget](../ProjectLiveBudget/README.md) separately measures a paused
natural-stop child. [LiveAdmission](../ProjectLiveAdmission/README.md)
owns project grants and branches. Neither establishes eligibility for
the two fresh, forced-64 AC-02 routes.

Use [review](ReadyRoute.h) before choosing an arm, consuming anything,
preparing a command or touching a cache. It calls the actual native policy
again on the supplied immutable snapshot. There is no launch action.

| Result | Meaning at this boundary |
|---|---|
| Reject | No usable proof. End this attempt. Includes missing bounds, stale leases, unconfirmed fallback, bad identities, a changed model, reuse and unsupported geometry. |
| Defer | Pressure, stale availability sample, swap-outs or insufficient capacity. Start neither process. |
| ReviewExisting | The optimization is ineligible. Return to the ordinary policy for a separate check. No reader has started. This grants neither the reference nor MLX permission to run. |

If the inherited policy already fails without confirming **both** ledgers,
keep the more restrictive refusal. After its Compare, test stock safety
first. Only if that fits may a shortage specific to the alternative return
ReviewExisting. Registration drift or bad scores cannot hide a memory
shortfall. This hook neither replaces nor disables ordinary independent
stock and MLX routes. No automatic second attempt is allowed after start.

## Inputs and limits

* The owner must already hold the serialized device and trusted loaded
  reader contract, with no mutation, reservations on both arms and verified
  descriptors as in [BoundedRoute](../ProjectBoundedRoute/README.md).
  A newly started CLI or a file-cache hit supplies no loaded contract.
  The child and any reader with another source, workload or process
  lifetime still need separate review.
* Regenerate [Cards.h](Cards.h) against the AC-02 catalog stamp, summary,
  plan and all 16 physical timing tickets. Exclude four diagnostic jobs.
  Bind slot, arm, binary, prompt digest, generation, request, primary and
  alternative route keys. Retain the original model, tokenizer, YaRN4
  execution profile, 48 GiB M5 Pro on AC, zero history, affine4 G64 K/V,
  page size, exact chunk widths and CLI pitches. A declaration in the
  archive cannot attest current hardware. The trusted caller rechecks
  measurements, lease ownership and publication epoch at selection.
* A positive independently verified unbacked allowance and nonzero
  headroom are both mandatory. Compare each mutually exclusive native
  total plus headroom with the owner's ceiling, strictly below 12 GiB.
  The total includes fixed costs, MODEL, other owners, scratch, the
  physical KV and protected chat exactly once. Preserve the independent
  2,560 MiB KV cap. The observation before prompt KV must fit within
  MODEL plus FIXED. Never add a process sample to the mappings.
* In addition require enough reported free 16 KiB pages **and** secured
  bytes for all that demand. A separate owner certificate for an entire
  already secured, non-evictable MODEL charge may name its exact backing
  ID to reduce only incremental demand. It must cover 8,307,916,800 B in
  one common charge. Otherwise leave modelBacking zero and assume no
  credit. Retaining a descriptor, observing RSS or mapping a file supplies
  no such credit. This conservative test may reject a workable run.
* Grab the sample after both leases begin. At decision time require age
  at most 500 ms, pressure percentage at least 32 and no new swap-outs.
  A sample is a veto only. It cannot establish a hard reservation. No
  genuine provider of those upper bounds is supplied. Unknown means stop.
* The complete paired panel is the quality unit. Both timed arms need
  exact replies, complete fields and same-request active-state checks.
  A matching answer on one document cannot narrow the authorized panel.
  A selected review epoch, stamp or summary that changes or expires makes
  the optimization ineligible. Expired underlying memory leases reject.

[review.py](review.py) provides the portable reference and an optional
single-use callback. Supply boundary(ctx, index, policy, snapshot_owner,
clock) in the policy position of the existing attempt, using the same
owner, clock and physical slot. The window must be a trusted, independently
bound observation, never user input. The wrapper stops on the **first**
policy call, before driver preparation and the later check after
consumption. The native helper can be called again immediately
before mutation but cannot authorize it. No original source is patched.
The caller must keep the source inventory and generation fixed throughout.
The Python wrapper rejects duplicate calls and changed snapshots.

## What the archived attempts establish

[DeviceDecision](../ProjectDeviceDecision/README.md) authenticates both
successful and stopped attempts using their individual receipts.
The [AC timing arms](../../docs/prefill/project-cycle2/evidence/ac-02/summary.json)
won four pairs each. Strict replies were 2/4 for m5extended at 8K and
0/4 for m5attnl at 32K. Neither has any same-request active proof pairs
in those timing binaries. No live release can follow from an old AC slot.
The K32 success uses different arithmetic and reached 3/4.
[FastFailure](../ProjectFastFailure/README.md) documents the earlier
failed verification at index 7 on the same registration. Its exit code
cannot qualify that attempt. Neither K32 receipt, shared jobs, smaller
pitches, natural stops nor [matrix-only studies](../ProjectDeviceMatrix/README.md)
can repair AC eligibility. Another attempt requires independent review.

[report.json](report.json) uses deliberately invented owner data, 128 MiB
headroom and no credit. At 32K stock demand is 11,862,065,152 B and the
alternative needs 12,130,500,608 B. One byte short of the former defers.
One byte short only of the latter returns ReviewExisting. Full fit still
fails quality and state. These are checks of decision boundaries, with no
measurement, allocation, launch or performance claim.

## Reproduce

Public packet, Python 3.10+ standard library. The tests exercise the
original attempt on every timing slot using synthetic leases and an
emulated initial Compare. No consumer, executable, compiler or device is
called. The generator checks the native source chain and original
launcher dependencies plus the reviewed catalog subset.

~~~sh
D=Research/ProjectReadyRoute
python3 -I -B -S "$D/test_ready.py" -v
python3 -I -B -S "$D/review.py" --header | cmp - "$D/Cards.h"
python3 -I -B -S "$D/review.py" | cmp - "$D/report.json"
~~~

Separately, the coordinator can link [test.cpp](test.cpp) to the original
native policy and planner in a disposable CPU-only location. Set OUT to
an empty temporary directory.

The coordinator compiled the frozen sources with Apple clang 21.0.0
(clang-2100.4.1.1) using these warnings and C++17. The CPU fixture returned
`ReadyRoute checks=640 slots=16 dispatch=0`. This checks the original
native policy with simulated measurements. No reader launched.

| File | Tested SHA-256 |
|---|---|
| test.cpp | `368c4a28ab77f60fb9a35a23f7a691dab7303721bb485becbe89f426987ab81e` |
| Cards.h | `939c11eeab86abea99f7e427cd02f1597427abfe4b3ba5e6809704c960b2320b` |
| ReadyRoute.h | `7be23ffcb4c515965fd17bb9e70442971007560be1e24434c8434de2728664e8` |

~~~sh
R=Research
D="$R/ProjectReadyRoute"
E=Sources/OscillaEngine
c++ -std=c++17 -Wall -Wextra -Werror -pedantic \
  -I"$R/ProjectAdaptiveDispatch" -I"$R/ProjectRouteEvidence" \
  -I"$R/ProjectAdmissionMetrics" -I"$R/ProjectMemoryEnvelope" -I"$E/include" \
  "$D/test.cpp" "$R/ProjectAdaptiveDispatch/Policy.cpp" \
  "$R/ProjectAdmissionMetrics/AdmissionMetrics.cpp" \
  "$R/ProjectMemoryEnvelope/MemoryEnvelope.cpp" "$E/ProjectBudget.cpp" \
  -o "$OUT/ready-route" && "$OUT/ready-route"
~~~

# Combined two-agent screen

Use the isolated research command on the frozen ProjectSession fixture and
checkpoint. This host never opens an archive. No public API or default route
selects the experiment. The two arguments for sharing and priority each
accept only 0 or 1.

## Offline checks

```bash
cat Research/ProjectSession/CombinedPlan.swift tests/project/CombinedPlanTests.swift |
    swift -module-cache-path "$PWD/.build/combined-logic/modules" -DOS_PROJECT_COMBINED -

mkdir -p .build
clang++ -std=c++17 -DOS_PROJECT_COMBINED -I Research/ProjectSession \
    -I Sources/OscillaEngine -I Sources/OscillaEngine/include \
    tests/project/CombinedResumeTests.cpp Sources/OscillaEngine/{Engine,ProjectPrefix}.cpp \
    -o .build/combined-resume-check
.build/combined-resume-check
```

The first program checks the registered CLI and 16 KiB page arithmetic.
The second uses deterministic CPU feedback and checks callback order and
suffix positions at both resume ordinals. Shared-offset tests exercise the
engine directly with a synthetic prefix length. Only the zero-prefix tests
exercise the new bridge. Neither program establishes real model parity,
memory safety under device pressure, scheduling performance or answer quality.

## Registered live commands

The queue owner builds the isolated binary and runs one fresh process per
command. Set OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1 and OSCILLA_MODEL_DIR to
the pinned local environment. Leave OS_RESEARCH_ARCHIVE and
OS_PROBE_TIMING_ONLY unset. Use the full original workload, including both
agents and chat_short, even for an isolated control.

```bash
bash scripts/project/build.sh "$XCODE" combined combined
probe=.build/project/combined/project-probe
"$probe" "$FIXTURES" 8192 combined solo natural 0 0 alone chat_short
"$probe" "$FIXTURES" 8192 combined loaded natural 1 1 read-250 agent_a agent_b chat_short
"$probe" "$FIXTURES" 32704 combined split forced 0 1 decode-8 agent_a unrelated chat_long
"$probe" "$FIXTURES" 8192 combined proof natural 1 1 contract agent_a agent_b chat_short
```

These commands illustrate the argument order. Register the full set of
runs before inspecting output. The independent driver owns the run label,
order, power, immutable artifacts, overall wall clock and process sampling.
OS_PROJECT_COMBINED_ACK=1 requests a final ASCII ready line after all JSON
rows. Send a single lowercase x or close stdin within five seconds. The
session remains live through the receipt. A contract run has already
revoked the reader at that point.

| Argument | Values |
| --- | --- |
| Prompt size | 8192 or 32704 |
| Run | 1–64 ASCII letters, digits, underscores or hyphens |
| Output | forced for 64 IDs or natural through 151643, 151645 or ID 64 |
| Share | 1 permits a fully matching, authorized, immutable public mapping |
| Priority | 1 permits exactly one private ticket while A is paused |
| Arrival | read-50 through read-1450 in whole milliseconds, decode-8 or decode-20 |
| Agent B | agent_b, unrelated, changed_width or edit_before |
| Private ticket | chat_short or chat_long |

The alone mode requires both switches off and one case. The contract
mode requires natural, agent_a, agent_b and chat_short. It runs all four
combinations at 8192 and both priority settings with sharing at 32704.

## Isolation and timing

* The fixed synthetic grant maps A to slot 0, B to slot 1 and the private
  support ticket to slot 2. The Willow fixtures retain their provenance and
  receive zero shared rows. The unrelated input represents another prompt
  under this narrowly scoped synthetic grant. It does not establish a
  cross-account sharing policy. A separate foreign account is rejected
  before the first callback. Longer chat repeats only the original
  chat_short filler at indices 32 through 63 before that same span, to reach
  1024 tokens. Its ID hash uses compact JSON with one LF.
* Both agents arrive at the first call. Share enables creation only for
  agent_a and agent_b with verified full public equality. Width, edit and
  project mismatches receive separate histories. Under pressure the host
  observes the reader reject B, checks all previous active rows, explicitly
  retires completed A and retries B. It includes the real work in the times
  and records A's delivered result separately from the retained map.
* Priority polls the existing lazy graph after incoming K/V for blocks 1
  through 39 in the first chunk. The first synchronized poll at or after
  arrival must dispatch chat. Missing that window fails the trial. Decode
  requests arrive at the exact callback for ordinal 8 or 20 before EOS.
  The controller caps submissions, returns from the native decoder, serves
  chat and resumes at the original positions using the held last prediction.
  The charged paused reservation remains live through service. FIFO waits
  for both agents.
* Every emitted ID has an absolute monotonic timestamp. The final audit is
  a separate duration. The end of each call includes the first active digest,
  and done_ns includes deferrals and retries. Peak MLX memory is cumulative
  at each event end. Neither the reserved KV ledger nor that high-water mark
  can substitute for an independent process footprint trace.
* A contract cancels B after four IDs, rechecks every committed slot, retries
  and verifies its initial four IDs. The final map precedes an irreversible
  in-memory revoke against a test-only removal callback. Further generate,
  audit and reset calls must all be rejected. This exercises no stored keys
  or files. A nonzero exit is a failed run even if output was received.

Require all equivalent direct and loaded IDs and active digests to match.
Compare forced and natural outputs only up to and including the natural stop.
Report private state retention, release, cancellation and service times
separately. Two standalone examples cannot qualify a latency percentile.

# Seven packed projections in the two-agent pilot

This isolated experiment asks whether one MLX matrix substitution helps both a new project and an agent reading its own suffix after a full project hit. The parent is `9f17222ff54424e67bccfbd1bca74d44f76f4cf0`. A single new executable runs both arms. No source under the app, package, engine or original pilot changes. Default behavior uses ordinary MLX.

## CPU checks

Use Python 3.9+, the Swift interpreter and a local Git clone containing the [original pilot](https://github.com/matthewfusco-martechia/OS_Inference/commit/9f17222ff54424e67bccfbd1bca74d44f76f4cf0).

The original 38-file pilot and the integrated 45-file reader have different source identities. The original test passed on the performance branch and correctly refused the newer reader on development. To reproduce the historical transformation on both branches, the test reads the 38 original files from local Git into an isolated temporary directory, verifies their complete digest and checks all seven generated outputs. It also checks that one changed byte invalidates the source. On the known integrated tree it requires the ordinary staging command to reject the current reader before and after the fixture. Unknown reader revisions fail the test. No model, build, checkout change or network connection is needed for the Python tests.

The original pilot ID and generated output digest remain fixed. The newer reader cannot run this historical experiment. The build instructions below apply only to the original pilot.

```sh
P=Research/ProjectPacked
python3 -I -B -S "$P/test_packed.py"
python3 -I -B -S tests/project/check_interactive_test.py
mkdir -p .build/project-packed-cpu/modules
cat Apps/BaselineBench/Sources/OscillaSessionKit/ProjectPlan.swift \
  "$P/PackedSchedule.swift" "$P/ScheduleTests.swift" |
  swift -swift-version 5 -module-cache-path "$PWD/.build/project-packed-cpu/modules" -
```

These cover both lengths, the unarmed and armed schedules, an interrupted graph, nested attempts, changed widths and grants, missing and repeated products, source drift, timing errors, foreign KV and invalid receipts. They cannot establish compiler compatibility with MLX, Metal numerical parity, or speed.

## Stage and build

Use the controller's single local device lock. `PBENCH` is the existing private scratch root, and `XCODE` the same Xcode build directory as the registered interactive pilot. Use the measured 48 GiB Apple M5 Pro and the same pinned Release MLX objects, synthetic fixture tree and aligned 4-bit 14B checkpoint. This stage copies exactly two files from `$PBENCH/sourcem5extended`. It does not access the model.

```sh
P=Research/ProjectPacked
NAME=packed-01
python3 -I -B -S "$P/stage.py" --pbench "$PBENCH" --name "$NAME"
OUT=.build/project/$NAME
bash "$OUT/build.sh" "$XCODE"
python3 -I -B -S "$P/stage.py" --check --name "$NAME"
shasum -a 256 "$OUT/manifest.json" "$OUT/project-probe" "$P/replay.py"
```

Use a fresh name on each attempt. The stage checks 38 parent source files. The generated build script verifies the staged bytes again before using the original interactive compile and link recipe. Record the manifest, executable and replay hashes, MLX checkout and object identity, device, OS and AC status in the controller's registration before measuring. The script retains the parent's MLX-Swift-LM checkout check. Checkout names alone do not authenticate prebuilt objects.

| Required private generated source | SHA-256 |
| --- | --- |
| M5Packed.swift | `2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f` |
| M5PackedSource.swift | `af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b` |

These are the dynamic column-width wrapper and staged NAX Metal sources from the seven-role experiment. The original gate/up-only wrapper assumes 272 output tiles and would address the narrower projections incorrectly. The stage refuses absent or changed dependencies. No generated third-party header goes in the repository. A generated kernel can still fail on a different compiler or MLX runtime. Preserve the failure, then run the original build independently if necessary. Never rerun a partially applied forward against the same cache.

## Paired runs

Use the [unchanged pilot](../../tests/project/Interactive.md) and external controller with exclusive access, idle and power gates, the same footprint sampling, no swap-outs, and the original reservation and admission checks. The environment variables below assert queue ownership. They acquire no lock. Run each invocation in its own process. The ordinary probe accepts the original arguments.

```sh
N=8192
LABEL=p7-8-a-stock
ARM=stock
VALUE=1
MODE=decode
FLAG=0
# Use unique private log destinations for every invocation.
OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OSCILLA_MODEL_DIR="$MODEL" OS_PROJECT_PACKED=$FLAG \
  "$OUT/project-probe" "$FIXTURES" "$N" interactive "$LABEL" "$MODE" "$VALUE" \
  >"$TRACE" 2>"$ERR"
python3 -I -B -S "$P/replay.py" "$TRACE" --stderr "$ERR" \
  --refs "$EVIDENCE/stop-$N" --run "$LABEL" --n "$N" --mode "$MODE" --value "$VALUE" --arm "$ARM"
```

Use `FLAG=1` with `ARM=packed`. Unset or zero selects stock. Other values are invalid. Keep `OS_PROJECT_COMBINED_ACK` unset for the example. If the controller sets it to 1, answer the ready line exactly as in the pilot, retain it in the trace, wait for successful exit and use `--ack`. The telemetry marker appears on stderr **after** ACK and revocation. Read both pipes through EOF.

Pre-register at least stock/packed then packed/stock at each of 8192 and 32704, preserving both order positions and all failures. Use `decode 1` for the zero-reuse comparison. The private producer cannot submit before A's first ID. Check where it actually ran and report any spillover into B. Use a separate paired `deadline 250` condition to test interruptions and `alone 0` for foreground-only overhead. Keep the original pilot as an additional control if estimating observer cost. Include first-use kernel compilation in the timed interval and report first pairs separately. Do not choose a winning order, drop a deferred turn, or combine unlike arrival phases into a speed claim.

## Route and receipts

The original public fixtures are `<N>/agent_a.json`, `agent_b.json` and `chat_short.json`. Only the lease-bound interactive reader can receive this adapter. A packed reader appends `-p7-v1-<N>` to its execution profile before opening the lease. Account and project continue to define the live owner. The model and execution profile enter the archive binding. The trial permits no archive. The existing checkpoint fingerprint, public prefix, scope checks, grants, admission, cancellation, polling and publication remain in force.

The switch selects only affine4 group-64 products on BF16 inputs in layers 0–38, ordered gate, up, down, Q, O, K, V. Use `naxlocal64` except `nax64` for Q at 8K and O at 32K. This long case uses the older projection-only recipe. It does not use the contiguous-history resident attention or fused gate/up route. The model still owns RoPE, K/V handling, SwiGLU, layer 39 and the final single-token prediction. C++ decode is unchanged. A window is armed only while constructing one admitted multi-row graph. All 273 distinct slots must be visited once before dismissal. Neither the original callback path nor layer polling runs with an armed window. Stock installs no replacements. Unsupported hardware falls back to stock with a rejected candidate receipt. Incompatible model geometry, unexpected dispatches or interrupted attempts cannot count as successful candidates.

| Input | New A, reused rows | Shared B, reused rows | A chunk rows | B chunk rows | Packed A / B calls |
| --- | ---: | ---: | --- | --- | ---: |
| 8192 | 0 | 6144 | 3 × 2048, 2047 | 2047 | 1092 / 273 |
| 32704 | 0 | 30660 | 15 × 2044, 2043 | 2043 | 4368 / 273 |

The 128/160-row chat always uses the original short path. All jobs include one host timestamp after the existing prediction read. The probe adds no GPU waits or layer clocks. Stdout stays compatible with the original verifier. The single `PROJECT_PACKED` stderr record binds the run, mode, value, length, route, fallback, profile, selection and job counters. `chunk_rows` lists actual explicit multi-row graphs. `processed_rows` includes the final prompt token. `prefix_rows` counts public rows used, including freshly created rows. Each active row is 46,080 logical bytes. `allocated_bytes` is total committed KV at job completion, with padding. It is neither per-slot attribution nor process footprint.

Replay invokes the pinned pilot verifier and requires exact IDs through natural stop, all active-cache digests and final branches against the independent stop controls. It checks activation counts, queued and pickup clocks, relay dispositions and visible callbacks. A's pickup-to-prediction measures a true zero-hit read with project creation. B's pickup-to-prediction isolates one suffix. Its queue-to-visible time also includes earlier work. Report chat separately. Matching the 32K A reference preserves a known wrong answer. Natural stops provide no evidence about later forced IDs.

Require both lengths, all three jobs, exact cache and output parity, successful revocation, complete sampler coverage, under 12 GiB sampled process peak and no swap-outs before considering an extension. Check foreground latency, deferrals and the full project makespan alongside paired A and B waits. Keep the option off pending broader controls. Most historical gain came from using a newer staged MLX routine. These two arms test the complete substitution and cannot assign its effect to loader or tile ordering alone.

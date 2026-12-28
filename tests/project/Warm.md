# Equal private preload and bounded decode overlap

The isolated warm host uses the same registered inputs, one reader and one serial
lane. Every measured run starts in its own process. It first rejects a foreign
owner. Both idle and loaded trials then run the same private chat_short once
in slot 2, without any project access. The preload must reproduce the natural
05 predictions and active-cache SHA-256. It uses 512 rows, or 22.5 MiB of
allocated KV. A reset, GPU synchronization, MLX cache clear and empty-slot
audit precede the new inbox and grants. The first measured admission must
report zero held bytes. The original 2560 MiB KV limit and reserve apply.

This warms the model and dispatches used by a private chat. Background work
can still warm or evict data, especially on a late arrival. Retain the
separate cold controls. Keep admission, callback and delivery clocks in the
measured trial. The preload cost matters for a startup comparison.

## Offline checks

    bash tests/project/check_warm.sh --evidence ../project-session/docs/prefill/project-cycle/evidence

Omitting --evidence uses invented IDs and digests. Both options use synthetic
clocks, synthetic memory data, a fake C++ device and a Swift interpreter
test of the private C layout. These tests measure no device performance.

## Supervised device trial

Build once in the research worktree with the registered Release dependencies.
Run under the existing exclusive queue. Use the same ring choice for the
matching idle control and the loaded trial.

    bash scripts/project/build.sh "$XCODE" warm warm
    exe=.build/project/warm/project-probe
    export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OSCILLA_MODEL_DIR="$MODEL"
    export OS_PROJECT_COMBINED_ACK=1 OS_PROJECT_WARM=1 OS_PROJECT_WARM_RING=two
    "$exe" "$FIXTURES" 8192 interactive idle01 alone 0
    "$exe" "$FIXTURES" 8192 interactive load01 decode 8

Select OS_PROJECT_WARM_RING=one for the narrower feedback window. Other
valid trials include 32704 and deadline in integer milliseconds. Absence
of both warm variables preserves the ordinary cold command. Half-specified
warm flags, unsupported values and a missing receipt handshake fail closed.

The collector reads the usual JSON and ready line, samples memory and
acknowledges with x or EOF within five seconds. Require a successful exit.
Only after acknowledgement and lease revocation does stderr receive exactly
one PROJECT_WARM record. To replay raw stdout and stderr, run

    python3 -I -B -S tests/project/check_warm.py trace.jsonl --ack --warm trace.stderr \
      --refs ../project-session/docs/prefill/project-cycle/evidence/stop-8192 \
      --run load01 --ring two

The parsed harness entry is verify(row, refs, run, warm, ring). Pass the
registered [A, B, chat_short] controls and the result of parse(stderr_bytes).
The verifier checks the pinned natural responses even for the known 32K A
answer miss. Parity with that result cannot establish answer correctness.

## Reading the measurements

All *_ns clocks are absolute monotonic nanoseconds. Preload start through
end includes the short generation. Reset also includes auditing and cleanup.
Before is taken after the reset and grant setup, before the measured clock.
After follows the result audit. Peak MLX bytes before cover load and preload.
The host resets that counter immediately before the measured run. Peak MLX
bytes after must agree with stdout. Active and cached bytes are snapshots.
Darwin resident and physical-footprint peaks are lifetime high-water marks
up to each snapshot, with no reset. Clean mapped pages may contribute to
resident memory while carrying little footprint charge. These quantities
cannot be added together or subtracted to infer a request-only RSS peak.

Depth one applies to the initial native segment of each agent whose inbox
still accepts tickets after the layer-40 poll. This includes B if its inbox
opens even after A served the sole foreground request. A prompt pickup
already closed that agent's window. Every resumed segment uses depth two.
The native max_inflight counter records the most submissions awaiting an
explicit wait. It does not measure simultaneous GPU execution. A depth-two
ring can submit a final unused prediction on natural stop. A depth-one
interruption must drain exactly at the requested callback, resume from the
same seed, and match the independent natural IDs and active KV.

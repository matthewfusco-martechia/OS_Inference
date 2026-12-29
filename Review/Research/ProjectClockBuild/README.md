# Reproducible build and process ownership for the three-engine clock study

Use [the observer](../ProjectBackendObserver/README.md) for policy, [the scorecard](../ProjectClockAccuracy/README.md) for answer scoring and [the overlays](../ProjectBackendClocks/README.md) for the child interfaces. This optional operator tool links two independent executables. The MLX-LM adapter remains a digest-checked Python source. It uses only previously seen prompts. No service or default engine route changes.

## What the build verifies

The builder stages the clock overlay next to the unmodified prompt reader, recompiles six native units and the Swift session, and links the CLI with the 21 standard dependency objects. It omits the old engine object. The llama.cpp adapter uses the matching headers and pinned dynamic libraries. No network, dependency resolver or new model download runs inside the builder. Its private input receipt includes settings, dependencies, stage and every source digest. A second receipt binds the new object hashes and observed dynamic links. The final manifest binds the two executable hashes to both receipts. Toolchain and dynamic library identity checks supplement the runtime checkpoint inventory.

These are instrumented binaries. Do not exchange their timings with uninstrumented controls or bind them to an optimized deployment profile. The archived data allow independent replay of outcomes. Rebuilding requires the pinned native workspace and binary dependencies kept separately from the public review. The local receipt identifies this build and cannot prove that another machine reproduced its object code.

## Offline tests

Run from the research or Review root with Python 3.10 or newer. The default suite uses inert test workers and a mock process watcher. It covers a worker that exits immediately after spawning the relay, a rejected announcement and successful PID and descriptor preservation for all three engine labels. It never opens a model. On the authorized Mac, append `--process` to check kernel exit notifications, a live approval through exec, parent mismatch and cleanup of isolated test children with the same user. These last tests require permission to inspect those test processes with /bin/ps.

~~~sh
python3 -I -B -S Research/ProjectClockBuild/test_guard.py -v
python3 -I -B -S Research/ProjectBackendObserver/test_observer.py -v
python3 -I -B -S Research/ProjectClockAccuracy/test_score.py -v
~~~

The separate catalog check uses the approved tokenizer and the observer's Python environment. All clocks are generated in a temporary directory. It tests a complete schedule, a launch with a missing receipt and a torn exclusion with no model child.

~~~sh
"$PPY" -I -B Research/ProjectClockBuild/test_catalog.py --tokenizer "$TOKENIZER" -v
~~~

## Private M5 Pro procedure

The coordinator supplies PB (pinned dependency tree), PPY (its Python interpreter), LOCK (the existing AC-only queue wrapper), OSCILLA_MODEL_DIR (the original 128K model profile), TOKENIZER and the three original queue variables. Paths must be canonical. The private parent of SLOT must already hold the verified Q4_K_M GGUF. Exclude models, compiler output, private paths and raw logs from publication. Keep at least the original free-space, memory and power gates. Retain the strict 12 GiB sampled process ceiling. A preregistered budget exclusion launches no benchmark child.

~~~sh
R="$PWD/Research/ProjectClockBuild"
O="$PWD/Research/ProjectBackendObserver/observer.py"
python3 -I -B -S "$R/build.py" sources --pbench "$PB"
python3 -I -B -S "$R/build.py" first --pbench "$PB" --slot "$SLOT"
bash "$LOCK" python3 -I -B -S "$R/build.py" link --pbench "$PB" --slot "$SLOT"
python3 -I -B -S "$R/build.py" check --pbench "$PB" --slot "$SLOT"
~~~

Use `first` only with a new parent, `restage` for a fresh sibling after the runtime has been installed. Compare both printed build hashes and review the input and linkage receipts independently. Pin the resulting manifest outside the directory. Use a fresh private OUT and only the next authorized N after verifying the previous position.

~~~sh
export PB OSCILLA_MODEL_DIR CLOCK_SLOT="$SLOT" CLOCK_MANIFEST="$MANIFEST_SHA"
bash "$LOCK" "$PPY" -I -B "$R/guard.py" init "$OUT"
bash "$LOCK" "$PPY" -I -B "$R/guard.py" run "$OUT" --pin "$PLAN_SHA" --index "$N"
"$PPY" -I -B "$O" status "$OUT" --pin "$PLAN_SHA" --tokenizer "$TOKENIZER"
~~~

The guard verifies linkage and all staged inputs before and after the worker. Keep the guard source digest with the operator receipt. This process supervision is external to the observer plan. Use the guard for every launch.

For each engine the worker starts a small isolated Python relay in the new session. The relay waits on a pipe before executing the model command. The worker holds the only writer. If it dies before announcing the child or before approval, the relay sees EOF and exits. The relay also exits after an eight-second wait without permission. The supervisor verifies the parent PID, separate process group and kernel exit notification before acknowledging over its private socket. Only then does the worker release the relay to exec the registered command in the same PID with the original arguments, environment and event socket. The relay closes its gate descriptor before exec.

Launch-relative clocks and total observer cost include the relay and ownership handshake for all three configurations. The separate ready/GO protocol and engine clock origins are unchanged. Do not pool launch times with earlier unguarded runs. Cancellation and timeouts retire the worker and check the registered child while the outer queue remains held. Failure to observe a clean exit is an error even if measurements exist. The process limit is 1,500 seconds, with an outer limit of 1,650 seconds covering preparation, collection and cleanup. Never retry a spent attempt. Follow the observer’s seal procedure only on a verified terminal failure or after accounting for all positions. Use the actual first failure and preserve unrun positions.

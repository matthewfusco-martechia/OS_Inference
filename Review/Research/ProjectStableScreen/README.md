# 8K screen preflight

[step.py](step.py) gates only the next unstarted command of the original
42-process combined screen at .build/second/c-screen-8192-02. It verifies the
registration and the pinned collector and lock scripts. It never reads a
private stderr file, creates a capture marker, or changes the workload.

From project-cycle2 with the existing launch environment, run each index in
order under the same exclusive queue. PPY is the Python used for this
standard-library wrapper. PYTHON is the environment with the registered
tokenizer package used by the collector.

~~~bash
export LOCK PYTHON TOKENIZER OSCILLA_MODEL_DIR
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
D="$PWD/.build/second/c-screen-8192-02"
PIN=d10e79eb1081fb2f3e656e944deaf64ff4a2002d1a0fd140c5d265d39d485559
bash "$LOCK" "$PPY" -I -B -S Research/ProjectStableScreen/step.py "$D" "$PIN" "$i" "$P" "$F"
~~~

The wrapper compares system swap-out pages with the previous process's
final count. A stable baseline requires three quiet seconds. An increase
since that process requires twelve. A further increase during preflight
returns 97 only if the same parent still owns the lane and the index is
unstarted. The lock then requeues the attempt. A decreasing counter, invalid
history, lost lock, changed inputs or invalid clock fails closed.

Changed preflights append one numeric array outside the capture directory
to its sibling c-screen-8192-02.preflight.jsonl. The entries are the index,
previous counter (−1 without a prior command), initial and final counters,
sampling-window duration in nanoseconds, and status. Status 0 means the
quiet check passed. The same process then executes the existing shell's held
readiness check and delegates to the unchanged collector. Further system
pressure remains possible during readiness, asset checks or inference.
The original swap guard and no-retry rule after a start marker still apply.

## A release with chat in memory

The [separate preflight](release.py) requires 12 seconds without a new swap-out before a fresh background-release or retained-chat capture. The first release attempt stopped on the system-wide swap guard. Its marker and registration remain [excluded](../../docs/prefill/project-cycle2/OPERATIONS.md). A new directory keeps the original plan pin.

After registration under the standard queue, save the launch digest with a single newline in the adjacent .pin file. Pass only the original launch flags after the pin. Under the queue lock, the guard checks the caller, plan, source and lack of an attempt marker. At the end of the quiet period it checks them again. A counter increase before launch returns the lane to the usual queue. A counter decrease, stale input or attempted slot stops the supervisor. The unchanged lock rechecks readiness before the original collector runs. The collector retains its own swap guard throughout inference.

~~~sh
R=Research/ProjectStableScreen
python3 -I -B -S "$R/test_release.py"
bash "$LOCK" "$PYTHON" -I -B -S "$R/release.py" "$DATA" "$PIN" "${opts[@]}"
~~~

The six offline tests use fake clocks and counters. Preflight time is outside model execution. A quiet interval offers no guarantee about subsequent memory pressure.

Run the tests with simulated counters and clocks and an intercepted exec.

~~~bash
python3 -I -B -S Research/ProjectStableScreen/test_step.py -v
~~~

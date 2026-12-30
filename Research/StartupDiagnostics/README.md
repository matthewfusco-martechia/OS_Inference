# Startup readiness and admission diagnostics

The first synthetic cache observation had a total but no mapped-file counter. A later shadow attempt reported only a busy host. These are separate holds. Neither failure establishes a timing or a memory peak.

Test a one-byte readiness barrier before workload allocation. The child completes runtime setup and signals readiness. The supervisor samples once and persists the original observation before release. The existing estimator and an independent calculation must agree below 12 GiB within 1.5 seconds from spawn. An incomplete sample still closes the attempt. No retries or guessed values. The admission helper records both CPU idle values, GPU utilization and both swap pairs before rejecting any failed thresholds, including multiple concurrent causes.

Run `python3 -I -B -S test_gate.py`. Four fixture tests passed including a missing mapped counter, late observation, cap breach, failed recording, cancellation and simultaneous load and swap failures. The 120-byte example is synthetic.

Offline protocol only. Keep production unchanged. Before device use, bind the original supervisor's lock, power, storage, load, swap and time checks to the guard. Use bounded pipes and durable private records. Close and reap on any exception. Continue sampling through exit and count startup in the original clocks. Confirm the initial real footprint on an instrumented child before registering a new numerical run. A readiness byte alone cannot guarantee a complete counter set.

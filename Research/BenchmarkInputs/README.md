# Checking an experiment after moving its checkout

**Keep both sets of Release objects.** A project build and a precision study can each find exactly the expected 20 filenames, yet disagree on 19 object hashes. Only `_NumericsShims.o` was identical. The two source roots also have different prompt readers. A fallback to whichever build directory exists would change the experiment.

[inputs.py](inputs.py) compares explicit inputs with three existing registrations before the coordinator spends a device slot. It reads only the selected inputs and prints counts or a short failure code. It never executes a supplied program, enters a device queue, opens model weights or creates a build. Run with Python 3.11 or newer from a trusted checkout. Use absolute physical directory names. Resolve paths deliberately before export. The checker rejects relative roots, symlinks, file replacements, excess Swift sources and absent inputs. Keep machine paths outside version control.

| Variable | Required by | Directory |
|---|---|---|
| `OS_PROJECT_QUEUE` | All families | The original supervisor's directory containing `exclusive.sh` and `fixtures/` |
| `OS_PROJECT_ADMISSION` | project | The project service source tree with `Sources` and `Apps` |
| `OS_PROJECT_OBJECTS` | project | Release directory for [the project fit study](../../Review/docs/prefill/project-cycle2/evidence/fit-8192-01/data/plan.json) |
| `OS_QWEN_PREFILL` | order | The prompt reader source tree with `Apps` |
| `OS_ORDER_OBJECTS` | order | Release directory for [the 32K order study](../../Review/docs/prefill/project-cycle2/evidence/order-01/data/plan.json) |
| `OS_PBENCH` | fresh | The benchmark root holding six [AC-02 executables](../../Review/docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json) and their three Swift source directories |

~~~sh
D=Research/BenchmarkInputs
python3 -I -B -S "$D/test_inputs.py"
# After setting the relevant variables in a private shell
python3 -I -B -S "$D/inputs.py" project
python3 -I -B -S "$D/inputs.py" order
python3 -I -B -S "$D/inputs.py" fresh
python3 -I -B -S "$D/inputs.py" all
~~~

The three plan digests bind the checkpoint identity and all ten input digests across the projects. The project group verifies 22 existing service fixtures against a pinned manifest. The fresh group checks six executables, 21 Swift sources and five harness files. The source selections are limited to the files listed in [the checker](inputs.py). A future or rebuilt profile needs its own reviewed registration. The check makes no inference about any unlisted file.

## Measured on the original input trees from a new checkout

The project, order and fresh checks matched 50, 26 and 36 files respectively. The combined check matched 104 files because the plans and supervisor are shared. Two intentional swaps of the Release folders failed with `digest_mismatch` in the affected family. No model files were read and no live session was changed. Thirteen portable tests exercise the anchors, synthetic deployments, wrong build roles, edited fixtures, stale or aliased inputs, changed supervisor, source drift, nonregular files and positive cases.

## Handoff

Always treat `can_launch` as false. A digest match tests file identity at inspection time. It cannot certify a Python environment, an active lease, build provenance beyond the pinned files, a model mapping or memory headroom. Confirm the previous queue is drained and reconcile committed and uncommitted work, receipts and all additional dependencies before any handoff. Keep the original trees for rollback. Independently replay the evidence on the integrated branch using the registered tokenizer. Then use the established exclusive device supervisor for a single controlled check with the original model registration. Require the exact predictions, active state and fallback before switching the queue. Preserve failures and leave the normal path unchanged.

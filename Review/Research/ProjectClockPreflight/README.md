# Classifying a failed clock initialization

The existing guard flattens both worker and outer errors to the exception type. A bare ValueError cannot distinguish a rejected model leaf, an output path failure, a power or swap check, or the outer verification. There is no retrospective diagnosis from that message alone.

## Offline use

From the research root, use Python 3.10+ with the standard library.

~~~sh
D=Research/ProjectClockPreflight
python3 -I -B -S "$D/classify.py"
python3 -I -B -S "$D/test_init.py" -v
~~~

The first command checks the four source hashes only. The second runs the [guard](../ProjectClockBuild/guard.py#L221) through its parent and worker entry points, including guarded(), argument parsing, [initialization](../ProjectBackendObserver/observer.py#L343), inventory, prompt reconstruction, registration and fsync. The test creates tiny synthetic files under this directory and removes them automatically. The fake build verifies no actual dependency. Relay, lease, signals and system readings are in-memory substitutes. Creating any subprocess during the guarded call fails the test. The fixture reads the published schedule definition and uses the original document generator with invented dictionary entries and a byte tokenizer. All eight lengths and task combinations, 24 decode checks, 48 slots and the eight archive exclusions must agree. It cannot check a real tokenizer, disk inventory, machine, process monitor or permission.

## Safe failure codes

[classify.py](classify.py) exposes only a passive function, code(error), for an exception still carrying its original traceback at a reviewed catching boundary. It accepts no root, profile, model or command. It uses a fixed table of source identities, function names and line numbers, and emits no paths, error text, local values, arguments or tracebacks. SOURCE_DRIFT disables attribution if a pinned source has changed. NO_TRACE and UNKNOWN stay inconclusive. A future exception hook would require its own review and matching source pins. This folder installs no hook and adds no live command.

| Fixed code | Boundary to inspect |
|---|---|
| PARENT_SETUP, PARENT_VERIFY_BEFORE | Required environment, queue, source or initial build verification, before worker admission |
| PARENT_SUPERVISION | Outer relay or ownership supervision |
| WORKER_BOOT, WORKER_BIND, WORKER_ARGUMENTS | Worker setup, observer binding or parser |
| WORKER_ROOT, WORKER_EXISTS | OUT must be absolute, canonical, below a literal .build component and absent |
| WORKER_HOST | Worker host identity, queue flags and initial AC reading |
| WORKER_MANIFEST, WORKER_FILE_SET | Manifest or stage, executable identities and inventory |
| WORKER_REDIRECT_OR_TYPE, WORKER_DIGEST_OR_FILE, WORKER_ASSET_DRIFT | Canonical regular inputs, bytes and stability. Identical bytes behind a redirected weight or tokenizer leaf still fail |
| WORKER_TOKENIZER with optional FILE, IDENTITY, PARSE or DECODE suffix | Worker interpreter and tokenizer version, pinned input and archived decode checks |
| WORKER_PLAN, WORKER_DOCUMENT, WORKER_HEALTH_OR_COUNT | Schedule registration, document/ID verification, eight distinct inputs and final power/swap check |
| WORKER_MKDIR, WORKER_WRITE, WORKER_REPORT | Creation, durability or printing of the registration receipt |
| PARENT_VERIFY_AFTER | Verification in the parent finally block, even on a worker failure |

Keep worker and parent outcomes separately. A worker may print a plan digest and leave a plan before the final parent check fails. Conversely, a worker failure and a second parent verification error may both occur. Neither authorizes starting an index, treating a prior directory as fresh, retrying a spent attempt or changing a gate. Preserve the outer failure independently. The dispatcher, observer and queue are unchanged.

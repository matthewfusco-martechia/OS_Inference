# Charge the checkpoint during the existing AC-02 verification

**Keep the stock reader and MLX fallback.** [route.py](route.py) derives
the two proposed mapping lengths from the same open files that supply
the registered SHA-256 checks. It leaves the process bound unknown and
cannot start an inference. The offline tests use synthetic model files.
In a separate local compatibility check the registered namespace passed
two metadata inspections across ten checkpoint entries, including nine
relative links. The check read no weight data. It gives no authorization
to use those entries and supplies no authenticated mapping size.

## Reproduce offline

From the research root use Python 3.10+ on macOS or Linux. Linked inputs
require link-descriptor support (macOS O_SYMLINK or Linux O_PATH plus
O_NOFOLLOW). Unsupported link handling fails closed.

~~~sh
D=Research/ProjectBoundedRoute
python3 -I -B -S "$D/test_route.py" -v
python3 -I -B -S "$D/route.py"
~~~

The second command checks the original AC-02 inventory, all 20 records
and the 16 permitted timed slots. The two diagnostic pairs cannot be
selected. With no authenticated descriptors the mapping field stays null.
Tests rebind the power and file identities to small temporary fixtures
inside this folder. They exercise the actual host and registration
functions, including every hash, retained descriptor lifetime, alias and
same-content replacement checks, and two synthetic linked audit panels.
No native compilation is required.

## Host hook

The [AC host](../ProjectAC/controls.py#L53) checks the queue markers,
power, controlled scripts, all variants and the reference executable
before comparing the checkpoint lease. Its
[inspector](../../scripts/project/registration.py#L51) keeps all 11
descriptors open through its last path checks. The observer uses those
unchanged function bodies with private bindings. It observes the existing
ExitStack entries and calls the original registration function before
accepting metadata. It checks the configuration and index with two small
authenticated positional reads. Each weight shard still goes through the
original hash loop exactly once per full scan.

Keep the model directory, reference executable and config.json canonical.
Each of the nine other registered checkpoint names can be an ordinary
file or a single **relative leaf symlink** to a canonical regular file.
A link can reach a sibling directory. Each path component is checked
before reducing any following `..`. Absolute targets, directory links,
indirect links, missing targets and duplicate terminal inodes across the
registered set are rejected. An additional hard link outside this set
is permitted. Only the original pinned hashes can authenticate content.

Before opening the inputs, snapshot each name, directory chain, link
identity, exact relative target and terminal identity. Hold an open
descriptor to each link itself, preventing inode reuse after a swap.
Compare every scan descriptor to the terminal as soon as it opens.
Repeat the checks with all descriptors open after hashing. Retain
non-inheritable duplicates of all 11 terminal descriptors through
postflight and recheck them against both the names and the new scan.
Replacing a link with another pointing to exactly the same target fails.
Only file access time is excluded from the ordinary change-clock checks.
Neither paths nor device or inode numbers appear in the receipt.
These are checks at specific boundaries. A trusted host must still
protect the namespace and verify which backing a child actually mapped.

The following is the interface for a **future authorized host** using the
original AC working directory, environment and exclusive lane. No command
in the offline procedure calls these host functions.

~~~python
with route.observer(index) as monitor:
    charge = monitor.preflight()
    final = monitor.postflight()
    assert final == charge
~~~

The index is the physical AC-02 slot. Use preflight at the existing
first full host call in [ACDriver.run](../ProjectAdaptiveLaunch/driver.py)
and postflight at the last one, in place of duplicate scans. Keep all
other checks, including those immediately before spawn. The receipt
binds the original ticket, arm, executable digest, checkpoint and plan.
For a fail-closed integration test, use `monitor.host` in a private copy
of the driver's control table. It performs the first full check and
**raises NotBounded** with the charge before the driver can launch.
Never feed these fields into the loaded-reader policy as a grant. A
failure after a potential start requires confirmed drain before release.
There is no retry, second inference, or automatic fallback here.

## What is charged

The [checkpoint reader](../../Sources/OscillaEngine/Checkpoint.mm#L67)
maps each distinct index shard once. For each authenticated file size
in 10…8,589,869,056 bytes, [Mapping](../../Sources/OscillaEngine/Engine.cpp#L12)
requests the size rounded up to 16,384 bytes. Sum the two lengths.
Repeated tensor references, the Metal no-copy wrapper and file-backed
pages do not add another full mapping. This is the virtual mapping
envelope. Resident pages and task footprint can differ.

| Prepared IDs | CLI G64 allocation | Including separate chat KV |
|---:|---:|---:|
| 8,192 | 448,266,240 B | 566,231,040 B |
| 32,704 | 1,557,135,360 B | 1,675,100,160 B |

The CLI already includes 1,024 extra rows. The minimum process allowance
under this policy is the larger of mapping plus CLI KV and the historical
route veto. The sampled process may include both, so adding those counters
would double-count memory. Host accounting adds protected chat KV once.
At or above the strict 12 GiB process cutoff the result is TooSmall.
Otherwise it remains NotBounded.

The separate source calculation parses every owned allocation in the
[reviewed Metal backend](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L126).
One load and one YaRN setup request 11,341,592 bytes across 25 buffers.
The archive does not establish correspondence of these current source
lines to the frozen binaries. The observer therefore keeps this payload
outside the AC-02 charge. Driver overhead, allocator rounding, MLX
temporaries, initialization, host commitments and concurrent ownership
remain unresolved. No sampled peak establishes an upper bound.

## Optional sealed observations

After the coordinator has independently authenticated both complete
panels, call
`route.linked(footprint, footprint_pin, footprint_sha, timed, timed_pin, timed_sha)`.
It uses [LaunchFootprint.link](../ProjectLaunchFootprint/study.py#L254)
and compares the checkpoint, AC plan and mapping formula. It applies
only the registered shard sizes to the four route-by-length envelopes.
Both sets of rebuilt binaries remain separate from AC-02. Their clocks
and peaks never transfer. The result still denies dispatch.

Offline dependencies are [AdaptiveLaunch](../ProjectAdaptiveLaunch/README.md)
and its pinned AC inputs, the three source files in `PINS`, and for the
optional link or full tests the [LaunchFootprint](../ProjectLaunchFootprint/README.md)
and [TimedState](../ProjectTimedState/README.md) replay and fixture sources.

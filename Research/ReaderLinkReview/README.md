# Three reader links complete, startup held

All three private reader probes linked under one guarded build on the 48 GiB
M5 Pro. The baseline executable was byte-identical to the single output
from the [earlier rejection](../ReaderLinkHold/). That attempt remains
rejected. The new registration authorized linking only. **No executable
was started and no model was loaded.**

## Link test

We tested whether a link-specific scratch check could retain the original
inputs and reject unintended changes across roles. Each link used the same
six native objects and twenty ordered Release objects. Before and after
each command all three temporary directories were empty. We checked
directory identity, allowed only the active role to change timestamps and
reviewed the separate compiler caches. These observations describe six
snapshots. They cannot detect every transient write.

The five-minute observation saw no swap movement. The final admission
record had 93–100% CPU idle and 0% GPU activity on AC. The build retained
22 resource checks and unchanged swap counters. The linker, supervisor,
wrapper and independent replay reported success. The link interval
including checks closed at 25.498 seconds against a 60-second ceiling.
Each role produced the same previously registered 55-byte warning about
the duplicate Swift search path. Each output has one such search path.

| Binary | File bytes | Direct policy calls to the cache setter | Signature pages checked | Final page bytes |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 48,200,320 | 0 | 11,677 | 1,632 |
| Sham | 48,200,792 | 11 | 11,677 | 2,112 |
| Cap | 48,200,792 | 11 | 11,677 | 2,112 |

An edge is a static call site. It does not imply that the program took
the call. All three text sections have different digests.

## Why startup remains on hold

The original reader parser stopped on an unsupported load command in all
three files. Subsequent diagnostics recorded three further stops involving
zero-fill layout, an unresolved Swift compatibility path, and the declared
executable extent. Separate Apple signature and file-format checks exited
zero. We verified the page hashes twice, including the final partial page.
The numeric extent equals the text section length, but the section begins
7,752 bytes into the file. Reading the zero-based extent literally omits
7,752 bytes at the end. That interval calculation and the signature page
check answer different questions. Neither establishes behavior at startup.

The source constructs a Swift function value without applying it. The
flagged branch in each file belongs to an inner closure that can enter
the measurement routine. It lies outside the Mach entry function. An
exploratory listing failed its final readback because a local variable
shadowed the recipe. A separate read-only replay checked the products
again. A direct-branch trace left two indirect Swift transfers, four
Objective-C stubs and loader effects unresolved. The next qualification
must account for those calls and all five initializer targets. Keep the
standard reader, fallback and launch restrictions intact.

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` here.
The replay checks the [published aggregate](observed.json), its predecessor
and the decision. It cannot repeat the private binary inspection.
There is no prefix reuse, model latency, memory saving or accuracy result
from this build.

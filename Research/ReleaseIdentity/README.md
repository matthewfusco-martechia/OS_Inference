# Checking the 32K build dependencies

The original 32K Release directory matched the registered **77 files**.
Its **20 objects** also matched in link order. The alternative project
build uses exactly the same object names, but 19 of the 20 digests differ.
Selecting a directory by filename would have admitted the wrong build.

## What we checked

We used the [K32 plan](../../Review/docs/prefill/project-cycle2/evidence/k32-02/data/plan.json)
and the [original build script](../../Review/Research/ProjectG32Host/build.sh)
to fix the ordered list. The [host](../MixedProbeHost/host.py) fixes the
package manifest, file selection and full inventory digest. During the
read-only inspection the reviewer held 77 open file descriptors through
hashing and checked the paths, metadata and bundle inventory again.

| Check | Observation |
| --- | --- |
| Object files | 20 of 20 in the registered order |
| Swift module files | 17 |
| Explicit header files | 2 |
| Additional Cmlx and resource files | 38 |
| Package revisions | 12 of 12 before and after inspection |
| Toolchain | Compiler, linker, SDK and Xcode metadata matched the approved build |
| Collector | Source and registration checks agreed with the fixed reader |

The first checkout check stopped with `wrong object owner` before
reading the kit. That check assumes a checkout uses its own build
directory's Git object store. Each 32K checkout instead references the
corresponding repository in the original prefill tree. The failed
check remains recorded. A separate audit verified that the alternate
path files on the two sides agreed byte for byte, each destination
was the expected repository with no further alternate, the checkout
and owner both resolved the pinned revision, and the identity was
stable through inspection. We left both original trees untouched.

Git revision identity does not prove all working files are clean.
The separate file check covers the 77 registered build inputs. The
physical tool and checkout observations belong to that one inspection.

## Decision

The dependency prerequisite passed at inspection time. Recheck it
under the exclusive owner on both sides of an actual build. This
inspection used no model or evaluation inputs and authorized no
launch. It establishes neither executable identity nor tokenization.
The [transfer retry](../FitTransferRetry/) remains at **0 of 21**
fixed comparisons and **0 of 21** natural completions. All fixed
comparisons must pass before natural generation. The two phases
repeat seven cases across three variants.

## Replay

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` in this directory.
The default replay checks the [summary](observed.json), public
source pins, object order, negative control and declared revisions.
It does not search for a local checkout. With the corresponding
external build available, `inspect_kit(root)` performs the separate
read-only 77-file check. The root must be the absolute Xcode build
directory. Private paths, compiled products and local checkout
metadata are excluded from this publication.

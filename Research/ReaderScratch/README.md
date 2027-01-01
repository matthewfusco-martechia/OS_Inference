# Reader typecheck stopped after the first role

**Decision — hold.** We asked whether the baseline, shadow and capped
reader variants could pass isolated Swift typechecks before linking.
The registered sequence required all three commands to finish with
empty logs, isolated module caches, unchanged source and an empty
temporary directory. The first command exited zero with no diagnostics.
A single empty `.keep-directory` marker remained in a private temporary
directory. The inventory check stopped the other two commands.

| Observation | Result |
| --- | --- |
| Machine | M5 Pro, 48 GiB, AC |
| Load readings | 95–100% idle CPU, GPU 0% |
| Guards | 8, no observed swap counter change |
| Untouched | Typecheck exit 0, no compiler output in the log |
| Sham and cap | Unrun |
| Wrapper and supervisor | Both exited 1 |
| Independent review | Reproduced the refusal, exit 0 |
| Later module inventory | 67 Clang ASTs, 38 Swift interface records and 1 timestamp in the first role only |

The later inventory cannot replace the missing live checkpoint.
No binary was linked or launched. No model, document, latency or quality
measurement was involved. The [earlier frame check](../CacheFrame/)
remains a synthetic test.

Run `python3 -I -B -S -m unittest discover -s .` from this directory to
verify the redacted rejection and test future scratch handling. The
original refusal is final.

## Next independently registered trial

Give each command a separate scratch area. Keep all previous load,
power, memory, swap, module and source checks. Permit only the single
empty marker of the observed form per completed role. Any change
to an inactive role stops the test. This checker cannot issue a command.
Only a separate successful device review could qualify a future build.

The owner creates a physical absolute trial, tmp and tmp/{untouched,sham,cap}, all 0700, before the first preseal. Set each command's scratch environment to only its own role directory. Preserve independent command, environment, source, status, streams and custody evidence.

* Start with history = [snapshot(trial, 0)]. Authenticate each snapshot externally before proceeding.
* Before command i (zero based), require snapshot(trial, i, history[-1]) == history[-1]. After independent completion and quiescence append snapshot(trial, i+1, history[-1]). Stop on every exception or guard failure. Preserve unexpected output unchanged.
* Independently reload the four authenticated rows in order and require review(trial, history) == history[-1]. The final tree must be available unchanged at the same physical path.

Only the active role may acquire one 0700 `TemporaryDirectory.` followed by six ASCII alphanumerics, containing one regular 0600 zero-length single-link .keep-directory. Every traversal compares descriptor and named metadata before and after access and reopens independently. Seals cover role identities, names and metadata including change and modification times. Trial identity excludes mutable sibling timestamps. Access times are omitted because observation can update them.

These are point observations. They cannot prove who created files, exclude writes between scans, authenticate supplied history, detect every ACL or extended attribute, or establish that all future compiler commands will leave this exact structure. A different shape requires review. The checker only reads files. Synthetic tests run with python3 -I -B -S test_inventory.py -v.

# The first link left an empty temporary directory

**Hold all three readers.** The baseline Swift link returned zero.
The controller then failed its first post-link check. The sham and
capped builds never started. No image was executed.

## What the controller checked

We used the [six compiled objects](../ReaderObjects/), the 20 original
Release objects and one private tree per role. The first admission
survey saw 84% GPU use and eight system swap-ins. The controller
restarted its quiet interval. It recorded 304.99 steady seconds before
registration, then 93–100% CPU idle and 0% GPU at the last load check.
The nine job guards recorded no swap change. The wired range of
214,926–215,842 pages also exceeded the separate 208,531-page limit
for the planned model study. This request only covered linking.

| Observation | Outcome |
| --- | --- |
| Baseline product | 48,200,320 bytes, one Swift runtime search path |
| Linker diagnostic | The exact predeclared duplicate search-path warning |
| Post-link temporary directories | Three empty role directories |
| First refusal | `temporary name` |
| Supervisor and wrapper | Both exited 1 |
| Independent rejection review | Reproduced the failure |
| Eligible readers | 0 of 3 |

The [typecheck rule](../ReaderScratch/) requires a directory and
empty marker after a completed command. Reopening the failed tree
confirmed that the linker left neither. The stop happened before the
first post-link snapshot completed. No later check changes that outcome.

## Separate inspection

Two static parsers also refused the saved baseline image. One stopped
at an unsupported command. The other stopped at a zero-fill section.
The image contains a 16-byte source-version command with value zero.
In the data segment, 13,000 bytes from the start of zero-fill storage
to the file boundary were all zero. These observations help explain
the parsers' limits. They cannot establish loader or startup safety.

## Next test

The proposed [link-specific checker](inventory.py) requires all three
temporary directories to be empty before and after each command.
It rejects the old marker too. Only the advancing role may change
directory timestamps. Ownership, permissions, identity and the other
roles remain fixed. Each point is independently reopened. Snapshots
cannot rule out changes between observations.

Use a new registration, preserve the old failure and keep the
typecheck rule intact. Require complete before and after evidence,
three distinct reviewed images, independent signature, library and
initializer checks, and separate startup qualification. This study
measured neither memory savings nor response latency.

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` here. The first command
verifies the [public summary](observed.json). The tests exercise the
future scratch rule on synthetic directory trees. Private source
trees, mirrors, product files, logs and runtime data stay outside Git.

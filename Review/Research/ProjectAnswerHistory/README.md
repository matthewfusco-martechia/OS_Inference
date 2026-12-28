# How many gains occurred before the generated histories diverged?

K32 improved the original score from 28 to 47 of 48 fields. All 19 gains came
from four of eight replies. At the first differing prediction the two readers
had received identical prompt and generated IDs, though their internal states
could already differ. From the next prediction onward each reader was answering
with a different generated prefix. Counting those later gains as independent
evidence of a memory or position effect would overstate the result.

| First difference relative to gained field | G64 already printed code here | Printed in another G64 answer only | Absent from all G64 answers | Total |
|---|---:|---:|---:|---:|
| Within field, digit versus digit | 1 | 1 | 0 | 2 |
| At first ID, G64 word versus K32 digit | 0 | 1 | 1 | 2 |
| Earlier in the answer | 11 | 1 | 3 | 15 |

The two direct digit changes occurred on the **fifth digit of the first
requested code**. On the archived dictionary, Elm was the first request and
G64 printed its code in the final slot. For agent A the first code was the
early public record, which G64 returned correctly in another request. The two
changes at the very first prediction involved a leading word on G64 in the
archived logbook and chat. These branches do not isolate a different numerical
choice under an identical answer format.

Among 39 distinct requested code strings, G64 printed 34 and K32 printed 38.
The four newly printed codes were Maple in the archived dictionary and Hazel,
Alder and Birch in the archived logbook. The latter G64 reply used labels and
consumed the 64-ID budget partway through Alder. K32 stopped before the final
Elm field. The appearance count records standalone six-digit runs in the visible
answer to a request for that code. It supplies no additional credit or evidence
that a reader associated a code with the correct label. Repeated public targets
also make this a different denominator from the original 48 fields.

The output change is real on these inputs. The trace cannot separate better
access to a record from effects of answer order, formatting, stopping, or
arithmetic during generation. A direct follow-up would score the next digit
under the same supplied answer prefix on both profiles and contrast identical
content at matched positions. No such model intervention is part of this review.

## Reproduce offline

Run from the integrated checkout. Both scripts use only the Python standard
library. The catalog index digest is fixed in the source. The checker reads
the published K32-02 index, verified report, plan and sixteen long result files.
It checks raw ID hashes, recomputes the first ordinary stop and digit runs, and
checks frozen positions against the original report. It verifies that each
visible K32 stream is a prefix of the ordered codes with exactly one space
between codes before using the actual field offsets. The original replay
supplies the expected codes and visible text. No model, tokenizer, prompt
generator, other study or confirmation inputs are used.

```sh
A=Research/ProjectAnswerHistory
K=docs/prefill/project-cycle2/evidence/k32-02
python3 -I -B -S "$A/history.py" "$K"
python3 -I -B -S "$A/history_test.py" --archive "$K"
```

# Does the returned code move with the station name?

In the [earlier recall study](../../docs/prefill/project-cycle/evidence/recall/verified.json), all four Elm questions produced Maple’s code. Elm always started at token 14,050 and Maple at 22,858. Those observations cannot distinguish the two names from their locations.

This diagnostic uses the first dictionary and first logbook in that study. The original answers are historical controls. Birch, Elm and Maple each occupy every selected position once per document. Birch provides an early comparison because all four prior Birch answers were correct. Oak stays at 27,424 and provides a separate check on changes elsewhere in the document.

| Process index | Document | 5,242 or 5,243 | 14,050 | 22,858 |
| --- | --- | --- | --- | --- |
| Prior | Both | Birch | Elm | Maple |
| 0 | Dictionary | Elm | Maple | Birch |
| 1 | Dictionary | Maple | Birch | Elm |
| 2 | Logbook | Maple | Birch | Elm |
| 3 | Logbook | Elm | Maple | Birch |

Positions are zero-based starts of the original records. Each changed request differs from its own prior input by precisely three token IDs, at the selected starts plus three. The leading-space name tokens are Birch 86988, Elm 64229 and Maple 43470. Every code stays in its original physical slot. All 48 question and assistant-template IDs stay unchanged for each paired turn.

One fresh stock process asks the eight-code list question, the four single questions in their original relative order, and the same list question again. Oak is the second single in both documents. The 32,704-ID prompts use 2,044-ID chunks and each follow-up must report exactly 30,660 reused IDs. All 64 forced output IDs of the first and last list in a process must agree. Cross-layout changes in Oak and the two list responses remain visible in the report. Replaying the original study also validates its two list controls in every document, all prior scores and the earlier registered evidence digest.

## Interpretation fixed before the four processes

Count each event once per changed layout, over four layouts. Credit a match only for one bare six-digit code before the first ordinary stop.

* **Elm to Maple** means the response for Elm gives the code now assigned to Maple.
* **Middle to late** means the response for the station now at 14,050 gives the code at 22,858.

These events describe the same response in the original layout. They refer to two different questions in each changed layout. Report label only, position only, both or neither, plus each question’s exact score and matched station. The “neither” category includes both fully correct pairs and pairs with unrelated errors. The list uses the original numerical extractor and strict check with targets remapped to the current assignments.

This is a descriptive test on two seen documents selected after observing the confusion. Physical position remains tied to the code, surrounding text, chunk and distance from the question. Rotating three names also changes their neighbors. The original run included four additional questions. The stock probe submits each follow-up independently, but only the repeated list has a direct fresh comparison in a changed layout. An effect in these records cannot establish an internal mechanism or a general accuracy gain.

## Registration and replay

Use the research checkout or offline review bundle, the macOS web2 dictionary, and Python with tokenizers 0.22.2. Only run invokes a model. An external checker can select the trusted checkout by appending `--repo PATH` to each command. No private working folders or previous model outputs outside the review bundle are needed for the tests or replay.

~~~bash
R=Research/ProjectPositions/positions.py
python -I -B Research/ProjectPositions/positions_test.py --tokenizer "$TOKENIZER"
python -I -B "$R" init "$D" --tokenizer "$TOKENIZER"
~~~

Choose a new records folder D. Save the plan pin outside it. The expected pin is `963ee0e8ef7ce485d0f3a7e145dd95876a21770fd8cdbffd810e34ec34f04a90`. For the device runs, use the original registered stock CLI and OSCILLA_MODEL_DIR under the shared M5 lock with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE both set to 1. Run indices 0–3 in order, each once.

~~~bash
python -I -B "$R" run "$D" --pin "$PIN" --index "$i" --cli "$CLI"
python -I -B "$R" replay "$D" --pin "$PIN" --tokenizer "$TOKENIZER"
~~~

Keep the replay output outside D. To verify an archived copy, supply the recorded digest with `--evidence SHA`. The compact records retain synthetic predictions and counters. Replay restores prompt IDs and decoded text in memory to check the normalized CLI digest. There is no active-cache digest. No timing or release conclusion follows.

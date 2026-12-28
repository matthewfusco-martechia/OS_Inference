# Reserved retrieval panel

The [registration](panel.json) predates the new position and cache measurements. There are 20 synthetic prompts across eight documents. Every prompt contains 32,704 prepared IDs and receives 64 forced greedy predictions. Keep the diagnostic and confirmation evidence in separate folders.

| Phase | Documents | Questions | Control processes | Paired processes |
| --- | ---: | ---: | ---: | ---: |
| Name and position | Four logbooks | 16 | 16 | 32 |
| Confirmation | Two separate lists and two separate release journals | 4 | None separately | 8 |

The first phase crosses Elm and Ash with two locations per logbook. The same six-digit code belongs to the target in all four layouts. Its immediate context is identical for 512 IDs on each side. Moving the record exchanges it with a neutral line, exactly two 2,044-ID chunks away. Seven other records stay fixed. The name edit changes the source and query label, one ID each. Count contrasts within each document. Four dependent observations per document do not yield 16 independent samples. Long-range surroundings, absolute position and distance from the question remain linked.

The diagnostic controls can run before selecting a candidate. Once seen, they are descriptive evidence only. They cannot replace independent confirmation. Use the four confirmation cases once for the profile chosen before viewing any of those outputs. The control and candidate in confirmation both run fresh in the same session of the study, in alternating orders. Do not tune with those results or rerun only unsuccessful cases. If the profile fails, preserve the attempt and retire the exposed cases as held-out tests.

## Run the diagnostic control

Use the [paired study setup](README.md) with the same pinned Xcode Release objects, tokenizer T, 128K control checkpoint and M5 queue. The staging helper generates a private copy of the original G64 source, changing only the CLI input hashes. This binary recognizes exactly the 16 diagnostic inputs. Confirm the stage SHA-256 1459ae9f3e1c82b0681cc20bdede0b979b78c9739d0451d878e5ed0042e0e559 before building.

~~~bash
R=Research/ProjectSelective
S=.build/project/panel-g64
"$PY" -I -B "$R/panel_test.py" --tokenizer "$T"
python3 -I -B -S "$R/panel_stage.py" g64 --out "$S"
bash "$S/build.sh" "$XCODE"
"$PY" -I -B "$R/panel_check.py" init "$D" --tokenizer "$T" --control "$S/oscilla"
~~~

Save the printed PIN outside D, which must be a new directory. Run I from 0 to 15 once each under the same exclusive lock, with both queue flags set and AC power. Keep all logs outside D.

~~~bash
"$PY" -I -B "$R/panel_check.py" run "$D" --pin "$PIN" --control "$S/oscilla" --index "$I"
"$PY" -I -B "$R/panel_check.py" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
~~~

Omit --partial when all attempts are complete and preserve the resulting evidence_sha256. Use --evidence SHA to require the same records on later replays. Only the run command executes the model. The CLI text and prepared prompt are reconstructed on CPU to check the exact raw payload fingerprint.

## Pair a candidate after a successful seen screen

Use the same CLI for all three modes with the additional arguments below. Choose the arm only after the full [nine-prompt screen](README.md) or [unscaled screen](../ProjectNativeRange/README.md). Each fresh registration and replay verifies the original pinned plan and all 18 trials, including control tokens after the stop. It requires field or exact gains, no lost strict result, format, raw slot, visible answer or stop, and the power, swap, polling, memory and private-ticket checks. The quality screen does not itself establish comparable timing.

* For the diagnostic, stage k32, v32 or native using panel_stage.py with the same option set as g64 above. Reuse that original panel-g64 executable. Pass --screen SEEN_DIR SEEN_PIN SEEN_EVIDENCE and --controls CONTROL_DIR CONTROL_PIN CONTROL_EVIDENCE to init, run and replay. Supply --candidate EXECUTABLE on init and run. The 32 processes include 16 fresh controls. Each control must match all 64 predictions from the earlier diagnostic.
* For confirmation, generate two new stages using --confirmation for g64 and the chosen profile. Each accepts exactly four prompts. Use --confirmation and --screen SEEN_DIR SEEN_PIN SEEN_EVIDENCE on all commands. Use the two new --control and --candidate executables on init and run. Run indices 0 to 7, two per reserved input. Keep the order G64 first, candidate first, candidate first, G64 first. Review the two list results and two journal results separately.
* Native candidates also require --aligned DIR on init and run. Their scope includes the panel digest, phase and precise prompt set. The control environment continues to reference the 128K checkpoint.

A control-only or incomplete run cannot pass the paired check. For each pair report pre-stop text, the first stop, correct fields, raw runs, strict result, first ID difference and post-stop disagreements. Stop at the first new failure and preserve partial evidence. The process sample is a lower bound on instantaneous peak. The timing fields measure prepared-ID engine work, forced completion and process run time separately. No configuration here qualifies a release or a reusable cache.

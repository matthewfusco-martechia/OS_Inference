# Link a warmed chat trial to its qualifying screen

This read-only check replays the sealed 16-process screen with the frozen
[warm verifier](../ProjectPathCheck/warm.py). Keep the plan pins and evidence
stamps outside the directories they identify. Use the approved local tokenizer
T and the same Python PY as the catalog. No weight files or device are needed.

Run from project-cycle2 immediately after the tail registration. SCREEN_DATA
is the sealed screen directory containing registry.json. D must contain only
the new plan.json. SP and SS identify the screen plan and seal. TP identifies
the tail plan. Use STAGE=prompt or STAGE=generation.

~~~bash
R=Research/ProjectWarmEligibility/check.py
"$PY" -I -B "$R" preflight "$SCREEN_DATA" "$D" \
  --tokenizer "$T" --stage "$STAGE" --screen-pin "$SP" --screen-stamp "$SS" --tail-pin "$TP"
~~~

Proceed only on exit 0. The check requires an eligible screen with all
ordinary arrivals served in stage. Prompt always uses depth two. Generation
uses profile generation at depth one only when the screen selected it.
Otherwise the registered profile must be original-generation at depth two.
All 200 commands and arms must match in order. The device profile, prompt
length, binary, sources, checkpoint, references, scores and settings must
match the screen. The returned target_met is null before collection.

For catalog replay, set SCREEN_DATA and TAIL_DATA to the two entries' data
directories and use the corresponding independently retained pins and stamps.
TS identifies the sealed tail.

~~~bash
"$PY" -I -B "$R" replay "$SCREEN_DATA" "$TAIL_DATA" \
  --tokenizer "$T" --stage "$STAGE" --screen-pin "$SP" --screen-stamp "$SS" \
  --tail-pin "$TP" --tail-stamp "$TS"
~~~

Both seals must replay completely. The screen must have ended before the
first tail process started. Exit 0 means target_met is true. Exit 1 preserves
a measured failure. Invalid evidence or selection is an error. The Python
entry point returns the decision dictionary and raises on invalid input.

~~~python
import runpy
verify = runpy.run_path("Research/ProjectWarmEligibility/check.py")["verify"]
decision = verify("replay", screen_data, tail_data, tokenizer=T, stage="generation",
                  screen_pin=SP, screen_stamp=SS, tail_pin=TP, tail_stamp=TS)
~~~

Use target_met for the 1.10× limit on both scheduled and submitted waits.
A computed p95 alone cannot establish success. The known 32K agent A answer
error remains separate. The check links recorded identities and chronology.
It cannot attest physical execution or prove that preflight ran before timing.

Run the CPU fixtures with no tokenizer installed.

~~~bash
python3 -I -B -S Research/ProjectWarmEligibility/test_check.py -v
~~~

The tests use published numeric controls, a restricted digit decoder,
synthetic prompt arrays, process clocks and memory samples. They run the
original per-observation replay, including complete 100-pair pass and fail
examples. All temporary evidence is discarded.

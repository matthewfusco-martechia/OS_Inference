# Failed memory coverage in the K32 diagnostic

The [first paired diagnostic](../../docs/prefill/project-cycle2/excluded/diag-k32-01/plan.json) stopped at zero-based index 24. Its 71 memory observations included two intervals over the registered 1.5 seconds, measuring 2.468518 s and 1.673325 s. No polls were marked missing. A count of successful polls alone cannot bound the gap between them. The collector refused the record.

The prefix includes 24 processes, 12 pairs across three logbooks. G64 gave nine strict answers and K32 gave eleven. Related questions within each logbook are dependent. Neither the incomplete comparison nor the stopped process earns qualification, latency or confirmation credit. The other seven planned processes were never attempted in this run. Keep a separate complete rerun on these same diagnostic inputs apart from any future confirmation.

The [readback](review.py) verifies all 76 redacted files with a digest covering the failed attempt. It requires the original validator to fail specifically at that measurement. Only then does it replay the first 24 processes in a new temporary directory, requiring their separate pre-failure digest. Input IDs and response text stay redacted. The four independent confirmation prompts remain outside both diagnostic runs.

For the file integrity and negative tests, run `python3 -I -B -S Research/ProjectPanelStop/test_review.py -v`. The full offline exclusions replay requires the same tokenizer as the registered panel. It neither loads a checkpoint nor starts inference.

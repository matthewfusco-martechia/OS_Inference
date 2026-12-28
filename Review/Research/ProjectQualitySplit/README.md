# Two matched 32K station questions

Run from the repository root with standard Python 3. No model, prompts, tokenizer files or device are needed.

```sh
python3 -I -B -S Research/ProjectQualitySplit/split.py
python3 -I -B -S Research/ProjectQualitySplit/test_split.py
```

The two 32,704-ID AC-02 questions match K32-02 jobs 10–13 by prompt digest, checkpoint inputs, and registered G64 profile. Both original AC repeats reproduce all 64 G64 IDs for each question, including those after stop. The current AC route also matches all IDs, but uses different optimizations. The join counts **two questions**, each once. AC and K32 use distinct binaries. Identical internal arithmetic or KV bytes cannot be established from these records.

| Measure through first stop | G64 | K32/V64 | Gained | Lost |
|---|---:|---:|---:|---:|
| Frozen positions | 4/16 | 15/16 | 11 | 0 |
| Positions counting all digit runs | 10/16 | 15/16 | 5 | 0 |
| Distinct requested codes anywhere | 11/16 | 15/16 | 4 | 0 |
| Eight six-digit numbers only | 0/2 | 1/2 | 1 | 0 |
| Exact complete answers | 0/2 | 1/2 | 1 | 0 |

The original scorer skips a seven-digit dictionary run, shifting six otherwise correct runs. A seventh gain moves Elm from the wrong slot. Four requested codes newly appear in the visible answer, dictionary Maple and logbook Hazel, Alder and Birch. A repeated Maple in the G64 logbook counts once. K32 logbook stops after 48 IDs with seven fields, omitting Elm at requested slot 8. G64 logbook reaches the 64-ID limit.

The script verifies package and source hashes, calls the frozen scorer using the sealed visible text, and cross-checks stop and digit runs against raw IDs. It reuses ProjectRecoveryReview to separate the scoring views. Only frozen scoring grants credit. The early, middle and late bands group the generator's filler cuts (3/16/30%, 43/57%, 70/84/97%). New content counts are 2/6, 1/4 and 1/6. These cuts locate records approximately. Label, source position, question order and termination remain confounded.

AC audit duplicates, 8K, other K32 questions and all other studies are excluded. Repeated timings and matching IDs provide no additional independent quality samples. There is no inference about new documents, cause, speed or promotion.

# Reading the 32K order checks

```sh
python3 -I -B -S Research/ProjectOrderGuard/guard.py
python3 -I -B -S Research/ProjectOrderGuard/test_guard.py -v
```

The offline reader checks the published `order-01` and `panel-01` indexes, reports and output IDs. It uses pinned [order scoring](../ProjectOrderAttribution/review.py) and [diagnostic checks](../ProjectPrecisionDecision/review.py). It opens no panel prompt files. `ProjectShuffleRun` measures a 16K operator and does not vary a question.

## One list in three orders

All indices below start at zero. The table counts correct requested slots under the original scorer. The same document and its original question count once, including when a second experiment reproduces them.

| Order | G64 | K32 | K32 first mismatch with the bare list plus stop | K32 first stop | Exact deletion that produces the observed list |
| --- | ---: | ---: | ---: | ---: | --- |
| Original | 4/8 | 7/8 | 48 | 48 | Elm |
| Exchange | 4/8 | 8/8 | none | 55 | none |
| Sham | 4/8 | 6/8 | 42 | 48 | Birch |

The sham reply includes Elm in slot seven and ends before slot eight. Removing Birch from the requested sequence gives exactly the observed digits and spaces. Both original slot losses stand. This equality says nothing about the mechanism. Pairwise changes compare **actual streams** and first differ at ID 7 for every K32 order pair because earlier requests changed.

Only Oak and Pine are correct in all three G64 runs. Exchange gains Hazel and loses Cedar relative to original. Sham gains Alder and loses Maple. Every G64 answer begins with a label and reaches the 64-ID cap. In original and exchange, the first digit of Alder starts at 59 with five places left. In sham it starts at 58, with the Pine label occupying two IDs instead of three. The earlier two Alder prefixes match all five observed digits. No sixth digit can be credited or inferred in those answers. Both registered order contrasts remain inconclusive.

## Four single-answer documents

The ordered list and `diag-k32` answer different questions. In the latter, each document has one target code queried in four label × position cells. G64 gets 12/16 exact but only one document correct in all four. All four errors are on Elm, two per position. In the planned paired order, the label determines which profile runs first within each document. The assignments alternate across documents. A stopped panel can lose that balance.

For an **already authenticated, replayed diagnostic** pass the report and all 64-ID output arrays in original process order, including any unmatched terminal launch.

```python
import runpy
review = runpy.run_path("Research/ProjectOrderGuard/guard.py")["review"]
out = review(paired=report, streams=token_lists)["singletons"]
```

The caller owns provenance and the original tokenizer replay. The guard additionally checks numeric text where the output uses only digit and space IDs. With no streams, paired first differences stay unchecked. A difference only after the common stop has no through-stop change. Losses and stop vetoes survive any positive net score. An incomplete document receives no four-cell verdict. A complete loss-free comparison alone does not require gains or authorize another test.

# Retrieval and cache precision

[Selective key and value tests](../Review/Research/ProjectSelective/README.md) · [Independent audit](../Review/Research/ProjectWidthReview/README.md) · [Decision rules](../Review/Research/ProjectOutcomes/RETRIEVAL.md)

On eight previously seen long prompts, reducing key groups from 64 to 32 while keeping value groups at 64 raised accuracy from 28 to 47 of 48 fields. Fully correct replies increased from four to seven. These prompts differ from the performance panel. The last logbook value was still missing. The first 8K timing pair regressed by 10.7%.

Keep the original precision by default. Check every prediction against its own profile and count incorrect answers even when they reproduce exactly. Preserve the reserved evaluation inputs until the eligibility rules pass.

Run the independent archived comparison from the repository root with Python 3.11 or later.

~~~bash
python3 -I -B -S Review/Research/ProjectWidthReview/review.py
~~~

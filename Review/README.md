# OS Inference research checkpoint · 29 December 2026

[Engineering review](docs/prefill/project-cycle2/README.md) · [Interactive report](docs/prefill/project-cycle2/index.html) · [Excluded attempts](docs/prefill/project-cycle2/OPERATIONS.md) · [Catalog](docs/prefill/project-cycle2/catalog.json) · [Development roadmap](docs/prefill/project-cycle2/ROADMAP.md) · [Milestone workflow](docs/prefill/project-cycle2/HANDOFF.md)

Open the HTML file locally after cloning to use its tables and links. The evidence covers 115 studies, including stopped comparisons. The standard acceptance results and excluded attempts are recorded separately. All prompts in this checkpoint are synthetic.

## Reproduce the evidence

From the repository root, set PYTHON to a Python 3.11 or later interpreter with tokenizers 0.22.2 installed. Set TOKENIZER to the local tokenizer.json for the registered Qwen3-14B-4bit-128K profile. The replay checks the file hashes, parent studies, measured outcomes, exclusions and generated report. It requires neither model weights nor GPU execution.

~~~bash
bash Review/scripts/project/second_review.sh 6961f30f2074ffe140d08328f1c7d49b8ebe366c7aeea5d5f554d288e1e149ff
~~~

To repeat the snapshot tests on macOS, use a trusted development checkout with Swift 6 and a C++17 compiler. Set CATALOG_PIN to the digest above. The [offline test runner](scripts/project/review_snapshot.py) repeats the evidence check and lists every skipped suite.

~~~bash
"$PYTHON" -I -B -S Review/scripts/project/review_snapshot.py "$CATALOG_PIN" --tokenizer "$TOKENIZER"
~~~

This directory preserves an offline snapshot through research revision 134b930f9ca09876b471e5c993dd81679cb9165e. The original research checkout has separate Git ancestry. Its local revisions and sibling checkout paths appear in provenance records. Full native rebuilds and the optional source test suite require the original build dependencies, pinned Git history and fixtures. Two synthetic rejection tests construct mock paths from adjacent string literals to comply with repository hygiene checks. The supplied benchmark records retain their original bytes.

Use the root package for native development. The files here provide independent verification and experimental source snapshots. The recorded numbers describe the individual binaries and profiles named in the studies. No result certifies the merged development tree or the Oscilla application.

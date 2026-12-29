# OS Inference research checkpoint · 28 December 2026

[Engineering review](docs/prefill/project-cycle2/README.md) · [Interactive report](docs/prefill/project-cycle2/index.html) · [Excluded attempts](docs/prefill/project-cycle2/OPERATIONS.md) · [Catalog](docs/prefill/project-cycle2/catalog.json) · [Development roadmap](docs/prefill/project-cycle2/ROADMAP.md) · [Milestone workflow](docs/prefill/project-cycle2/HANDOFF.md)

Open the HTML file locally after cloning to use its tables and links. The evidence covers 63 studies, including stopped comparisons. The standard acceptance results and excluded attempts are recorded separately. All prompts in this checkpoint are synthetic.

## Reproduce the evidence

From the repository root, set PYTHON to a Python 3.11 or later interpreter with tokenizers 0.22.2 installed. Set TOKENIZER to the local tokenizer.json for the registered Qwen3-14B-4bit-128K profile. The replay checks the file hashes, parent studies, measured outcomes, exclusions and generated report. It requires neither model weights nor GPU execution.

~~~bash
bash Review/scripts/project/second_review.sh 49dcd10f10590d82a270aad72b2c7272ad67ae63661c9c5311837898eae82e5c
~~~

This directory preserves an offline snapshot through research revision acec6f936e44a7495e34c5b51ad6db5318cb3583. The original research checkout has separate Git ancestry. Its local revisions and sibling checkout paths appear in provenance records. Full native rebuilds and the optional source test suite require the original build dependencies, pinned Git history and fixtures. Two synthetic rejection tests construct mock paths from adjacent string literals to comply with repository hygiene checks. The supplied benchmark records retain their original bytes.

Use the root package for native development. The files here provide independent verification and experimental source snapshots. The recorded numbers describe the individual binaries and profiles named in the studies. No result certifies the merged development tree or the Oscilla application.

# AWS M4 fresh-document measurements

107 completed trials, 0 errors, 0 unpaired records.

Qwen3-14B 4-bit with 4-bit K/V and 4× YaRN. No prompt reuse. Times start with prepared tokens in an initialized process. Peak is sampled process memory, including mapped weights.

## Held-out inputs

| Tokens | Mode | Pairs | First token, s | Wait saved | Peak, GiB | Decode, tok/s | Exact | Matched | Cache audit |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| 8192 | dayf-attnlean-1536 | 4 | 71.76 → 50.82 | 29.18% | 9.35 → 11.10 | 11.42 → 11.42 | 2 → 2 | 1024/1024 | passed |
| 8192 | dayj-attnrectc-1536 | 4 | 71.76 → 50.52 | 29.60% | 9.35 → 10.99 | 11.42 → 11.41 | 2 → 2 | 1024/1024 | passed |
| 8192 | history | 4 | 71.76 → 51.85 | 27.76% | 9.35 → 12.21 | 11.42 → 11.42 | 2 → 2 | 1024/1024 | passed |
| 32704 | dayf-attnlean-1536 | 4 | 382.06 → 292.57 | 23.42% | 10.58 → 13.00 | 8.88 → 8.88 | 0 → 0 | 1024/1024 | passed |
| 32704 | grouped | 4 | 382.06 → 299.48 | 21.61% | 10.58 → 13.99 | 8.88 → 8.87 | 0 → 0 | 1024/1024 | passed |

Each average uses only paired requests. Exact counts score the visible answer. The 256 predictions per request include tokens after the stop marker. Identical outputs can reproduce mistakes.

## Performance targets

The 30% threshold uses the original engine on the same documents. Earlier optimized results are from separate overnight documents. Peak is the maximum sampled estimate across a set. A smaller set may miss occasional spikes.

| Tokens | Mode | Wait range, s | 30% threshold, s | Pairs past 30% | Earlier optimized wait, s | Earlier peak, GiB | New peak, GiB |
|--:|:--|--:|--:|--:|--:|--:|--:|
| 8192 | dayf-attnlean-1536 | 50.58–51.11 | 50.23 | 0/4 | 51.69 (history, n=15) | 12.22 | 11.10 |
| 8192 | dayj-attnrectc-1536 | 50.45–50.69 | 50.23 | 0/4 | 51.69 (history, n=15) | 12.22 | 10.99 |
| 8192 | history | 51.35–53.03 | 50.23 | 0/4 | 51.69 (history, n=15) | 12.22 | 12.21 |
| 32704 | dayf-attnlean-1536 | 292.38–292.71 | 267.44 | 0/4 | 298.96 (grouped, n=14) | 13.99 | 13.00 |
| 32704 | grouped | 298.70–299.80 | 267.44 | 0/4 | 298.96 (grouped, n=14) | 13.99 | 13.99 |

## Same-document comparison

Each triple lists original engine / previous optimized engine rerun / new candidate. Exact means all three gave the requested answer. A shared error means the outputs matched but the answer failed the task.
The primary candidate is dayf-attnlean-1536. The dayj follow-up uses the same four 8K prompts and existing controls. Its predictions are excluded from the primary sample size.

| Tokens | New candidate | Task | First token, s | Peak, GiB | Time through 256 tokens, s | Compared predictions | Visible answer |
|--:|:--|:--|--:|--:|--:|--:|:--|
| 8192 | dayf-attnlean-1536 | dictionary | 71.76 / 53.03 / 50.98 | 9.35 / 12.21 / 10.88 | 94.09 / 75.38 / 73.32 | 256/256 | exact |
| 8192 | dayf-attnlean-1536 | logbook | 71.77 / 51.35 / 50.58 | 9.35 / 12.21 / 10.88 | 94.11 / 73.68 / 72.93 | 256/256 | exact |
| 8192 | dayf-attnlean-1536 | program | 71.77 / 51.41 / 51.11 | 9.35 / 12.20 / 11.10 | 94.11 / 73.74 / 73.43 | 256/256 | shared error |
| 8192 | dayf-attnlean-1536 | routing | 71.76 / 51.59 / 50.62 | 9.35 / 12.21 / 10.88 | 94.08 / 73.93 / 72.95 | 256/256 | shared error |
| 8192 | dayj-attnrectc-1536 | dictionary | 71.76 / 53.03 / 50.69 | 9.35 / 12.21 / 10.99 | 94.09 / 75.38 / 73.03 | 256/256 | exact |
| 8192 | dayj-attnrectc-1536 | logbook | 71.77 / 51.35 / 50.46 | 9.35 / 12.21 / 10.92 | 94.11 / 73.68 / 72.80 | 256/256 | exact |
| 8192 | dayj-attnrectc-1536 | program | 71.77 / 51.41 / 50.45 | 9.35 / 12.20 / 10.90 | 94.11 / 73.74 / 72.78 | 256/256 | shared error |
| 8192 | dayj-attnrectc-1536 | routing | 71.76 / 51.59 / 50.49 | 9.35 / 12.21 / 10.99 | 94.08 / 73.93 / 72.84 | 256/256 | shared error |
| 32704 | dayf-attnlean-1536 | dictionary | 382.05 / 299.80 / 292.59 | 10.57 / 13.98 / 13.00 | 410.75 / 328.55 / 321.32 | 256/256 | shared error |
| 32704 | dayf-attnlean-1536 | logbook | 382.07 / 299.63 / 292.71 | 10.57 / 13.99 / 12.94 | 410.76 / 328.37 / 321.44 | 256/256 | shared error |
| 32704 | dayf-attnlean-1536 | program | 382.07 / 298.70 / 292.38 | 10.58 / 13.99 / 12.95 | 410.83 / 327.41 / 321.09 | 256/256 | shared error |
| 32704 | dayf-attnlean-1536 | routing | 382.06 / 299.80 / 292.62 | 10.58 / 13.98 / 13.00 | 410.77 / 328.53 / 321.35 | 256/256 | shared error |

## Screening inputs

These rows use frozen overnight controls. Diagnostic cache checks compare active bytes and predictions and are excluded from the timings.

| Tokens | Mode | Mean wait, s | Saved | Peak, GiB | State |
|--:|:--|--:|--:|--:|:--|
| 8192 | daya-cap-768 | 53.51 | 25.44% | 10.87 | screen only |
| 8192 | daya-flow-768 | 53.77 | 25.06% | 10.43 | audited |
| 8192 | daya-pair-768 | 53.53 | 25.41% | 10.94 | screen only |
| 8192 | daya-wide-1280 | 55.16 | 23.13% | 11.06 | screen only |
| 8192 | dayb-both-1792 | 54.23 | 24.43% | 11.05 | screen only |
| 8192 | dayb-flow-2048 | 53.42 | 25.56% | 11.34 | screen only |
| 8192 | dayb-mono-1792 | 53.40 | 25.59% | 11.41 | screen only |
| 8192 | dayb-rows-1792 | 55.23 | 23.03% | 11.70 | screen only |
| 8192 | dayb-twin-1792 | 54.35 | 24.26% | 11.15 | screen only |
| 8192 | dayc-cast-1792 | 52.37 | 27.02% | 11.25 | screen only |
| 8192 | dayc-fuse-1792 | 51.89 | 27.69% | 11.14 | screen only |
| 8192 | dayc-fusecopy-1792 | 52.19 | 27.27% | 11.58 | screen only |
| 8192 | dayc-narrow-1536 | 51.59 | 28.11% | 11.82 | screen only |
| 8192 | dayc-tight-2048 | 51.52 | 28.21% | 11.87 | screen only |
| 8192 | dayd-direct-1792 | 50.79 | 29.23% | 11.47 | screen only |
| 8192 | dayd-dualout-1792 | 51.26 | 28.57% | 10.99 | screen only |
| 8192 | dayd-lean-1536 | 51.25 | 28.58% | 10.72 | screen only |
| 8192 | dayd-synchronized-1536 | 51.80 | 27.81% | 11.39 | screen only |
| 8192 | dayd-tuned-1792 | 52.43 | 26.94% | 11.65 | screen only |
| 8192 | daye-tile-1536 | 52.20 | 27.26% | 11.25 | screen only |
| 8192 | daye-tiledirect-1792 | 51.45 | 28.30% | 11.33 | screen only |
| 8192 | daye-tiledual-1792 | 50.83 | 29.17% | 11.14 | screen only |
| 8192 | daye-tilelean-1536 | 50.63 | 29.45% | 11.34 | screen only |
| 8192 | daye-tilerun-1280 | 51.75 | 27.88% | 11.41 | screen only |
| 8192 | daye-tilerun-1792 | 50.49 | 29.65% | 11.49 | audited |
| 8192 | daye-tilesync-1792 | 51.16 | 28.71% | 11.15 | screen only |
| 8192 | dayf-attn-1792 | 50.80 | 29.22% | 11.32 | screen only |
| 8192 | dayf-attncopy-1536 | 50.73 | 29.31% | 11.26 | screen only |
| 8192 | dayf-attnlean-1536 | 50.52 | 29.61% | 11.18 | audited |
| 8192 | dayf-attnlean-1792 | 51.66 | 28.01% | 11.23 | screen only |
| 8192 | dayf-attnlean-2048 | 50.66 | 29.41% | 11.45 | screen only |
| 8192 | dayf-attnshift-1792 | 52.46 | 26.89% | 11.28 | screen only |
| 8192 | dayg-attnjoin-1792 | 50.69 | 29.36% | 11.20 | screen only |
| 8192 | dayg-attnmini-1536 | 50.66 | 29.40% | 11.09 | screen only |
| 8192 | dayg-attnpack-1792 | 50.77 | 29.26% | 11.25 | screen only |
| 8192 | dayg-tilemini-1536 | 50.65 | 29.42% | 10.96 | screen only |
| 8192 | dayh-attnlow-1536 | 50.64 | 29.43% | 11.22 | screen only |
| 8192 | dayh-attnrow-1536 | 50.95 | 29.00% | 11.07 | screen only |
| 8192 | dayh-attnrowgemm-1536 | 50.84 | 29.15% | 11.17 | screen only |
| 8192 | dayh-attnrowwide-1792 | 50.86 | 29.12% | 11.35 | screen only |
| 8192 | dayh-attntrim-1536 | 50.95 | 29.01% | 11.17 | screen only |
| 8192 | dayi-attnbalance-1664 | 50.71 | 29.34% | 11.20 | screen only |
| 8192 | dayi-attnfast-1664 | 50.75 | 29.28% | 11.20 | screen only |
| 8192 | dayi-attnhistory-1536 | 50.81 | 29.19% | 11.08 | screen only |
| 8192 | dayi-attnkv-1664 | 50.78 | 29.23% | 11.13 | screen only |
| 8192 | dayi-attnnear-1664 | 50.72 | 29.33% | 11.45 | screen only |
| 8192 | dayi-attnwidth-1664 | 50.65 | 29.42% | 11.53 | screen only |
| 8192 | dayj-attnbar-1536 | 50.76 | 29.26% | 11.05 | screen only |
| 8192 | dayj-attnbarb-1536 | 50.93 | 29.03% | 11.15 | screen only |
| 8192 | dayj-attnbarc-1536 | 50.81 | 29.19% | 10.99 | screen only |
| 8192 | dayj-attnbarlow-1536 | 51.06 | 28.85% | 10.92 | screen only |
| 8192 | dayj-attnrect-1536 | 50.95 | 29.01% | 10.96 | screen only |
| 8192 | dayj-attnrectb-1536 | 50.92 | 29.05% | 10.94 | screen only |
| 8192 | dayj-attnrectc-1536 | 50.37 | 29.81% | 10.99 | audited |
| 8192 | dayj-attnrectd-1536 | 51.72 | 27.93% | 11.46 | screen only |
| 32704 | daye-tiledual-1536 | 307.04 | 19.64% | 12.97 | audited |
| 32704 | dayf-attnlean-1536 | 292.96 | 23.32% | 12.87 | audited |
| 32704 | dayj-attnrectc-1536 | 292.63 | 23.41% | 12.72 | audited |

## Audit coverage

- 8192 daya-flow-768. 64/64 predictions. Active cache and answer check passed.
- 8192 daye-tilerun-1792. 64/64 predictions. Active cache and answer check passed.
- 8192 dayf-attnlean-1536. 64/64 predictions. Active cache and answer check passed.
- 8192 dayj-attnrectc-1536. 64/64 predictions. Active cache and answer check passed.
- 8192 history. 64/64 predictions. Active cache and answer check passed.
- 32704 daya-flow-768. 48/64 predictions. Active cache and answer check failed.
- 32704 daya-flowd-1280. 64/64 predictions. Active cache and answer check passed.
- 32704 dayc-cast-1280. 64/64 predictions. Active cache and answer check passed.
- 32704 daye-tiledual-1536. 64/64 predictions. Active cache and answer check passed.
- 32704 dayf-attnlean-1536. 64/64 predictions. Active cache and answer check passed.
- 32704 dayh-attnlayer-896. 64/64 predictions. Active cache and answer check passed.
- 32704 dayi-attnfront-1152. 64/64 predictions. Active cache and answer check passed.
- 32704 dayj-attnrectc-1536. 64/64 predictions. Active cache and answer check passed.
- 32704 dayl-layer-768. 64/64 predictions. Active cache and answer check passed.
- 32704 grouped. 64/64 predictions. Active cache and answer check passed.

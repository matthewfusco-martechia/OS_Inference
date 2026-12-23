# Long-context attention on the AWS M4

Qwen3-14B 4-bit, 4-bit key/value cache, 4× YaRN, standard decoder. Each request starts with prepared token IDs in a fresh session. No prompt reuse. Startup, tokenization and networking are outside the timer.

Each row compares the original engine, the previous optimized build and the new candidate on the same document. Time is in seconds. Peak is the highest sampled process memory estimate in GiB, including mapped model pages.

## 8,192 tokens

original / dayj-attnrectc-1536 / dayo-attnstitchb-1536

| Input | Original | Previous | Candidate | Saved vs original | Peak GiB, all three | Exact answer |
|---|---:|---:|---:|---:|---:|---|
| dictionary | 71.763 | 50.480 | 50.300 | 29.91% | 9.35 / 10.79 / 10.89 | Yes |
| logbook | 71.767 | 50.706 | 50.366 | 29.82% | 9.35 / 10.98 / 11.10 | No |
| program | 71.772 | 50.603 | 53.019 | 26.13% | 9.35 / 11.20 / 11.24 | No |
| routing | 71.773 | 50.681 | 50.476 | 29.67% | 9.35 / 11.18 / 11.25 | No |
| Mean time and highest peak | 71.769 | 50.618 | 51.040 | 28.88% | 9.35 / 11.20 / 11.25 | 1/4 |

The 30% threshold for the mean was 50.238 s. Using each document’s own original time, the candidate saved more than 30% on 0/4 inputs. It was faster than the previous optimized build on 3/4. Mean times through 256 predictions were 94.11 / 72.96 / 73.38 s. Median decode rates were 11.41 / 11.41 / 11.41 tokens/s.

All 1,024 predictions agreed, counting forced tokens after the stop marker. Visible answers also matched. The separate routing audit matched 64 more predictions and a digest of 377,487,360 active cache bytes. It contributes no timing data.

## 32,704 tokens

original / dayf-attnlean-1536 / dayp-attnclip-768

| Input | Original | Previous | Candidate | Saved vs original | Peak GiB, all three | Exact answer |
|---|---:|---:|---:|---:|---:|---|
| dictionary | 382.061 | 292.764 | 277.432 | 27.39% | 10.57 / 12.82 / 15.04 | Yes |
| logbook | 382.063 | 293.112 | 275.825 | 27.81% | 10.57 / 12.84 / 14.15 | No |
| program | 382.069 | 292.888 | 276.961 | 27.51% | 10.57 / 12.84 / 14.27 | No |
| routing | 382.066 | 292.584 | 277.278 | 27.43% | 10.58 / 13.29 / 15.05 | No |
| Mean time and highest peak | 382.065 | 292.837 | 276.874 | 27.53% | 10.58 / 13.29 / 15.05 | 1/4 |

The 30% threshold for the mean was 267.446 s. Using each document’s own original time, the candidate saved more than 30% on 0/4 inputs. It was faster than the previous optimized build on 4/4. Mean times through 256 predictions were 410.76 / 321.59 / 305.63 s. Median decode rates were 8.89 / 8.87 / 8.87 tokens/s.

All 1,024 predictions agreed, counting forced tokens after the stop marker. Visible answers also matched. The separate routing audit matched 64 more predictions and a digest of 1,507,000,320 active cache bytes. It contributes no timing data.

Four documents at each length give a narrow comparison. Agreement includes the original engine’s errors. It does not establish accuracy on unseen tasks. Sampled memory can miss brief spikes.

## Exploratory runs

These single-input screenings use 64 predictions. Each percentage is relative to a separate pinned original on that screening input. Only the four-document comparisons above determine the result.

| Tokens | Configuration | Input count | Mean seconds | Saved | Peak GiB | Predictions matched |
|---:|---|---:|---:|---:|---:|---:|
| 8192 | dayn-attnmerge-1536 | 1 | 50.858 | 29.13% | 10.86 | 64/64 |
| 8192 | dayn-attnready-1536 | 1 | 50.919 | 29.04% | 10.98 | 64/64 |
| 8192 | dayn-attnstripe-1536 | 1 | 50.573 | 29.53% | 11.22 | 64/64 |
| 8192 | dayo-attnstitch-1536 | 1 | 50.534 | 29.58% | 10.79 | 64/64 |
| 8192 | dayo-attnstitchb-1536 | 1 | 50.188 | 30.06% | 10.89 | 64/64 |
| 32704 | daym-attnpre-1280 | 1 | 282.815 | 25.98% | 15.00 | 64/64 |
| 32704 | dayn-attnfitb-1024 | 1 | 276.194 | 27.71% | 15.28 | 64/64 |
| 32704 | dayn-attnfitb-512 | 1 | 276.681 | 27.58% | 14.89 | 64/64 |
| 32704 | dayp-attnclip-768 | 1 | 277.193 | 27.45% | 13.93 | 64/64 |

Failed or incomplete runs excluded from timing
- tune-00-8192-daym-attnmerge-1536

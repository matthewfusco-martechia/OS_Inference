# Extract four packed weight bytes together

This M5 Pro test changes only the unpacking step of the installed affine4 NAX loader. It keeps the existing on-disk format, 128-thread dispatches, allocation sizes, 64-coefficient groups, two staging banks, ordered matrix products, BF16 rounding and SwiGLU. The experimental path remains isolated from the application.

## What changes

Each input word holds four bytes, each with two four-bit codes. The old loader replicates the word across four lanes and uses shifts and masks to extract consecutive low and high codes. The [new loader](unpack.metal) first masks the word twice. Reading the results as four unsigned bytes gives all even and all odd positions. It applies the same FP32 scale to the low fields, the same scale divided by 16 to the high fields and the original bias to both. The final vectors interleave the results before writing to the original locations. There is no preconverted model or activation permutation.

The earlier byte experiment changed the staging loop as well as duplicating low and high bytes before masking. The [register palette](../ProjectPalette/README.md) used additional cross-lane selections. Here two 32-bit masks replace vector shift and mask expressions for each eight coefficients. A compiler could already remove some of that work. The byte conversion and interleave can also cost time. Only a timed comparison can establish the direction.

## Frozen test

Use the [previous real-weight contract](../ProjectProducers/README.md), with the primary comparison changing all three projections. Use checkpoint layers 0, 19 and 38 with seeded synthetic BF16 inputs, full and tail widths 2048/2047 or 2044/2043 and the same original packed controls. Check all nine real-weight coefficient expansions, ordered FP32 gates, up and down products and BF16 outputs. Require 480 exact warm and measured results across the complete study before considering either length. Compare AB, BA, BA, AB after one warm pair for each of four roles. No second choice of arm after a failure.

At each length require lower aggregate time in both orders and at least four of six wins including two of three full widths. Weight full to tail 3 to 1 or 15 to 1. Require no higher peak incremental MLX allocation at any primary shape. The full block needs at least 4.49% less time at 8K or 6.19% at 32K and at least 3% projected savings against the earlier exclusive FFN share. This screen measures block completion and MLX allocation growth. It cannot establish time to first token, process memory or answer quality.

## Reproduce

Use the research checkout with Python 3.11 or later. The optional parent check reconstructs the two private Metal adapters in memory and verifies the pinned control sources. Keep generated SDK and MLX sources in the private build directory.

~~~sh
R="$PWD/Research/ProjectWordDecode"
python3 -I -B -S "$R/test_probe.py"
python3 -I -B -S "$R/test_probe.py" --parent "$PB"
~~~

The coordinator stages and builds once in the registered pbench directory under the existing AC and single-device controls. Set both queue flags and select an unused absolute OUT. The expected stage digest is `2648f3ae0d1431ec0a49588f7c1da2e1cbac4281d334196b2ef1bdf56cd204a9`.

~~~sh
cd "$PB"
python3 -I -B -S "$R/probe.py" stage .
bash "$LOCK" bash worddecode/build.sh
PIN=$(python3 -I -B -S "$R/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile bash "$LOCK" python3 -I -B -S "$R/probe.py" run . "$OUT" --pin "$PIN"
python3 -I -B -S "$R/probe.py" replay "$OUT" --pin "$PIN" --evidence "$STAMP"
~~~

Use the returned evidence digest as STAMP and preserve rejected runs. The replay uses no model, build or device. If the primary comparison qualifies, the next step is a separately registered first-read trial with both control documents, reversed order, identical predictions, active cache checks and the existing memory and power controls.

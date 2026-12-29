# Serial research build verification

**Question.** Can a new serial probe from the integrated tree be attributed to the intended sources and dependency products? The [historical checks](../BenchmarkInputs/README.md) cover specific experiments. They do not establish the provenance of a new binary. Preserve the two existing Release roles and keep the controls independent.

## Reproduce the offline checks

Run from a checkout containing this directory with Python 3.11 or newer. Set INTEGRATED to the absolute physical path of a trusted integrated checkout. Its recorded serial input set corresponds to [development at 8c9a742](https://github.com/matthewfusco-martechia/OS_Inference/commit/8c9a74217dfbd880b2ddad001b404e18066ed6a8). The research branch at [e6b6654](https://github.com/matthewfusco-martechia/OS_Inference/commit/e6b66542f336635d382bb4044d6d965d921994eb) has a different engine.

~~~sh
D=Research/SerialBuildInputs
python3 -I -B -S "$D/test_serial.py"
python3 -I -B -S "$D/serial.py" --source "$INTEGRATED" | shasum -a 256
~~~

The expected source receipt digest is `32c756ce9e572c5e27e2644b113c394f29fe80bb2c628fa1bc0fda15a1f32920`. It lists the required groups. Only the separate input check below inspects the local products.

## What to record

Use [serial.py](serial.py) from a trusted working tree. It does not invoke a compiler, execute a supplied artifact, schedule jobs or read model weights. The caller must acquire the actual 12 checkout revisions and establish trusted, stable inputs. Do not synthesize those observations from the expected lockfile.

1. In an independent deployment check, verify both historical roles against the pinned plans and reject both incorrect swaps. Verify the integrated native and kernel inventories independently. Preserve historical sources, including the source role used by the prior admission study.
2. With a disposable copy of the project build, call `inputs(root, xcode, revisions)` before and after compilation. Use absolute physical Path values and a dictionary of lowercase package identities to actual full commit IDs. Match the project package lockfile and the registered project build products. Record the selected Xcode and SDK, resolved compiler and linker versions, flags and build script digest. Reject symlink substitution, extra compiler inputs or changes between observations.
3. Require a fresh output location and a clean module cache. Under the existing device supervisor use the serial variant of [build.sh](../../scripts/project/build.sh) in the **integrated** tree. Independently repeat the six C++ and Objective-C++ compilations in separate scratch with the same sources and flags.
4. Run `outputs(root, xcode, folder, repeat)` on the two fresh locations. Check the object bytes, arm64 Mach-O headers and file types, the concatenated Swift reader, module map and three bundle destinations. Keep paths and raw build logs private. Bind the result to the actual build transcript and input receipt. Independently verify the new executable and all ten model inputs through [registration.py](../../scripts/project/registration.py) under the same supervisor.

## Offline result and limit

The integrated source matched 25 selected files including the serial recipe. The imported products matched 20 objects, 51 files in 17 Swift modules, 33 headers and module definitions and seven files in three resource bundles. The combined input receipt hash using compact sorted JSON without a trailing newline was `6d59eac52fa48393a4cd7d06061c4e9ba275af9176927840005ee1048b67b51b`. Three controls correctly refused the research source tree, the order-study products and a changed declared package revision. Thirteen portable tests cover the inventory and synthetic output failures.

**Keep the deployment on hold.** This check verifies selected inputs at observation time. It cannot prove a compiler consumed them, establish bitwise reproducibility of a complete Swift executable, verify a signature or authorize a device run. No real build or output parity follows from this offline result. Keep the original deployment available until a separate locked pilot verifies fresh and fallback output against reviewed references.

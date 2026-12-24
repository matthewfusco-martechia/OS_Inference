"""Use the same isolated harness and counters with a new holdout and frozen matrix controls.

Invoke in qwen with the same actions as ff_run.py. For offline replay use
sync_run.py verify DIRECTORY --require-complete --plans-sha256 DIGEST.
"""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    verify = sys.argv[1:2] == ["verify"]
    if verify:
        del sys.argv[1]
    script = "ff_verify.py" if verify else "ff_run.py"
    runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__", init_globals={"study":"sync"})

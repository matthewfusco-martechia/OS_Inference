"""Compare the project planner with the pinned MLX-LM chunk driver offline.

python3 -I -B -S tests/project/check_plans.py PATH_TO_MLX_SWIFT_LM
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
PIN = "aba2b682492597e1526333eb4370660d9d4bde03ed1dfed5196d9981edc057ff"


def check(checkout):
    driver = checkout / "Libraries/MLXLMCommon/PrefillParameters.swift"
    if sha256(driver.read_bytes()).hexdigest() != PIN:
        raise ValueError("Unexpected PrefillParameters.swift")
    plan = ROOT / "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectPlan.swift"
    tests = ROOT / "tests/project/ProjectPlanTests.swift"
    build = ROOT / ".build"
    build.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=build) as tmp:
        folder = Path(tmp)
        stub = folder / "Counter.swift"
        stub.write_text("""public enum Memory {
    nonisolated(unsafe) public private(set) static var clears = 0
    public static func clearCache() { clears += 1 }
}
""")
        # Keep the pinned source unchanged. The only MLX call is clearCache.
        compiler = ["swiftc", "-parse-as-library", "-module-cache-path", folder / "modules"]
        subprocess.run([*compiler, "-emit-object", "-module-name", "MLX",
                        "-emit-module", "-emit-module-path", folder / "MLX.swiftmodule",
                        stub, "-o", folder / "Counter.o"], check=True)
        subprocess.run([*compiler, "-package-name", "ProjectTests", "-I", folder,
                        driver, plan, tests, folder / "Counter.o", "-o", folder / "check"], check=True)
        subprocess.run([folder / "check"], check=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Expected the mlx-swift-lm checkout path")
    check(Path(sys.argv[1]))

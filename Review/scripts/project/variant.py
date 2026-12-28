"""Choose a separate compiled probe without changing the frozen campaign driver."""
import argparse
import importlib.util
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location("project_campaign", Path(__file__).with_name("campaign.py"))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("size", type=int, choices=(8192, 32704))
    parser.add_argument("phase", choices=sorted(driver.SEQUENCES))
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    driver.PROBE = args.binary.resolve()
    driver.campaign(args.fixtures.resolve(), args.folder.resolve(), args.size, args.phase)

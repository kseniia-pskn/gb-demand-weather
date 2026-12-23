"""Run the analyses from a frozen input cache or a verified download."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions. Unset PYTHONOPTIMIZE and omit -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Check the existing raw/ snapshot without contacting data providers.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify data and recompute the time axis without training.",
    )
    opts = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ["LC_ALL"] = "C"

    def run(name, *args):
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, name + ".py", *args], check=True)

    run("fetch_inputs", *(["--offline"] if opts.offline else []))
    run("audit")
    if opts.check_only:
        return
    for step in ("fit", "evaluate", "extend", "diagnostics", "lagged", "check"):
        run(step)


if __name__ == "__main__":
    main()

"""Run the original simulation checks in an isolated directory."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

from replay_field import MANIFEST, RAW, ROOT, run_program, stage_event


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/initial"))
    parser.add_argument("--study", action="store_true", help="Also rerun the initial feasibility and simulation study")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a new output directory. Existing results are kept.")
    shutil.copytree(ROOT / "analysis" / "initial", out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # The pilot and B12 contain the same original event bytes.
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pilot = next(record for record in records if record["run"] == "B12")
    stage_event(pilot, RAW, out / "examples" / "FileC031.txt")
    run_program(["-m", "unittest", "discover", "-s", "tests", "-v"], out, out / "validation.log")
    if args.study:
        run_program(["study.py"], out, out / "study_replay.log")
    print(f"Initial simulation checks complete. Results in {out}")


if __name__ == "__main__":
    main()

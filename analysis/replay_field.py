"""Replay the five-run CosmicWatch analysis from the repository's event files."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "analysis" / "field"
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "raw_file_manifest.json"


def stage_event(record, raw_dir, target):
    """Copy a plain or gzip-compressed stream and verify its original bytes."""
    names = (record["original_filename"], record["corrected_analysis_filename"])
    candidates = [raw_dir / (name + suffix) for name in names for suffix in ("", ".gz")]
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        expected = raw_dir / names[0]
        raise SystemExit(f"Missing run {record['run']}: expected {expected} or {expected}.gz")

    digest = hashlib.sha256()
    size = 0
    source_stream = gzip.open(source, "rb") if source.suffix == ".gz" else source.open("rb")
    with source_stream as event_stream, target.open("xb") as output:
        for block in iter(lambda: event_stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
            output.write(block)
    if size != record["bytes"] or digest.hexdigest() != record["sha256"]:
        target.unlink()
        raise SystemExit(f"Original-byte checksum mismatch for {source.name}")


def run_program(arguments, cwd, log):
    """Run a local Python entry point and keep its output beside the replay."""
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, *arguments], cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise SystemExit(f"Replay failed in {arguments[0]}. See {log}.")
    print(log.name, "passed", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW, help="Directory with the five .txt or .txt.gz event files")
    parser.add_argument("--out", type=Path, default=Path("runs/field"), help="New output directory (default: runs/field)")
    parser.add_argument("--fit-roofs", action="store_true", help="Rerun the vertical roof scan and tilted prediction")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a new output directory. Existing results are kept.")
    out.mkdir(parents=True)

    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    logs = out / "logs"
    logs.mkdir()
    for record in records:
        stage_event(record, args.raw, logs / record["corrected_analysis_filename"])
    print(f"Verified {len(records)} original event streams", flush=True)

    for folder in ("cw", "configs", "weather"):
        shutil.copytree(FIELD / folder, out / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for program in FIELD.glob("*.py"):
        shutil.copyfile(program, out / program.name)

    run_program(["analyze_field.py", "--input", "logs", "--output", "baseline"], out, out / "reduction.log")
    run_program(["check_environment.py"], out, out / "environment.log")
    if args.fit_roofs:
        # This saved preliminary check supplies the historical normalization scenario.
        initial_model = "baseline/field_simulation.json"
        shutil.copyfile(FIELD / initial_model, out / initial_model)
        run_program(["fit_roofs.py"], out, out / "roof_fit.log")
        run_program(["plot_roof_fit.py"], out, out / "roof_figures.log")

    run_program(
        [str(ROOT / "analysis" / "audit_data.py"), "--field", str(out), "--out", str(out / "audit")],
        out,
        out / "audit.log",
    )
    status = {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_event_streams_verified": len(records),
        "field_reduction": "replayed",
        "pulse_audit": "replayed",
        "roof_scan": "replayed" if args.fit_roofs else "archived results in analysis/field/results",
    }
    (out / "replay_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Replay complete. Results in {out}")


if __name__ == "__main__":
    main()

# Reproduce the experiment analysis

## Main field analysis

Use Python 3.12 and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python analysis/replay_field.py
```

The entry point expands the five gzip files to `runs/field/logs/`. It verifies the SHA-256 hash and byte count of each original stream and assigns the corrected analysis filename from `data/raw_file_manifest.json`. It then runs the original reduction, the environment check, and the pulse audit. All weather inputs are stored in the repository. Allow about 200 MB of disk space for each complete replay directory.

| Output | Contents |
| --- | --- |
| `runs/field/baseline/` | Run counts, weather joins, live exposures, rates, and voltage-cut comparisons |
| `runs/field/results/` | Environmental exposures and rate ratios, sensitivity tables, and matched external records |
| `runs/field/audit/data/` | Independent pulse-bin, temperature-bin, shape-test, and bootstrap calculations |
| `runs/field/audit/figures/` | Regenerated figures using the archived simulation inputs and replayed event counts |
| `runs/field/replay_status.json` | Completed steps for this replay |

Use `--out runs/another-replay` to repeat the calculation in a new directory. To use your own copy of the original logs, pass `--raw PATH_TO_LOGS`. Either original plain text or gzip is accepted. Original event bytes are checked in both cases.

## Roof fits and prediction

```bash
python analysis/replay_field.py --fit-roofs --out runs/full-field
```

This adds the full vertical roof scan, independent Monte Carlo integrations, tilt prediction, and roof fit figures. It uses the original scan and verification seeds and the saved prefit normalization check. The fitted geometry files are written to `runs/full-field/fitted_configs/`. The archived per-run predictions are in the comparison table. [Per-run fits](../analysis/field/results/roof_fit_by_run.csv)

The audit evaluates the archived chord-response fractions and recalculates the conditional tilt deviance. It uses the saved nominal chord prediction because the original kernel-fitting executable was unavailable.

To run a single transport calculation, use the simulation command from its directory.

```bash
cd analysis/field
python -m cw simulate fitted_configs/baker.json --position upper --rays 32768 --seed 813
```

## Initial simulation validation

From the repository root, run the original unit tests with the saved pilot stream.

```bash
python analysis/replay_initial.py
```

This uses the verified B12 bytes for the original `FileC031.txt` pilot fixture. Add `--study --out runs/initial-study` to regenerate the initial feasibility study and plots. The snapshot and its identifiable versions and tests are under [analysis/initial/](../analysis/initial/).

The dated lab notebook provides the complete experiment chronology, model assumptions, equations, and uncertainty ledger. [Notebook](../notebook/CosmicWatch_813_Notebook.pdf) · [Source and build instructions](../notebook/README.md)

## Repository verification

The December 9, 2026 check recovered all five original event streams byte for byte. Replayed numeric tables matched the saved run counts, live exposures, atmospheric corrections, roof fits, tilt predictions, pulse bins, shape tests, temperature comparisons, and archived chord fractions. The field comparison used a relative tolerance of $10^{-10}$ and an absolute tolerance of $10^{-12}$. The initial suite passed 27 tests, and the 71-page notebook rebuilt with working internal links. [Tested Python dependencies](../data/software_environment.json) · [Repository file checksums](../data/archive_manifest.csv)

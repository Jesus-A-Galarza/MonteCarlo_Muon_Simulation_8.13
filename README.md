# CosmicWatch measurements in MIT buildings

**MIT 8.13 Junior Laboratory · November 2026 · Jesus A. Galarza**

Can a muon transport model calibrated on vertical CosmicWatch measurements predict what happens when the telescope is tilted? This project compares coincidence rates and pulse heights at Baker House, Hayden Library, and Junior Lab. It then tests the model on a separate Baker run tilted by approximately 25°.

## Measurements and results

Five event streams contain **71,624 coincidences over 127.16 live hours**. The primary comparison standardizes rates for pressure and a regional atmospheric temperature proxy. Pressure alone brings the repeated vertical Baker rates into counting agreement.

| Comparison | Standardized rate ratio | 95% counting interval |
| --- | ---: | ---: |
| Late Baker / early Baker | 1.0022 | 0.9812–1.0236 |
| Hayden / pooled vertical Baker | 0.8941 | 0.8733–0.9153 |
| Junior Lab / pooled vertical Baker | 0.8984 | 0.8799–0.9174 |
| Tilted Baker / pooled vertical Baker | 0.9431 | 0.9123–0.9748 |

The concrete-equivalent fits agree with the four vertical run rates within 0.30%. The transport model predicts **3,439 coincidences** for the tilt run held out of the fit, which recorded **3,812**. The discrepancy motivates checks of spacing, alignment, angle, and detector response. The fitted material parameters depend on those assumptions and the adopted flux scale.

![Tilted Baker pulse fractions and rate. The observed rate ratio is higher than either nominal model prediction.](figures/tilt_shape_and_rate.png)

## Explore the project

| Material | Location |
| --- | --- |
| Dated experiment record, apparatus, and analysis decisions | [Lab notebook PDF](notebook/CosmicWatch_813_Notebook.pdf) · [LaTeX source](notebook/) |
| Run manifest, five original detector logs, and field definitions | [Data guide](data/README.md) |
| Measured rates, pulse bins, and model results | [Results guide](docs/RESULTS.md) |
| Experiment methods and source attribution | [Methods](docs/METHODS.md) · [Sources](docs/SOURCES.md) |
| Reduction, environmental checks, simulation, and fitted configurations | [Analysis code and archived outputs](analysis/) |
| Final 8.13 summary paper | [Reserved paper folder](paper/) |

## Reproduce the analysis

Run these commands from the repository root with Python 3.12. The included gzip files contain the original event bytes. The replay checks their SHA-256 hashes and writes its own results under `runs/`.

```bash
python -m pip install -r requirements.txt
python analysis/replay_field.py
```

The default replay regenerates exposure, rates, pulse statistics, and plots. Add `--fit-roofs --out runs/full-field` to rerun the roof scan and held-out transport calculation. The stored chord template can be evaluated using the saved pulse counts. Its original response-fitting code was unavailable. [Reproduction guide](docs/REPRODUCE.md)

For the initial upload, extract the repository ZIP and commit the contents of `CosmicWatch-813/`. [GitHub upload instructions](docs/GITHUB_UPLOAD.md)

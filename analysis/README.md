# Analysis code and records

| Location | Contents |
| --- | --- |
| [replay_field.py](replay_field.py) | Verify and unpack the raw files, run the field reduction, and call the pulse audit |
| [audit_data.py](audit_data.py) | Recalculate pulse histograms, shape tests, board-temperature checks, and the deficit bootstrap |
| [field/analyze_field.py](field/analyze_field.py) | Continuity checks, native event parsing, live-time and pressure reduction |
| [field/check_environment.py](field/check_environment.py) | Align meteorology and cosmic-variability records with the acquisition times |
| [field/cw/](field/cw/) | Monte Carlo source, finite detector geometry, materials, and transport |
| [field/configs/](field/configs/) · [field/fitted_configs/](field/fitted_configs/) | Initial material geometries and the retained vertical fits |
| [field/fit_roofs.py](field/fit_roofs.py) | Fit the vertical rates and evaluate the held-out tilt |
| [field/baseline/](field/baseline/) · [field/results/](field/results/) | Saved intermediate and final numeric products for the corrected run manifest |
| [field/weather/](field/weather/) | Saved external input records used in the analysis |
| [initial/](initial/) | Earlier feasibility, source checks, references, and the 27-test simulation suite |
| [scenarios/](scenarios/) | Archived follow-up studies and earlier results |

The primary field results use the corrected B09 start on November 9. The original file labeled November 10 appears under its original name in the raw archive. A dated earlier roof-fit snapshot is available in the scenario archive for comparison. [Reproduction commands](../docs/REPRODUCE.md) · [Raw file manifest](../data/raw_file_manifest.json)

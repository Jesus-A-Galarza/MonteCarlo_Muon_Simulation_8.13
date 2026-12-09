# Results guide

## Coincidence rates

The primary vertical Baker reference combines B09 and B17 by adding counts and effective exposures. Its standardized rate is 0.162239 Hz with a counting standard error of 0.000735 Hz. Hayden gives 0.145059 Hz and Junior Lab 0.145763 Hz. The notebook records uncorrected rates, pressure-only rates, the atmospheric temperature scenario, and counting intervals for their ratios. [Run results](../analysis/field/results/run_environment.csv) · [Coefficient sweep](../analysis/field/results/environment_sensitivity.csv)

The late/early Baker ratio changes from 0.9732 using live time alone to 0.9961 with pressure and 1.0022 with pressure and the atmospheric temperature proxy. The modeled temperature coefficient has a broad constraint from these runs. The environmental scenarios show that the main location differences persist across the treatments tested. [Environmental results](../analysis/field/results/environment_results.json)

## Pulse response

With the same environmental exposure for every voltage interval, pulses below 40 mV account for 76.04% of the Baker-minus-Hayden rate difference. Its counting-only bootstrap interval is 66.1–87.5%. Those pulses make up 60.44% of the Baker reference. The 40 mV boundary is an exploratory division of the measured voltage distribution. [Pulse counts](../data/all_pulse_counts.csv) · [Deficit plot](../notebook/figures/hayden_deficit_and_uncertainty.pdf)

The common-shape test conditions on the count totals. Junior Lab versus pooled Baker gives Holm-adjusted $p=0.00690$ in the four-comparison family. Comparing Junior Lab and late Baker within a shared 30–32 °C board temperature band also shows a shape difference (unadjusted $p=0.00228$). Board temperature measures the electronics environment. It gives incomplete information about SiPM gain and sensor temperature. [Shape tests](../data/shape_tests_audit.csv) · [Temperature plot](../notebook/figures/board_temperature_check.pdf)

## Vertical calibration and tilted prediction

| Site | Fitted roof parameter | Standardized data | Reintegrated model rate |
| --- | ---: | ---: | ---: |
| Baker House | 38 cm | 0.162239 Hz | 0.162449 Hz |
| Hayden Library | 105 cm | 0.145059 Hz | 0.145219 Hz |
| Junior Lab | 86 cm | 0.145763 Hz | 0.146023 Hz |

These fits use concrete at 2.30 g/cm³ with fixed site geometries, nominal detector settings, and unit flux scale. The thicknesses are effective parameters. The slopes and separate spacing and normalization scenarios show how strongly the inference depends on the assumed response. [Roof fit table](../analysis/field/results/roof_fit_summary.csv) · [Normalization sensitivity](../analysis/field/results/normalization_sensitivity.csv)

The model estimate for B12 is 0.138054 Hz and the measured standardized rate is 0.153011 Hz. The observed tilt/vertical ratio is 0.9431 and the fitted transport calculation gives 0.8498. The nominal chord response gives 0.8534 while its normalized pulse fractions are close to the measured tilt spectrum. The two observables test different model features. A tilt of about 25° describes the pointing axis. The accepted angular spread is a model property, and the actual pointing uncertainty is unrecorded. [Per-run comparisons](../analysis/field/results/roof_fit_by_run.csv) · [Tilt results](../analysis/field/results/roof_check_results.json) · [Comparison figure](../notebook/figures/tilt_shape_and_rate.pdf)

At 3 cm active-center separation, the nominal vertical open-sky model has a median accepted zenith angle of 24.95° and a 90th percentile of 42.96°. These quantiles describe the simulated directions of accepted tracks. [Original acceptance scan](../analysis/initial/results/acceptance.csv)

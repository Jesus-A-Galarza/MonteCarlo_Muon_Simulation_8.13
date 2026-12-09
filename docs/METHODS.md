# Analysis methods

## Reduction and exposure

The logging detector records one event stream with high and low gain ADC channels, elapsed time, estimated peak voltage, and a coincidence flag. A selected event has `Coincident == 1`. Live time equals elapsed duration minus the busy time summed over all logged triggers. Both singles and coincidences occupy the logger. The partner detector's busy time remains an efficiency uncertainty.

The analysis converts the manifest starts from EST to UTC, splits the streams into five-minute bins, and uses actual live seconds in each bin. Let $N$ be the coincident count, $L_i$ be live seconds in bin $i$, and $P_i$ and $T_i$ be the external pressure and atmospheric temperature proxy. The common-condition rate uses effective exposure

$$
\mathcal E = \sum_i L_i \exp\!\left[\beta(P_i-P_0)+\alpha(T_i-T_0)\right],
\qquad R_0=\frac{N}{\mathcal E}.
$$

The saved Boston Logan ASOS `mslp` field measures mean sea-level pressure in hPa. The model uses $P_0=1013.25$ hPa and $\beta=-0.00141$ per hPa. The KOKX rawinsonde proxy is the mass-weighted column temperature in kelvin, approximated by integrating temperature over the 0–1000 hPa pressure interval. It uses $T_0=250.6342$ K and an adopted $\alpha=-0.0030$ per K. The archive also holds pressure-only and coefficient-scan results. The logger's BMP280 temperature is a separate detector response diagnostic.

Rates use Poisson counting uncertainties. Pairwise ratio intervals condition on the total of the two counts. Reference runs share counting error across site comparisons. Parameter scans and Monte Carlo errors quantify sensitivities and numerical precision separately.

## Transport and acceptance

The code samples trajectories through two nominal 5 × 5 × 1 cm scintillators. Their active centers are separated by 3 cm in the nominal model. The Guan sea-level muon intensity supplies the energy and zenith-angle distribution. For each trajectory the mass column is the integral of density along the path, in g/cm². The code uses tabulated continuous-slowing-down ranges to find the incident energy needed to traverse that material.

The expected rate integrates the incident spectrum over accepted positions, directions, and energies. The nominal 0.25 MeV deposit in each scintillator is a trigger surrogate. The efficiency, alignment, and material layouts are assumed. A roof scan varies the effective thickness at each site against the vertical rates and uses independent simulation seeds to check numerical integration. The separate tilt stream tests the prediction after that calibration.

The chord response models pulse amplitude through the path length in the scintillator and a response anchored to the vertical Baker spectrum. Its archived template gives a predicted probability for each of the twelve pulse bins. The archive retains that output and the code to compare it to measured counts. The original kernel fit is unavailable. [Detailed notebook](../notebook/CosmicWatch_813_Notebook.pdf) · [Code](../analysis/field/) · [Sources](SOURCES.md)

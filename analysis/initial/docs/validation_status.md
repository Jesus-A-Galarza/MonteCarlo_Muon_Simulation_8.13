# Validation and delivery status

Final checks were executed on 17 November 2026. Run `python -m unittest discover -s tests -v` and `python study.py` from the project root to reproduce the numerical checks and study outputs.

| Requirement | Executed evidence | Scope of the result |
|---|---|---|
| Ground muon source | Horizontal flux 0.802 cm⁻² min⁻¹. Vertical flux above 1 GeV/c 60.37 m⁻² s⁻¹ sr⁻¹. Six BESS spectrum residuals span −2.3% to +15.8%. | Published flux and spectrum checks. The sub-0.5 GeV source requires a local systematic assessment. |
| Angular distribution | Integrated intensity ratios at 30°, 45°, 60° are 0.735, 0.476, 0.227. | Compared with the approximate cos² law. The simulation retains energy-angle correlation. |
| Pair acceptance | At 3 cm active-center spacing, independent directional quadrature gives 27.841 cm² sr. Endpoint Monte Carlo gives 27.892 ± 0.071 cm² sr. | Agreement for the stated midplane-crossing geometry. Side-only and stopping triggers need a fuller response model. |
| Open-sky rate | Nominal prediction 0.17607 ± 0.00064 Hz. Visible rooftop bins in the supplied manual total about 0.18825 Hz. | Plausible rate scale. Unknown published spacing and non-muon content prevent an instrument-matched absolute validation. |
| Material ranges | Bundled PDG tables, independently checked numeric anchors, round-trip range inversion, and ordered multi-material transport. | Tests table ingestion and deterministic CSDA propagation. Brick, wood and reinforced concrete use the documented composition approximations. |
| Known absorber | Water-tower relative slope −0.000855 cm⁻¹ versus published −0.000900 cm⁻¹, a 5.0% difference in magnitude. | Approximate telescope folding. This discrepancy does not establish 5% accuracy for thin concrete or steel. |
| Geometry | Known and inclined ray lengths, rotated boxes, air, voids, overlap precedence, detector movement and invalid placements. | Numerical geometry tests. The MIT building configurations remain provisional local sections. |
| Statistics and logs | Exact Poisson and conditional ratio intervals, live time from all trigger dead times, continued-file boundaries, pressure sensitivity, shared-reference errors and seeded convergence. | 27 automated tests pass. Partner-detector busy time and experimental stop boundaries require field records. |
| Interface | Browser checks of station and thickness edits, recalculation, 3D canvas, map calculation, add/remove, configuration save and CSV export. | Actual local server requests succeeded with no JavaScript errors in the checked workflow. |

The source references, conventions and limitations are in [physics_and_validation.md](physics_and_validation.md). Executed numeric values are in `results/`, including `validation.json`, `acceptance.csv`, `pdg_anchors.csv`, `water_benchmark.csv` and `tests.txt`.

| Stage | Delivered | Remaining experimental dependency |
|---|---|---|
| A, research and feasibility | Building evidence, access register, 6/12/24/48-hour sensitivity and a four-day plan. | Authorized local sections, exact station access, active spacing and detector settings. |
| B, physics simulation | Ground source, editable materials and solids, ordered range transport, singles and coincidences. | A matched local open-sky and known-absorber check of the actual pair. |
| C, building configurations | Hayden, Baker and Building 4 sections, uncertainty ranges and before/after comparison. | Replace the assumed slab/roof thicknesses, edges and station coordinates using drawings or measurements. |
| D, data comparison | Native file importer, live-time rates, manifests, reference normalization, ratio intervals and comparison plots. | Multi-position recordings. The supplied run has no verified outdoor or building metadata. |
| E, interface and maps | Working local browser application, JSON configuration import/export, 3D view and recalculated spatial grids. | Maps describe the configured forward model. Survey accuracy controls their interpretation. |
| F, advanced physics | Quantitative estimates of scattering and decay, plus documented routes through Geant4 and CORSIKA. | Straggling, scattering transport, detector electronics and mixed-particle shower simulations remain extensions. |

For four days, use two indoor positions in one stack and one repeated outdoor reference. The recommended recording sequence is 10 h outdoors, 18 h upper, 36 h lower, 18 h upper, 10 h outdoors, with 4 h reserved for moves and checks. At the supplied wall rate, 36 h per indoor position gives 1.03% ratio counting error near equal rates, a 3.05% median 3σ deficit threshold, and a 5.06% median 5σ threshold before systematic errors.

The nominal Baker lower/upper ratio is 0.879. Geometry draws alone span 0.834–0.911 between their 5th and 95th percentiles. These are consequences of the supplied input ranges. The rate cannot uniquely distinguish density, thickness and composition. A fixed-material thickness fit and a quantitative set of indistinguishable material stacks are included in the research report and `results/identifiability.json`.

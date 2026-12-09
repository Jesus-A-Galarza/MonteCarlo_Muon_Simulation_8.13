# Detector data

The five files under [raw/](raw/) are gzip-compressed copies of the original CosmicWatch text logs. The repository replay decompresses them and verifies the original byte count and SHA-256 hash for each stream. [Raw file manifest](raw_file_manifest.json)

| Run | Location | Start in EST, November 2026 | Nominal pose | Live h | Coincidences |
| --- | --- | --- | --- | ---: | ---: |
| B09 | Baker House, sixth floor | Nov 9, 16:30 | Vertical | 19.053 | 11,204 |
| H11 | Hayden Library, top floor | Nov 11, 13:00 | Vertical | 15.582 | 8,209 |
| B12 | Baker House, sixth floor | Nov 12, 07:00 | Approx. 25° tilt | 6.804 | 3,812 |
| J13 | Junior Lab, Building 4, presumed third floor | Nov 13, 16:00 | Vertical | 20.105 | 10,845 |
| B17 | Baker House, sixth floor | Nov 17, 13:00 | Vertical | 65.619 | 37,554 |

The original B09 filename includes `11_10_2026`. The corrected manifest uses November 9 at 16:30 EST and the replay creates a November 9 filename alias for the same event bytes. The `Time` and `Date` columns contain the detector clock values. The clock's 2019 calendar differs from the acquisition dates, so the analysis uses the manifest start and the elapsed timestamp. The archived `FileC031` pilot contains the same bytes as B12. It contributes to the five-run count once.

## Native fields

| Field | Meaning and unit |
| --- | --- |
| `Event` | Sequential trigger number |
| `Time`, `Date` | Detector calendar and clock fields stored by the firmware |
| `TimeStamp[ms]` | Elapsed milliseconds since boot |
| `ADC1`, `ADC2` | ADC codes from the high and low gain channels of the logging detector |
| `SiPM[mV]` | Estimated peak pulse voltage in mV for the logging detector |
| `Temp[C]` | Board sensor temperature in °C |
| `Pressure[Pa]` | Onboard sensor pressure in Pa |
| `DeadTime[us]` | Logged busy time in µs for the event |
| `Coincident` | 1 for a coincidence and 0 otherwise |
| `ID` | Identifier stored by the logging detector |

## Derived tables

- `*_raw_excerpt.csv` presents the first eight event rows for each run in a readable format.
- `*_five_minute_raw.csv` and `*_hourly_audit.csv` hold time-binned counts, exposure, and rates. `live_s` is measured logging-detector live time in seconds. `exposure_s` is the effective exposure after environmental standardization.
- [all_pulse_counts.csv](all_pulse_counts.csv) contains the observed counts per voltage interval. `Baker` pools B09 and B17. Intervals include the lower edge and exclude the upper edge. The last interval starts at 100 mV.
- [shape_tests_audit.csv](shape_tests_audit.csv) records the four likelihood-ratio tests of pulse shape and their Holm-adjusted p-values.
- [temperature_matched_odds.csv](temperature_matched_odds.csv) records the exploratory board-temperature diagnostics for pulses at or above 40 mV.
- [archived_tilt_transfer.csv](archived_tilt_transfer.csv) stores the separate chord model's predicted tilt fractions.
- [notebook_audit.json](notebook_audit.json) records the full pulse and temperature counts, bootstrap, and selected cross-checks.

The external weather records and five-minute exposure tables are under [analysis/field/](../analysis/field/). Their source and units are described in the [methods](../docs/METHODS.md).

[Repository file manifest](archive_manifest.csv) records the relative paths, sizes, and SHA-256 checksums for this release. [External source checksums](external_source_checksums.csv) identifies the original manual and optional city model.

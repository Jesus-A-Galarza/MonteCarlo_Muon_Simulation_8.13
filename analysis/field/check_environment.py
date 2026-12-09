"""Check weather and detector conditions; calculate exposure at reference conditions."""

from io import StringIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

from analyze_field import BETA, P0, TIMEZONE, weather_data
from cw.analysis import ratio_interval


ROOT = Path(__file__).resolve().parent
WEATHER = ROOT / 'weather'
RESULTS = ROOT / 'results'
BASELINE = ROOT / 'baseline'
SITE_RUNS = {'Baker': ('B09', 'B17'), 'Hayden': ('H11',), 'Junior Lab': ('J13',)}
STATIONS = ('KOKX', 'KGYX', 'KALB')
ALPHA = -0.003
PRECIP_COLUMN = 'p01i'


def rawinsondes():
    """Approximate mass weighting by integrating temperature in pressure."""
    rows = []
    p = np.arange(1001)
    for station in STATIONS:
        data = pd.read_csv(WEATHER / f'{station}_raw.csv', na_values=['M'])
        data['utc'] = pd.to_datetime(data.validUTC, utc=True)
        for utc, frame in data.groupby('utc'):
            data_pt = frame[['pressure_mb', 'tmpc']].dropna()
            data_pt = data_pt[data_pt.pressure_mb > 0]
            profile = data_pt.groupby('pressure_mb').tmpc.mean().sort_index()
            if len(profile) < 2:
                continue
            pressure = profile.index.to_numpy()
            temp = np.interp(np.log(np.maximum(p, 1)), np.log(pressure), profile + 273.15)
            usable_low = (len(profile) >= 12 and pressure[0] <= 100 and pressure[-1] >= 950
                          and np.diff(pressure).max() <= 160)
            usable_full = usable_low and pressure[0] <= 25
            rows.append(dict(
                station=station, utc=utc, minimum_hpa=pressure[0], maximum_hpa=pressure[-1],
                temperature_levels=len(profile),
                mass_0_1000_k=trapezoid(temp, p)/1000 if usable_full else np.nan,
                mass_100_1000_k=trapezoid(temp[100:], p[100:])/900 if usable_low else np.nan,
            ))
    return pd.DataFrame(rows)


def interpolate(clock, series, max_gap_hours):
    series = series.dropna().sort_index()
    t = series.index.to_numpy(dtype='datetime64[ns]').astype('int64')
    q = clock.to_numpy(dtype='datetime64[ns]').astype('int64')
    i = np.searchsorted(t, q, side='right')
    if (i == 0).any() or (i == len(t)).any():
        raise ValueError(f'Unbracketed weather records in {series.name}')
    if (t[i]-t[i-1] > max_gap_hours * 3600e9).any():
        raise ValueError(f'Weather record gap exceeds {max_gap_hours} h in {series.name}')
    return np.interp(q, t, series.to_numpy())


def neutron_hourly():
    lines = (WEATHER / 'nmdb_raw.txt').read_text().splitlines()
    rows = '\n'.join(line for line in lines if re.match(r'^2026-11-\d\d \d\d:', line))
    data = pd.read_csv(StringIO(rows), sep=';', names=['utc', 'newk', 'oulu'],
                       na_values=['null', '  null', 'None'], skipinitialspace=True)
    data['utc'] = pd.to_datetime(data.utc, utc=True)
    if data.utc.duplicated().any() or len(data) != 312:
        raise ValueError('Unexpected NMDB time series')
    for station in ('newk', 'oulu'):
        data[station] = pd.to_numeric(data[station], errors='coerce')
        data.loc[data[station] <= 0, station] = np.nan
    return data.set_index('utc').sort_index()


def kp_series():
    data = json.loads((WEATHER / 'kp_raw.json').read_text())
    return pd.Series(data['Kp'], index=pd.to_datetime(data['datetime'], utc=True), name='kp')


def weighted(group, variable):
    valid = group[variable].notna()
    return float(np.average(group.loc[valid, variable], weights=group.loc[valid, 'live_s']))


def rates(group, exposure='exposure_primary_s'):
    n = int(group.coinc_ge_0_mv.sum())
    live = float(group[exposure].sum())
    return dict(count=n, exposure_s=live, rate_hz=n/live, se_hz=np.sqrt(n)/live)


def rate_ratio(a, b, exposure='exposure_primary_s'):
    x, y = (rates(g, exposure) for g in (a, b))
    ratio = x['rate_hz']/y['rate_hz']
    return dict(ratio=ratio, ci95=ratio_interval(x['count'], x['exposure_s'], y['count'], y['exposure_s']))


def profile_effect(table, feature, offset, search_scale):
    """Hourly conditional Poisson likelihood with a free rate for each run."""
    runs = []
    for _, g in table.groupby('run'):
        x = g[feature].to_numpy() - weighted(g, feature)
        k = (g.elapsed_start_s.to_numpy() // 3600).astype(int)
        y = np.bincount(k, weights=g.coinc_ge_0_mv.to_numpy())
        runs.append((x, k, y, g[offset].to_numpy()))

    def nll(c):
        total = 0.
        for x, k, y, weight in runs:
            e = np.bincount(k, weights=weight * np.exp(c*x))
            total -= np.dot(y, np.log(e/e.sum()))
        return total

    result = minimize_scalar(nll, bounds=(-search_scale, search_scale), method='bounded',
                             options={'xatol': 1e-8})
    best = float(result.x)

    def edge(c):
        return 2*(nll(c)-nll(best)) - chi2.ppf(.95, 1)

    return dict(coefficient=best, ci95=[brentq(edge, -search_scale, best),
                                       brentq(edge, best, search_scale)],
                lr_p_for_zero=chi2.sf(2*(nll(0)-nll(best)), 1))


def main():
    RESULTS.mkdir(exist_ok=True)
    table = pd.read_csv(BASELINE/'five_minute_exposures.csv')
    table['utc'] = pd.to_datetime(table.utc_midpoint, format='ISO8601', utc=True)
    profiles = rawinsondes()
    profiles.to_csv(RESULTS/'radiosonde_profiles_processed.csv', index=False)
    full = profiles[profiles.station == 'KOKX'].set_index('utc').mass_0_1000_k
    table['air_mass_k'] = interpolate(table.utc, full, 24)
    lower_columns = []
    for station in ('KOKX', 'KGYX'):
        p = profiles[profiles.station == station].set_index('utc').mass_100_1000_k
        name = f'lower_mass_{station.lower()}_k'
        table[name] = interpolate(table.utc, p, 36)
        lower_columns.append(name)
    table['regional_lower_mass_k'] = table[lower_columns].mean(axis=1)

    nm = neutron_hourly()
    nm.to_csv(RESULTS/'neutron_monitor_hourly.csv')
    kp = kp_series()
    kp.to_csv(RESULTS/'kp_3hour.csv')
    for station in nm.columns:
        table[station] = nm[station].reindex(table.utc.dt.floor('h')).to_numpy()
    table['kp'] = kp.reindex(table.utc.dt.floor('3h')).to_numpy()
    if table.kp.isna().any():
        raise ValueError('Kp intervals missing')
    clock = table.utc.dt.tz_convert(TIMEZONE)
    table['daytime_proxy'] = clock.dt.hour.between(7, 15)
    baker = table.run.isin(SITE_RUNS['Baker'])
    t0 = weighted(table[baker], 'air_mass_k')
    t0_lower = weighted(table[baker], 'regional_lower_mass_k')
    table['exposure_pressure_s'] = table.live_s * np.exp(BETA*(table.pressure_kbos_hpa-P0))
    table['exposure_primary_s'] = table.exposure_pressure_s * np.exp(ALPHA*(table.air_mass_k-t0))
    table['exposure_regional_proxy_s'] = table.exposure_pressure_s * np.exp(
        ALPHA*(table.regional_lower_mass_k-t0_lower)
    )
    table['exposure_onboard_proxy_s'] = table.live_s * np.exp(
        BETA*(table.pressure_board_hpa-P0) + ALPHA*(table.air_mass_k-t0)
    )
    table.to_csv(RESULTS/'five_minute_environment.csv', index=False)
    met = weather_data(WEATHER/'KBOS_raw.csv')
    weather_summary = pd.read_csv(BASELINE/'run_summary.csv')
    run_rows = []
    for run, g in table.groupby('run', sort=False):
        info = weather_summary[weather_summary.run == run].iloc[0]
        start, end = pd.to_datetime([info.start_est, info.end_est], format='ISO8601', utc=True)
        # ASOS includes the precipitation collected over the preceding hour.
        prec = pd.to_numeric(met[PRECIP_COLUMN], errors='coerce')
        covers_run = (met.time > start) & (met.time - pd.Timedelta(hours=1) < end)
        temp = weighted(g,'air_mass_k')
        raw = rates(g,'live_s')
        p_only = rates(g,'exposure_pressure_s')
        corrected = rates(g)
        one_run = dict(
            run=run, n=raw['count'], start_est=info.start_est, end_est=info.end_est,
            live_hours=raw['exposure_s']/3600, raw_hz=raw['rate_hz'], pressure_only_hz=p_only['rate_hz'],
            pressure_temp_hz=corrected['rate_hz'], pressure_temp_se_hz=corrected['se_hz'],
            total_adjustment_pct=100*(corrected['rate_hz']/raw['rate_hz']-1),
            pressure_adjustment_pct=100*(p_only['rate_hz']/raw['rate_hz']-1),
            temperature_adjustment_pct=100*(corrected['rate_hz']/p_only['rate_hz']-1),
            kbos_hpa=weighted(g,'pressure_kbos_hpa'), kbos_t_min_c=info.kbos_min_c,
            kbos_t_max_c=info.kbos_max_c, atmospheric_mass_k=temp,
            regional_lower_mass_k=weighted(g,'regional_lower_mass_k'),
            on_board_mean_c=weighted(g,'board_c'), on_board_min_c=info.board_min_c,
            on_board_max_c=info.board_max_c, coincidence_median_mv=info.pulse_coinc_median_mv,
            total_trigger_live_hz=info.all_trigger_live_hz,
            positive_hourly_precip_overlaps=int((prec[covers_run] > 0).sum()), kp_max=g.kp.max(),
        )
        for station in nm.columns:
            one_run[f'{station}_coverage'] = float(g.loc[g[station].notna(), 'live_s'].sum()/g.live_s.sum())
            if one_run[f'{station}_coverage'] > 0:
                one_run[f'{station}_mean_cps'] = weighted(g, station)
                one_run[f'{station}_relative_to_baker_pct'] = 100*(
                    weighted(g, station)/weighted(table[baker], station)-1
                )
        run_rows.append(one_run)
    pd.DataFrame(run_rows).to_csv(RESULTS/'run_environment.csv', index=False)

    standardizations = {}
    for name, col in [('raw', 'live_s'), ('pressure_only', 'exposure_pressure_s'),
                      ('pressure_and_temperature', 'exposure_primary_s'),
                      ('regional_temperature_proxy', 'exposure_regional_proxy_s'),
                      ('onboard_pressure_proxy', 'exposure_onboard_proxy_s')]:
        standardizations[name] = {
            'runs': {key:rates(g, col) for key,g in table.groupby('run', sort=False)},
            'sites': {key:rates(table[table.run.isin(value)], col) for key,value in SITE_RUNS.items()},
        }
    baker_group = table[baker]
    scenario_rows = []
    labels = [('B17/B09',('B17',),('B09',)),('H11/B09',('H11',),('B09',)),
              ('H11/Baker',('H11',),SITE_RUNS['Baker']),('J13/Baker',('J13',),SITE_RUNS['Baker']),
              ('B12/Baker',('B12',),SITE_RUNS['Baker'])]
    contrast_rows = []
    for name, a, b in labels:
        subset_a, subset_b = [table[table.run.isin(ids)] for ids in (a,b)]
        contrast_rows.append(dict(name=name, **{
            adjustment: rate_ratio(subset_a, subset_b, column)
            for adjustment,column in [('raw','live_s'),('pressure_only','exposure_pressure_s'),
                                      ('pressure_and_temperature','exposure_primary_s'),
                                      ('regional_temperature_proxy','exposure_regional_proxy_s'),
                                      ('onboard_pressure_proxy','exposure_onboard_proxy_s')]
        }))
    for beta in (-.002, BETA, -.0008):
        for alpha in (0., -.0015, ALPHA, -.0045):
            vary = table.assign(exposure_varied=table.live_s*np.exp(
                beta*(table.pressure_kbos_hpa-P0)+alpha*(table.air_mass_k-t0)
            ))
            row = dict(beta_per_hpa=beta, alpha_per_k=alpha)
            for name,a,b in labels:
                row[name] = rate_ratio(vary[vary.run.isin(a)],vary[vary.run.isin(b)],'exposure_varied')['ratio']
            for site, ids in SITE_RUNS.items():
                row[f'{site}_hz'] = rates(vary[vary.run.isin(ids)], 'exposure_varied')['rate_hz']
            scenario_rows.append(row)
    pd.DataFrame(scenario_rows).to_csv(RESULTS/'environment_sensitivity.csv',index=False)

    b17 = table[table.run == 'B17']
    station_proxy = {}
    for station in nm.columns:
        if table[station].notna().all():
            norm = weighted(baker_group, station)
            v = table.assign(exposure_proxy_s=table.exposure_primary_s * table[station]/norm)
            station_proxy[station] = {
                name: rate_ratio(v[v.run.isin(a)],v[v.run.isin(b)],'exposure_proxy_s')['ratio']
                for name,a,b in labels
            }
    result = dict(
        beta_per_hpa=BETA, alpha_per_k=ALPHA, reference_pressure_hpa=P0, reference_mass_temp_k=t0,
        reference_regional_lower_mass_temp_k=t0_lower,
        within_run_air_mass_temp_given_pressure=profile_effect(table,'air_mass_k','exposure_pressure_s',.12),
        within_run_board_temp_given_weather=profile_effect(table,'board_c','exposure_primary_s',.15),
        last_baker_board_temp_given_weather=profile_effect(b17,'board_c','exposure_primary_s',.15),
        apparent_day_to_other_ratio_b17=rate_ratio(b17[b17.daytime_proxy],b17[~b17.daytime_proxy]),
        max_kp_entire_check_period=float(kp.max()),
        max_kp_in_runs=float(table.kp.max()), neutron_unit_proxy_ratios=station_proxy,
        run_comparisons=contrast_rows, standardizations=standardizations,
    )
    (RESULTS/'environment_results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(pd.DataFrame(run_rows)[['run','kbos_hpa','atmospheric_mass_k','raw_hz','pressure_only_hz',
                                  'pressure_temp_hz','kp_max']].to_string(index=False))


if __name__ == '__main__':
    main()

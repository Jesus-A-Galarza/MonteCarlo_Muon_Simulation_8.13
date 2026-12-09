"""Reduce the five CosmicWatch logs and align them with Boston Logan ASOS.

ChatGPT generated this code from the request to analyze the five CosmicWatch
logs, account for live time, and include local weather in the comparison.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binomtest, chi2
from scipy.special import xlogy

from cw.analysis import poisson_ci, ratio_interval

P0 = 1013.25
BETA = -0.00141
BETA_RANGE = (-0.002, -0.0008)
BIN_S = 300
TIMEZONE = 'America/New_York'
CUTS = (0, 10, 15, 20, 25, 30, 35, 40, 50, 60)
RUNS = (
    ('B09', 'Baker_1630_11_9_2026.txt', '2026-11-09 16:30', 'Baker sixth floor', 0),
    ('H11', 'Hayden_1300_11_11_2026.txt', '2026-11-11 13:00', 'Hayden top floor', 0),
    ('B12', 'Baker_0700_11_12_2026_angle_25.txt', '2026-11-12 07:00', 'Baker sixth floor', 25),
    ('J13', 'JLabl_1600__11_13_2026.txt', '2026-11-13 16:00', 'Junior Lab (Building 4 third floor, presumed)', 0),
    ('B17', 'Baker_1300_11_17_2026.txt', '2026-11-17 13:00', 'Baker sixth floor', 0),
)


def weather_data(path):
    weather = pd.read_csv(path, comment='#', na_values={'mslp': ['M'], 'alti': ['M'], 'tmpf': ['M']})
    if set(weather.station.unique()) != {'BOS'}:
        raise ValueError('Expected only Boston Logan (BOS) ASOS reports')
    weather['time'] = pd.to_datetime(weather.valid, utc=True)
    weather['utc_s'] = weather.time.astype('int64') / 1e9
    weather['temperature_c'] = (weather.tmpf - 32) * 5 / 9
    weather['altimeter_hpa'] = weather.alti * 33.8638866667
    return weather.sort_values('utc_s').reset_index(drop=True)


def join_weather(epoch, weather, field):
    valid = weather.dropna(subset=[field])
    clock = valid.utc_s.to_numpy()
    idx = np.searchsorted(clock, epoch)
    if ((idx <= 0) | (idx >= len(clock))).any() or (clock[idx] - clock[idx - 1] > 7200).any():
        raise ValueError(f'Missing local coverage in the weather record for {field}')
    return np.interp(epoch, clock, valid[field])


def read_run(root, spec, weather):
    code, filename, start_str, location, angle = spec
    path = root / filename
    with path.open(encoding='utf-8-sig') as stream:
        header = [next(stream) for _ in range(7)]
    expected = ['Event', 'Time', 'Date', 'TimeStamp[ms]', 'ADC1', 'ADC2', 'SiPM[mV]',
                'Temp[C]', 'Pressure[Pa]', 'DeadTime[us]', 'Coincident', 'ID']
    if header[5].lstrip('# ').split() != expected:
        raise ValueError(f'Unexpected v3 schema in {filename}')
    columns = (0, 3, 6, 7, 8, 9, 10, 11)
    data = pd.read_csv(path, sep='\t', comment='#', header=None, usecols=list(columns))
    data.columns = [expected[i] for i in columns]
    if not np.isfinite(data.iloc[:, :-1].to_numpy(dtype=float)).all():
        raise ValueError(f'Nonfinite event data in {filename}')
    ms = data['TimeStamp[ms]'].to_numpy()
    elapsed = ms / 1000
    hit = data.Coincident.to_numpy()
    dead = data['DeadTime[us]'].to_numpy() / 1e6
    gap = np.diff(elapsed)
    if (data.Event.iloc[0] != 1 or (np.diff(data.Event) != 1).any() or (gap < 0).any()
            or ms[0] < 0 or not np.isin(hit, [0, 1]).all() or (dead < 0).any()
            or data.ID.nunique() != 1 or gap.max() > 60):
        raise ValueError(f'Interrupted stream or unexpected values in {filename}')

    start = pd.Timestamp(start_str, tz=TIMEZONE)
    stop = start + pd.to_timedelta(int(ms[-1]), unit='ms')
    num_bins = int(np.ceil(elapsed[-1] / BIN_S))
    indices = np.minimum((ms // (BIN_S * 1000)).astype(int), num_bins - 1)
    starts = np.arange(num_bins) * BIN_S
    ends = np.minimum(starts + BIN_S, elapsed[-1])
    centers = (starts + ends) / 2
    epoch = start.timestamp() + centers

    def bin_sum(weight=None):
        return np.bincount(indices, weights=weight, minlength=num_bins)

    live = (ends - starts) - bin_sum(dead)
    if (live <= 0).any():
        raise ValueError(f'Nonpositive live bin in {filename}')
    voltage = data['SiPM[mV]'].to_numpy()
    table = pd.DataFrame({
        'run': code, 'elapsed_start_s': starts, 'elapsed_end_s': ends,
        'utc_midpoint': pd.to_datetime(epoch, unit='s', utc=True),
        'live_s': live, 'trigger_count': bin_sum().astype(int),
        'pressure_kbos_hpa': join_weather(epoch, weather, 'mslp'),
        'altimeter_kbos_hpa': join_weather(epoch, weather, 'altimeter_hpa'),
        'outside_kbos_c': join_weather(epoch, weather, 'temperature_c'),
        'pressure_board_hpa': np.interp(centers, elapsed, data['Pressure[Pa]'] / 100),
        'board_c': np.interp(centers, elapsed, data['Temp[C]']),
    })
    for cut in CUTS:
        weights = hit if cut == 0 else hit * (voltage >= cut)
        table[f'coinc_ge_{cut}_mv'] = bin_sum(weights).astype(int)
    assert np.isclose(table.live_s.sum(), elapsed[-1] - dead.sum(), rtol=1e-12)
    assert int(table.coinc_ge_0_mv.sum()) == hit.sum()
    return table, {
        'run': code, 'filename': filename, 'location': location, 'tilt_from_zenith_deg': angle,
        'start_est': start.isoformat(), 'end_est': stop.isoformat(),
        'device': data.ID.iloc[0], 'firmware_calendar_header': header[3].strip(),
        'sha256': sha256(path.read_bytes()).hexdigest(), 'wall_s': elapsed[-1],
        'largest_trigger_gap_s': gap.max(), 'recorded_dead_s': dead.sum(),
        'pulse_coinc_median_mv': float(np.median(voltage[hit == 1])),
        'board_min_c': float(data['Temp[C]'].min()), 'board_max_c': float(data['Temp[C]'].max()),
        'onboard_pressure_min_hpa': float(data['Pressure[Pa]'].min() / 100),
        'onboard_pressure_max_hpa': float(data['Pressure[Pa]'].max() / 100),
    }


def exposure(frame, beta=BETA, pressure='pressure_kbos_hpa'):
    return float(np.dot(frame.live_s, np.exp(beta * (frame[pressure] - P0))))


def rate(frame, beta=BETA, cut=0, pressure='pressure_kbos_hpa'):
    n = int(frame[f'coinc_ge_{cut}_mv'].sum())
    t = exposure(frame, beta, pressure)
    return {'n': n, 'exposure_s': t, 'rate_hz': n / t,
            'se_hz': np.sqrt(n) / t, 'ci95_hz': poisson_ci(n, t)}


def contrast(num, denom, beta=BETA, cut=0, pressure='pressure_kbos_hpa', null_ratio=1):
    a, b = rate(num, beta, cut, pressure), rate(denom, beta, cut, pressure)
    na, nb, ea, eb = a['n'], b['n'], a['exposure_s'], b['exposure_s']
    q = a['rate_hz'] / b['rate_hz']
    p = null_ratio * ea / (null_ratio * ea + eb)
    count = na + nb
    deviance = 2 * (xlogy(na, na / (count * p)) + xlogy(nb, nb / (count * (1 - p))))
    return {'ratio': q, 'ratio_ci95': ratio_interval(na, ea, nb, eb),
            'ratio_se': q * np.sqrt(1 / na + 1 / nb),
            'conditional_p': binomtest(na, count, p).pvalue,
            'signed_root_deviance': np.sign(q - null_ratio) * np.sqrt(max(0., deviance)),
            'null_ratio': null_ratio}


def hourly_bins(table):
    rows = []
    for (code, hour), group in table.groupby(['run', table.elapsed_start_s // 3600], sort=False):
        take = lambda col: float(np.average(group[col], weights=group.live_s))
        raw, adj = rate(group, 0), rate(group)
        rows.append({'run': code, 'elapsed_hour': hour, 'utc_midpoint': group.utc_midpoint.iloc[0] + (
            group.utc_midpoint.iloc[-1] - group.utc_midpoint.iloc[0])/2,
            'live_s': raw['exposure_s'], 'n': raw['n'], 'rate_hz': raw['rate_hz'],
            'pressure_exposure_s': adj['exposure_s'], 'rate_corrected_hz': adj['rate_hz'],
            'se_corrected_hz': adj['se_hz'], 'pressure_kbos_hpa': take('pressure_kbos_hpa'),
            'pressure_board_hpa': take('pressure_board_hpa'), 'board_c': take('board_c')})
    return pd.DataFrame(rows)


def profile_beta(table):
    """Conditional on each run's total, fit a common pressure slope within runs."""
    groups = []
    for _, g in table.groupby('run', sort=False):
        groups.append([
            g.elapsed_start_s.to_numpy() // 3600, g.live_s.to_numpy(),
            g.pressure_kbos_hpa.to_numpy() - P0, g.coinc_ge_0_mv.to_numpy()
        ])

    def nll(beta):
        value = 0.
        for hour, live, pressure, count in groups:
            bin_exp = np.bincount(hour, weights=live * np.exp(beta * pressure))
            value -= np.dot(np.bincount(hour, weights=count), np.log(bin_exp / bin_exp.sum()))
        return float(value)

    best = minimize_scalar(nll, bounds=(-.05, .05), method='bounded', options={'xatol': 1e-10}).x
    def boundary(beta):
        return 2 * (nll(beta) - nll(best)) - chi2.ppf(0.95, 1)
    return {'beta_per_hpa': best,
            'ci95_per_hpa': [brentq(boundary, -.1, best), brentq(boundary, best, .1)],
            'p_beta_zero': chi2.sf(2 * (nll(0) - nll(best)), 1)}


def summarize(table, info, weather):
    take = lambda col: float(np.average(table[col], weights=table.live_s))
    raw, adj = rate(table, 0), rate(table)
    start, end = [pd.Timestamp(info[key]).timestamp() for key in ('start_est', 'end_est')]
    met_window = weather[weather.utc_s.between(start, end)]
    domain = table.utc_midpoint.astype('int64') / 1e9
    p_span = join_weather(np.r_[start, end, domain], weather, 'mslp')
    t_span = join_weather(np.r_[start, end, domain], weather, 'temperature_c')
    p_span = np.r_[p_span, met_window.mslp]
    t_span = np.r_[t_span, met_window.temperature_c]
    hour = hourly_bins(table)
    y, mu = hour.n.to_numpy(), adj['rate_hz'] * hour.pressure_exposure_s.to_numpy()
    deviance = float(2 * np.sum(xlogy(y, y / mu) - y + mu))
    return {**info, 'live_s': raw['exposure_s'], 'live_fraction': raw['exposure_s'] / info['wall_s'],
            'all_triggers': int(table.trigger_count.sum()),
            'all_trigger_live_hz': table.trigger_count.sum() / raw['exposure_s'],
            'coincidences': raw['n'], 'wall_rate_hz': raw['n'] / info['wall_s'],
            'rate_raw_hz': raw['rate_hz'], 'rate_raw_se_hz': raw['se_hz'], **adj,
            'kbos_pressure_hpa': take('pressure_kbos_hpa'),
            'kbos_pressure_min_hpa': np.nanmin(p_span), 'kbos_pressure_max_hpa': np.nanmax(p_span),
            'kbos_pressure_correction_pct': 100 * (adj['rate_hz'] / raw['rate_hz'] - 1),
            'kbos_min_c': np.nanmin(t_span), 'kbos_max_c': np.nanmax(t_span),
            'kbos_routine_reports': len(met_window),
            'kbos_reports_with_hourly_precip': int((pd.to_numeric(met_window.p01i, errors='coerce') > 0).sum()),
            'board_pressure_hpa': take('pressure_board_hpa'), 'mean_board_c': take('board_c'),
            'hourly_pressure_corrected_deviance': deviance, 'hourly_dof': len(hour) - 1,
            'hourly_p': chi2.sf(deviance, len(hour) - 1)}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='Directory containing the five original logs')
    p.add_argument('--weather', type=Path, default=Path('weather/KBOS_raw.csv'))
    p.add_argument('--output', type=Path, default=Path('results'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    weather = weather_data(a.weather)
    tables, runs = {}, []
    for spec in RUNS:
        table, info = read_run(a.input, spec, weather)
        tables[spec[0]] = table
        runs.append(summarize(table, info, weather))
    if len({r['sha256'] for r in runs}) != len(runs):
        raise ValueError('Duplicate field log')
    full = pd.concat(tables.values(), ignore_index=True)
    reference = pd.concat([tables['B09'], tables['B17']], ignore_index=True)
    pairs = {
        'B17/B09': (tables['B17'], tables['B09']),
        'H11/Baker': (tables['H11'], reference),
        'B12/Baker': (tables['B12'], reference),
        'J13/Baker': (tables['J13'], reference),
        'J13/H11': (tables['J13'], tables['H11']),
    }
    comparisons = {}
    cut_rows = []
    for key, (numerator, denominator) in pairs.items():
        def trim(t):
            return t[t.elapsed_start_s >= 1800]
        comparisons[key] = {
            'raw': contrast(numerator, denominator, 0),
            'kbos_mslp': contrast(numerator, denominator),
            'kbos_altimeter': contrast(numerator, denominator, pressure='altimeter_kbos_hpa'),
            'beta_range_sensitivity_ratios': {
                str(beta): contrast(numerator, denominator, beta)['ratio'] for beta in BETA_RANGE
            },
            'onboard_pressure_sensitivity': contrast(numerator, denominator, pressure='pressure_board_hpa'),
            'exclude_first_30_min': contrast(trim(numerator), trim(denominator)),
        }
        for cut in CUTS:
            cut_rows.append({'comparison': key, 'minimum_mv': cut,
                             **contrast(numerator, denominator, cut=cut)})
    for code in ('H11', 'B12', 'J13'):
        for control in ('B09', 'B17'):
            comparisons[f'{code}/{control}'] = {
                'kbos_mslp': contrast(tables[code], tables[control])
            }
    summary = {
        'pressure_reference_hpa': P0, 'beta_used_per_hpa': BETA, 'beta_stress_range': BETA_RANGE,
        'pressure_beta_within_runs': profile_beta(full),
        'pressure_beta_within_b17': profile_beta(tables['B17']), 'runs': runs,
        'baker_reference_raw': rate(reference, 0), 'baker_reference': rate(reference),
        'ratios': comparisons,
        'total_wall_s': sum(r['wall_s'] for r in runs), 'total_live_s': sum(r['live_s'] for r in runs),
        'total_coincidences': sum(r['coincidences'] for r in runs),
    }
    (a.output / 'field_results.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    pd.DataFrame(runs).to_csv(a.output / 'run_summary.csv', index=False)
    full.to_csv(a.output / 'five_minute_exposures.csv', index=False)
    hourly_bins(full).to_csv(a.output / 'hourly_rates.csv', index=False)
    pd.DataFrame(cut_rows).to_csv(a.output / 'pulse_cut_sensitivity.csv', index=False)
    print(f"{len(runs)} runs, {summary['total_live_s']/3600:.3f} live h, "
          f"{summary['total_coincidences']:,} coincidences")


if __name__ == '__main__':
    main()

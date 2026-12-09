"""Fit an equivalent concrete roof for each vertical field station."""

from argparse import ArgumentParser
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import xlogy

from check_environment import SITE_RUNS
from cw.analysis import poisson_ci
from cw.config import load
from cw.engine import standard_error, trace
from simulate_field import finite_response, place, ratio


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT/'baseline'
RESULTS = ROOT/'results'
SEED_FIT = 813
SEEDS_VERIFY = (4271, 5881)
TARGET = 'pressure_and_temperature'
SITES = {'Baker': ('baker', 'upper'), 'Hayden': ('hayden', 'upper'),
         'Junior Lab': ('building4', 'middle')}
RUN_SITE = {'B09': 'Baker', 'H11': 'Hayden', 'B12': 'Baker', 'J13': 'Junior Lab', 'B17': 'Baker'}
CM_GRID = np.array([.01, 5, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80,
                    90, 100, 110, 120, 140, 160, 180, 220, 260])


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def roof_config(config, thickness_cm, fitted=False):
    cfg = deepcopy(config)
    index, roof = next((i, s) for i, s in enumerate(cfg['solids']) if s['id'] == 'roof')
    if roof.get('rotation_deg', [0]*3) != [0]*3:
        raise ValueError('This fit requires a horizontal roof')
    underside = roof['center_m'][2] - roof['size_m'][2]/2
    roof['size_m'][2] = thickness_cm/100
    roof['center_m'][2] = round(underside + roof['size_m'][2]/2, 9)
    if fitted:
        roof['source'] = ('Concrete-equivalent thickness fitted to the vertical coincidence rate, '
                          'with pressure and modeled air-temperature standardization; '
                          'unit flux scale and the original midplane detector model.')
        # Keep the fitted roof fixed in configuration uncertainty runs.
        roof_path = f'/solids/{index}/size_m/2'
        retained = []
        for entry in cfg.get('uncertainties', []):
            paths = [p for p in entry['paths'] if p != roof_path]
            if paths:
                retained.append({**entry, 'paths': paths})
        cfg['uncertainties'] = retained
    return cfg


def relative_difference(predicted, measured):
    return 100*(predicted/measured - 1)


def paired_prediction(config, position, rays, seed):
    return trace(config, position, rays, seed)[1]


@lru_cache(maxsize=16)
def original(key):
    return load(ROOT/'configs'/f'{key}.json')


def model_rates(config, position, rays, seed):
    sample = paired_prediction(config, position, rays, seed)
    return sample.mean(), standard_error(sample)


def fit_vertical_sites(env, original_model, ray_count, check_rays):
    targets = env['standardizations']
    weather_scenarios = pd.read_csv(RESULTS/'environment_sensitivity.csv')
    thicknesses, responses = {}, {}
    table, curves, scales = [], [], []
    out_cfg = ROOT/'fitted_configs'
    out_cfg.mkdir(exist_ok=True)
    for site, (key, position) in SITES.items():
        config = original(key)
        roof = next(s for s in config['solids'] if s['id'] == 'roof')
        curve = []
        for cm in CM_GRID:
            rate, err = model_rates(roof_config(config,cm),position,ray_count,SEED_FIT)
            curve.append(rate)
            curves.append(dict(site=site, roof_cm=cm, predicted_hz=rate, mc_se_hz=err))
        if np.any(np.diff(curve) >= 0):
            raise ValueError(f'Roof rate curve is not strictly decreasing for {site}')
        inverse = PchipInterpolator(curve[::-1], CM_GRID[::-1], extrapolate=False)
        forward = PchipInterpolator(CM_GRID, curve, extrapolate=False)
        responses[site] = inverse, forward
        observed = targets[TARGET]['sites'][site]
        rate_hz, se_hz = observed['rate_hz'], observed['se_hz']
        central_cm = float(inverse(rate_hz))
        chosen = int(np.rint(central_cm))
        thicknesses[site] = chosen
        fitted = roof_config(config, chosen, fitted=True)
        path = out_cfg/f'{key}.json'
        json_write(path,fitted)
        primary, primary_se = model_rates(fitted, position, ray_count, SEED_FIT)
        verified = [model_rates(fitted, position, check_rays, seed) for seed in SEEDS_VERIFY]
        independent, independent_se = np.mean([v[0] for v in verified]), np.linalg.norm([v[1] for v in verified])/2
        ci = poisson_ci(observed['count'], observed['exposure_s'])
        onetol_cm = [float(inverse(rate_hz*1.01)), float(inverse(rate_hz*.99))]
        ci_cm = [float(inverse(ci[1])),float(inverse(ci[0]))]
        row = dict(
            site=site, position=position, config=str(path.relative_to(ROOT)),
            original_roof_cm=roof['size_m'][2]*100, fitted_roof_cm=chosen,
            interpolated_optimum_cm=central_cm,
            counting_only_cm_lo95=ci_cm[0], counting_only_cm_hi95=ci_cm[1],
            roof_cm_within_1pct_lo=onetol_cm[0], roof_cm_within_1pct_hi=onetol_cm[1],
            fitted_roof_g_cm2=chosen*config['materials']['concrete']['density_g_cm3'],
            observed_pressure_only_hz=targets['pressure_only']['sites'][site]['rate_hz'],
            observed_pressure_temperature_hz=rate_hz, observed_counting_se_hz=se_hz,
            original_unit_scale_model_hz=float(forward(15)),
            previous_baker_scaled_model_hz=original_model['predictions'][SITE_RUNS[site][0]]['baker_scaled_rate_hz'],
            fit_sample_prediction_hz=primary, fit_sample_mc_se_hz=primary_se,
            independent_prediction_hz=independent, independent_mc_se_hz=independent_se,
            fit_sample_difference_pct=relative_difference(primary,rate_hz),
            independent_difference_pct=relative_difference(independent,rate_hz),
            previous_scale_roof_cm=float(inverse(rate_hz/original_model['absolute_baker_efficiency_like_scale'])),
        )
        for name,r in [('raw','raw'),('pressure_only','pressure_only'),
                       ('pressure_temp_regional','regional_temperature_proxy'),
                       ('onboard_pressure_temp','onboard_pressure_proxy')]:
            row[f'{name}_fit_cm'] = float(inverse(targets[r]['sites'][site]['rate_hz']))
        env_widths = inverse(weather_scenarios[f'{site}_hz'])
        row['weather_scenario_cm_min'] = float(env_widths.min())
        row['weather_scenario_cm_max'] = float(env_widths.max())
        for factor in (.95, original_model['absolute_baker_efficiency_like_scale'], 1, 1.05):
            scales.append(dict(site=site, absolute_scale=factor,
                               concrete_roof_cm=float(inverse(rate_hz/factor))))
        table.append(row)
        print(f'{site}: {chosen} cm, {rate_hz:.6f} Hz observed, '
              f'{independent:.6f} Hz independently reintegrated', flush=True)
    return thicknesses, responses, pd.DataFrame(table), pd.DataFrame(curves), pd.DataFrame(scales)


def holdout_and_check(env, fits, thicknesses, responses, ray_count, check_rays):
    baker = original('baker')
    t = thicknesses['Baker']
    tilted = place(roof_config(baker, t), tilt=25.)
    tilt_samples = [model_rates(tilted,'upper',check_rays,seed) for seed in SEEDS_VERIFY]
    pred_b12 = np.mean([v[0] for v in tilt_samples])
    pred_b12_mc_se = np.linalg.norm([v[1] for v in tilt_samples])/2
    reference = fits.set_index('site')
    r = env['standardizations'][TARGET]
    checks = []
    for code, vals in r['runs'].items():
        site = RUN_SITE[code]
        observed = vals['rate_hz']
        prediction = pred_b12 if code == 'B12' else reference.loc[site,'independent_prediction_hz']
        checks.append(dict(run=code, site=site, used_in_fit=code != 'B12', roof_cm=thicknesses[site],
                           observed_rate_hz=observed, predicted_rate_hz=prediction,
                           observed_count=vals['count'], exposure_s=vals['exposure_s'],
                           predicted_count=prediction*vals['exposure_s'],
                           relative_difference_pct=relative_difference(prediction,observed),
                           within_1pct=abs(relative_difference(prediction,observed)) <= 1))
    checks = pd.DataFrame(checks)
    n = checks.observed_count
    mu = checks.predicted_count
    common = reference.loc['Baker','independent_prediction_hz']
    lo = reference.loc['Baker','roof_cm_within_1pct_lo']
    hi = reference.loc['Baker','roof_cm_within_1pct_hi']
    near = []
    for cm in np.linspace(lo, hi, 9):
        cfg = roof_config(baker,cm)
        w0 = paired_prediction(cfg,'upper',ray_count,SEED_FIT)
        w25 = paired_prediction(place(cfg,tilt=25.),'upper',ray_count,SEED_FIT)
        rr = ratio(w25,w0)
        near.append(dict(roof_cm=cm,vertical_hz=w0.mean(),tilted_hz=w25.mean(),
                         tilted_over_vertical=rr['value'],ratio_mc_se=rr['paired_mc_se']))
    bare_25, bare_25_se = model_rates(place(roof_config(baker,.01),tilt=25.),'upper',ray_count,SEED_FIT)
    finite = []
    for seed in (813, 814, 815, 816, 817, 818):
        finite.append(
            finite_response(3.,25.,t,exponent=16,seed=seed)
            /finite_response(3.,0.,t,exponent=16,seed=seed)
        )
    observed_ratio = r['runs']['B12']['rate_hz']/r['sites']['Baker']['rate_hz']
    scenarios = pd.DataFrame(near)
    f0, f1, f2 = (responses[x][1] for x in SITES)
    plausible = dict(
        roof_intervals_cm=[8,25],
        hayden_ratio_span=[float(f1(25)/f0(8)),float(f1(8)/f0(25))],
        junior_lab_ratio_span=[float(f2(25)/f0(8)),float(f2(8)/f0(25))],
    )
    return checks, scenarios, dict(
        all_runs_count_deviance_at_fixed_fits=float(2*np.sum(xlogy(n,n/mu)-n+mu)),
        tilted_holdout_predicted_hz=pred_b12, tilted_mc_se_hz=pred_b12_mc_se,
        tilted_holdout_observed_hz=r['runs']['B12']['rate_hz'],
        tilted_observed_ratio=observed_ratio, tilted_midplane_ratio=pred_b12/common,
        tilted_full_volume_slab_ratio=float(np.mean(finite)), tilted_full_volume_ratio_mc_se=standard_error(finite),
        tilt_midplane_ratio_span_within_baker_vertical_1pct=[
            float(scenarios.tilted_over_vertical.min()),float(scenarios.tilted_over_vertical.max())],
        tilt_midplane_near_zero_roof_hz=bare_25, tilt_midplane_near_zero_roof_mc_se_hz=bare_25_se,
        thin_roof_sensitivity=plausible,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--rays',type=int,default=262144)
    p.add_argument('--verification-rays',type=int,default=524288)
    args = p.parse_args()
    env = json.loads((RESULTS/'environment_results.json').read_text())
    prior = json.loads((BASELINE/'field_simulation.json').read_text())
    thicknesses, responses, fits, curves, scales = fit_vertical_sites(env, prior, args.rays, args.verification_rays)
    runs, tilt, check = holdout_and_check(env, fits, thicknesses, responses, args.rays, args.verification_rays)
    fits.to_csv(RESULTS/'roof_fit_summary.csv',index=False)
    curves.to_csv(RESULTS/'roof_curves.csv',index=False)
    scales.to_csv(RESULTS/'normalization_sensitivity.csv',index=False)
    tilt.to_csv(RESULTS/'tilt_check.csv',index=False)
    runs.to_csv(RESULTS/'roof_fit_by_run.csv',index=False)
    json_write(RESULTS/'roof_check_results.json',dict(fit_scale=1.0, fit_target=TARGET, fit_rays=args.rays,
               fit_seed=SEED_FIT, verification_rays=args.verification_rays, verification_seeds=SEEDS_VERIFY,
               **check))
    assert (fits.independent_difference_pct.abs() <= 1).all(), 'One or more fitted site rates missed the requested tolerance'
    assert runs.loc[runs.used_in_fit,'within_1pct'].all(), 'One or more vertical runs missed the requested tolerance'
    print('Verified all three sites and all four vertical runs numerically to within 1%.')


if __name__ == '__main__':
    main()

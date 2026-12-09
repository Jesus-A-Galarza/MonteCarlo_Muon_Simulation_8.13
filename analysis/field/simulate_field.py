"""Forward predictions and sensitivity checks for the November CosmicWatch runs.

ChatGPT adapted the earlier project simulation to compare the five runs and
test whether a rigid tilt or finite scintillator volume explains the observed
rate at Baker. The water benchmark reuses the earlier reference calculation.
"""
from argparse import ArgumentParser
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import chi2, qmc

from analyze_field import contrast
from cw.config import load
from cw.detector import telescope_rotation
from cw.engine import standard_error, trace
from cw.geometry import intersection
from cw.materials import bundled, properties
from cw.source import intensity_above

CONFIG = Path(__file__).resolve().parent / 'configs'
SEED = 813
BAKER = load(CONFIG / 'baker.json')
OPEN = load(CONFIG / 'open_sky.json')


def place(cfg, d=3., tilt=0., azimuth=0., soft=1.):
    cfg = deepcopy(cfg)
    cfg['detector'].update(orientation='vertical' if tilt == 0 else 'tilted',
                           separation_cm=d, tilt_deg=tilt, azimuth_deg=azimuth)
    cfg['source']['soft_scale'] = soft
    return cfg


def uniform_slab(thickness_cm, d=3., tilt=0., soft=1.):
    cfg = place(OPEN, d, tilt, soft=soft)
    if thickness_cm > 0:
        cfg['solids'] = [{'id': 'uniform_slab', 'material': 'concrete',
                          'center_m': [0, 0, 4], 'size_m': [200, 200, thickness_cm/100]}]
    return cfg


def estimate(samples):
    return {'value': float(samples.mean()), 'mc_se': standard_error(samples)}


def ratio(weights, reference):
    q = float(weights.mean()/reference.mean())
    return {'value': q, 'paired_mc_se': standard_error(weights-q*reference)/reference.mean()}


def get_weights(cfg, name, n):
    return trace(cfg, name, n, SEED)[1]


def independent_aperture(det, cos_power=0):
    """Direction quadrature for a pair of ideal rectangular planes."""
    nz = (np.arange(700) + .5)[:, None] / 700
    phi = (np.arange(1016) + .5)[None, :] * 2*np.pi / 1016
    radius = np.sqrt(1-nz**2)
    world = np.stack((radius*np.cos(phi), radius*np.sin(phi),
                      np.broadcast_to(nz, (len(nz), phi.shape[1]))), axis=-1)
    local = world @ telescope_rotation(det)
    normal = local[..., 2]
    shift = det['separation_cm'] * local[..., :2] / normal[..., None]
    face = np.asarray(det['face_cm'])
    overlap = np.maximum(face - np.abs(shift + np.asarray(det['offset_cm'])), 0.)
    return float(2*np.pi*np.mean(np.abs(normal) * overlap.prod(axis=-1) * nz**cos_power))


def finite_response(d, tilt, thickness_cm, exponent=16, seed=SEED):
    """Integrate all chords through two finite boxes for a uniform overhead slab.

    Sample the projected bounding rectangle in the upper midplane for each slope
    and check both exact chords. The rectangle may include geometric misses.
    """
    det = place(OPEN, d, tilt)['detector']
    w, h = det['face_cm']
    t = det['thickness_cm']
    face = np.array([w, h])
    if d <= t:
        raise ValueError('Finite-volume check needs a nonzero inter-paddle gap')
    bound = face/(d-t)
    points = qmc.Sobol(d=4, scramble=True, seed=seed).random_base2(exponent)
    slope = (2*points[:, :2]-1)*bound
    dirs = np.column_stack([slope, np.ones(len(slope))])
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    box_radius = (face + t*np.abs(slope))/2
    shift = d*slope
    lo, hi = np.maximum(-box_radius, shift-box_radius), np.minimum(box_radius, shift+box_radius)
    width = np.maximum(hi-lo, 0.)
    xyz = np.column_stack([lo + width*points[:, 2:], np.zeros(len(points))])
    size = [w, h, t]
    chords = []
    for center in ([0, 0, 0], [0, 0, -d]):
        enter, leave = intersection(xyz, dirs, center, size, forward=False)
        chords.append(leave-enter)
    chord_lengths = np.array(chords)
    materials = properties(OPEN)
    rho_plastic, plastic = materials['scintillator']
    rho_concrete, concrete = materials['concrete']
    stop_mip = float(np.interp(np.log(300), plastic.lt, plastic.stop))
    gate = (chord_lengths*rho_plastic*stop_mip >= det['threshold_mev']).all(axis=0)
    cz = np.abs((dirs @ telescope_rotation(det).T)[:, 2])
    detector_cut = plastic.energy(rho_plastic*chord_lengths.sum(axis=0))
    cut = concrete.before(detector_cut, rho_concrete*thickness_cm/np.maximum(cz, 1e-12))
    weight = (2*bound).prod()*width.prod(axis=1)*dirs[:, 2]**4*gate
    return float(np.mean(weight*intensity_above(cut/1000, cz)))


def jig_sensitivity(n, observed_ratio):
    @lru_cache(maxsize=64)
    def rate(distance, angle, azimuth=0., soft=1.):
        return get_weights(place(BAKER, distance, angle, azimuth, soft), 'upper', n)

    angle_grid = np.arange(0., 40.1, 2.5)
    curve = []
    for d in (2., 3., 5.2):
        ref = rate(d, 0.)
        for angle in angle_grid:
            curve.append({'center_spacing_cm': d, 'tilt_deg': angle,
                          **ratio(rate(d, angle), ref)})
    ref = rate(3., 0.)
    alternatives = {
        f'{param}:{value}': ratio(rate(3., 25., azimuth, soft), rate(3., 0., azimuth, soft))['value']
        for param, value, azimuth, soft in [('azimuth', 45, 45., 1.), ('azimuth', 90, 90., 1.),
                                            ('soft_scale', .5, 0., .5), ('soft_scale', 1.5, 0., 1.5)]
    }

    def infer_angle(target):
        return brentq(lambda angle: rate(3., angle).mean()/ref.mean() - target, 0., 40., xtol=.003)

    central = observed_ratio['ratio']
    bounds = observed_ratio['ratio_ci95']
    effective_angle = infer_angle(central)
    effective_95 = [infer_angle(bounds[1]), infer_angle(bounds[0])]
    alternate_spacing = brentq(lambda d: rate(d, 25.).mean()/ref.mean() - central, 2., 3., xtol=.001)
    finite_reference = np.array([finite_response(3., 0., 15., seed=SEED+i) for i in range(6)])
    finite_25 = np.array([finite_response(3., 25., 15., seed=SEED+i) for i in range(6)])
    finite_ratios = finite_25/finite_reference
    full_volume_ratio = estimate(finite_ratios)
    q25 = ratio(rate(3., 25.), ref)['value']
    deltas = {
        'model_25': q25,
        'finite_volume_25': full_volume_ratio,
        'finite_volume_vertical_hz': estimate(finite_reference),
        'finite_volume_tilted_hz': estimate(finite_25),
        'finite_volume_n_per_scramble': 2**16,
        'finite_volume_scrambles': len(finite_ratios),
        'five_degree_and_spacing_scenario_span': [min(x['value'] for x in curve if 20 <= x['tilt_deg'] <= 30),
                                                max(x['value'] for x in curve if 20 <= x['tilt_deg'] <= 30)],
        'other_shape_and_azimuth_at_25': alternatives,
        'equivalent_tilt_deg_if_same_jig': effective_angle,
        'equivalent_tilt_count_only_ci95_deg': effective_95,
        'equivalent_tilted_spacing_cm_if_25_deg_and_vertical_3_cm': alternate_spacing,
        'angle_independent_fraction_if_only_a_mixture': {
            'midplane': (central-q25)/(1-q25),
            'full_volume': (central-full_volume_ratio['value'])/(1-full_volume_ratio['value']),
        },
    }
    return curve, deltas


def building_sensitivity(n, field):
    @lru_cache(maxsize=128)
    def slab_rate(thickness, soft):
        return float(get_weights(uniform_slab(thickness, soft=soft), 'reference', n).mean())

    curve = []
    for soft in (.5, 1., 1.5):
        for cm in np.arange(0, 141, 5):
            pred_hz = slab_rate(float(cm), soft)
            curve.append({'concrete_cm': int(cm), 'soft_scale': soft, 'rate_hz': pred_hz,
                          'ratio_vs_15cm': pred_hz/slab_rate(15., soft)})
    inversions = {}
    for name in ('H11/Baker', 'J13/Baker'):
        observed = field['ratios'][name]['kbos_mslp']

        def invert(measured, baker_cm, soft):
            return brentq(lambda t: slab_rate(t, soft)/slab_rate(baker_cm, soft) - measured,
                          0., 350., xtol=.02)

        thk = invert(observed['ratio'], 15., 1.)
        lo, hi = [invert(q, 15., 1.) for q in observed['ratio_ci95'][::-1]]
        scenarios = [invert(observed['ratio'], t, s) for t in (8., 15., 25.) for s in (.5, 1., 1.5)]
        inversions[name] = {'total_equiv_concrete_cm': thk, 'count_only_ci95_cm': [lo, hi],
                            'extra_concrete_g_cm2_vs_assumed_15cm_baker': (thk-15.)*2.3,
                            'thickness_and_soft_spectrum_scenario_intervals_cm': [min(scenarios), max(scenarios)]}
    predictions = {
        'H11_one_roof_8_to_25_cm': [], 'J13_two_decks_8_to_25_cm_each': [],
    }
    for soft in (.5, 1., 1.5):
        for rb in (8., 25.):
            for target in (8.,25.):
                predictions['H11_one_roof_8_to_25_cm'].append(slab_rate(target, soft)/slab_rate(rb, soft))
                predictions['J13_two_decks_8_to_25_cm_each'].append(slab_rate(2*target, soft)/slab_rate(rb, soft))
    return curve, inversions, {k: [min(v), max(v)] for k, v in predictions.items()}


def water_benchmark():
    """Known water depths from Jourde et al., Scientific Reports 6, 23054."""
    # Reference geometry from the paper: 80 cm square planes, 195 cm
    # separation, and a 22.3 degree maximum zenith angle.
    cosine = np.linspace(np.cos(np.deg2rad(22.3)), 1, 301)[:, None]
    azimuth = (np.arange(100) + .5) * np.pi/200
    slope = np.sqrt(1 - cosine**2)/cosine
    overlap = np.maximum(80 - 195*slope*np.cos(azimuth), 0)
    overlap *= np.maximum(80 - 195*slope*np.sin(azimuth), 0)
    geometry = cosine*overlap
    water = bundled('water_liquid')

    def intensity_at_depth(depth_cm):
        threshold_gev = water.energy(depth_cm/cosine) * 1e-3
        return np.mean(geometry*intensity_above(threshold_gev, cosine))

    depths = np.arange(320, 501, 10)
    reference = intensity_at_depth(496)
    relative = np.array([intensity_at_depth(h)/reference for h in depths])
    simulated_slope = float(np.polyfit(depths, relative - 1, 1)[0])
    published_slope = -0.000900
    rows = pd.DataFrame({
        'depth_cm': depths, 'simulated_relative_to_496cm': relative,
        'published_fit_relative': 1.444 + published_slope*depths,
    })
    return rows, {
        'simulated_slope_per_cm': simulated_slope,
        'published_slope_per_cm': published_slope,
        'published_slope_se_per_cm': 0.000020,
        'relative_slope_discrepancy': simulated_slope/published_slope - 1,
    }


def run_model(n, field, reduced):
    runs = (
        ('B09', BAKER, 'upper'),
        ('H11', load(CONFIG/'hayden.json'), 'upper'),
        ('B12', place(BAKER, tilt=25.), 'upper'),
        ('J13', load(CONFIG/'building4.json'), 'middle'),
        ('B17', BAKER, 'upper'),
    )
    weights = {run: get_weights(cfg, pos, n) for run, cfg, pos in runs}
    ref = weights['B09']
    reference = field['baker_reference']
    reference_runs = reduced[reduced.run.isin(['B09','B17'])]
    output = {}
    for run, _, _ in runs:
        q = ratio(weights[run], ref)
        observed = next(r for r in field['runs'] if r['run'] == run)
        pred = q['value']*reference['rate_hz']
        expected = pred*observed['exposure_s']
        row = {
            'absolute_muon_rate_hz': estimate(weights[run]), 'ratio_to_baker': q,
            'baker_scaled_rate_hz': pred, 'scaled_coincidences_in_field_exposure': expected,
            'scaled_poisson_reference_and_mc_se_hz': np.hypot(reference['se_hz']*q['value'],
                                                             reference['rate_hz']*q['paired_mc_se']),
            'observed_count': observed['n'], 'observed_rate_hz': observed['rate_hz'],
            'count_minus_predicted': observed['n']-expected,
        }
        if run not in ('B09','B17'):
            row['conditional_against_model'] = contrast(reduced[reduced.run == run], reference_runs,
                                                        null_ratio=q['value'])
        output[run] = row
    counts = np.array([r['n'] for r in field['runs']])
    nominal_means = np.array([output[r['run']]['absolute_muon_rate_hz']['value']*r['exposure_s'] for r in field['runs']])
    fit = counts.sum()/nominal_means.sum()
    means = fit*nominal_means
    dev = 2*np.sum(xlogy(counts, counts / means) - counts + means)

    acceptance = []
    for d, tilt in [(3.,0.), (3.,25.), (2.,75.)]:
        cfg = place(OPEN, d, tilt)
        _,_,_,cz,g = trace(cfg, 'reference', n, SEED)
        val = estimate(g*cz**2)
        acceptance.append({'separation_cm':d, 'tilt_deg':tilt, 'cos2_aperture_cm2_sr_mc':val,
                           'cos2_aperture_cm2_sr_quadrature':independent_aperture(cfg['detector'], 2)})
    baker_lower = get_weights(BAKER, 'lower', n)
    return {
        'n_mc_rays': n, 'seed': SEED, 'absolute_open_hz': estimate(get_weights(OPEN, 'reference', n)),
        'absolute_baker_efficiency_like_scale': reference['rate_hz']/ref.mean(),
        'predictions': output, 'acceptance_validation': acceptance,
        'baker_lower_over_upper_for_repeat_experiment': ratio(baker_lower, ref),
        'common_scale_gof': {'scale': fit, 'deviance': dev, 'dof': len(counts)-1,
                             'asymptotic_p': chi2.sf(dev, len(counts)-1)},
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--rays', type=int, default=262144)
    p.add_argument('--sensitivity-rays', type=int, default=262144)
    a = p.parse_args()
    field = json.loads((a.results/'field_results.json').read_text())
    reduced = pd.read_csv(a.results/'five_minute_exposures.csv')
    model = run_model(a.rays, field, reduced)
    angles, jig = jig_sensitivity(a.sensitivity_rays, field['ratios']['B12/Baker']['kbos_mslp'])
    slabs, equivalent, bounds = building_sensitivity(a.sensitivity_rays, field)
    water, benchmark = water_benchmark()
    model.update(jig_sensitivity=jig, equivalent_slab_fits=equivalent, toy_roof_ranges=bounds,
                 n_sensitivity_rays=a.sensitivity_rays, water_benchmark=benchmark)
    (a.results/'field_simulation.json').write_text(json.dumps(model, indent=2, allow_nan=False)+'\n')
    pd.DataFrame(angles).to_csv(a.results/'angle_sweep.csv', index=False)
    pd.DataFrame(slabs).to_csv(a.results/'concrete_sweep.csv', index=False)
    water.to_csv(a.results/'water_benchmark.csv', index=False)
    print('Completed rotated-pair, finite-volume and building checks')


if __name__ == '__main__':
    main()
